"""Évaluation Monte-Carlo appariée des contrôleurs d'atterrissage (protocole : docs/controle_optimal.md §4).

- `tirer_scenarios(key, n, batterie)` : états initiaux, paramètres physiques vrais, vent, capteurs, par batterie
  (N, V, U-etats, U-vent, U-modele, U-capteurs, U-tout). Mêmes graines => mêmes tirages pour tous les contrôleurs.
- `simuler(ctrl, scen, ...)` : boucle fermée vectorisée (vmap + scan) environnement (fusee_rl/env.py) + estimateur commun
  + contrôleur ; métriques au premier contact et pendant le vol ; traces optionnelles.
- `resumer(m)` : taux de succès (Wilson 95 %), moyennes / médianes / p95 (bootstrap), classes d'échec, violations.
"""
import math

import jax
import jax.numpy as jnp
import numpy as np

from .. import dynamique as dy
from .. import env as E
from .. import params as prm
from . import commun as C
from . import estimateur as est

BATTERIES = ('N', 'V', 'U-etats', 'U-vent', 'U-modele', 'U-capteurs', 'U-tout')
SEUILS = dict(xy=0.5, vz=1.0, vxy=0.3, incl_deg=5.0, om=0.5)
T_MAX = 30.0
APRES_CONTACT = 2.0


def cfg_eval():
    return E.Config(randomiser=False, bruit=True, t_max=T_MAX + APRES_CONTACT + 1.0, vent_moyen_max=0.0,
                    vent_sigma_echelle=1.0, rafale_max=0.0, boite_xy=80.0, boite_z=80.0)


# ======================================================================= tirages
def _u(k, lo, hi, sh=()):
    return jax.random.uniform(k, sh, minval=lo, maxval=hi)


def _etat_initial(k, non_vu):
    ks = jax.random.split(k, 12)
    if non_vu:
        r = jnp.sqrt(_u(ks[0], 100.0, 400.0))
        z = jnp.where(_u(ks[1], 0.0, 1.0) < 0.7, _u(ks[2], 15.0, 30.0), _u(ks[2], 1.0, 2.0))
        vh = _u(ks[3], 3.0, 6.0)
        vz = jnp.where(_u(ks[4], 0.0, 1.0) < 0.5, _u(ks[5], -8.0, -4.0), _u(ks[5], 2.0, 4.0))
        incl = jnp.radians(_u(ks[6], 20.0, 35.0))
        omxy = _u(ks[7], 1.0, 2.0)
        omz = _u(ks[8], -1.5, 1.5)
    else:
        r = 10.0 * jnp.sqrt(_u(ks[0], 0.0, 1.0))
        z = _u(ks[2], 2.0, 15.0)
        vh = 3.0 * jnp.sqrt(_u(ks[3], 0.0, 1.0))
        vz = _u(ks[5], -4.0, 2.0)
        incl = jnp.radians(20.0) * jnp.sqrt(_u(ks[6], 0.0, 1.0))
        omxy = _u(ks[7], 0.0, 1.0)
        omz = _u(ks[8], -0.5, 0.5)
    az = _u(ks[9], 0.0, 2 * jnp.pi)
    pos = jnp.array([r * jnp.cos(az), r * jnp.sin(az), z])
    # direction de la vitesse horizontale : moitié en s'éloignant de la cible (non vu), sinon quelconque
    kk = jax.random.split(ks[10], 4)
    dv_q = _u(kk[0], 0.0, 2 * jnp.pi)
    dv_loin = az + _u(kk[1], -0.5, 0.5)
    dv = jnp.where(non_vu & (_u(kk[2], 0.0, 1.0) < 0.5), dv_loin, dv_q)
    vel = jnp.array([vh * jnp.cos(dv), vh * jnp.sin(dv), vz])
    ai = _u(kk[3], 0.0, 2 * jnp.pi)
    k2 = jax.random.split(ks[11], 3)
    lac = _u(k2[0], -jnp.pi, jnp.pi)
    q = dy.quat_mul(dy.quat_axe_angle(jnp.array([jnp.cos(ai), jnp.sin(ai), 0.0]), incl),
                    dy.quat_axe_angle(jnp.array([0.0, 0.0, 1.0]), lac))
    ao = _u(k2[1], 0.0, 2 * jnp.pi)
    om = jnp.array([omxy * jnp.cos(ao), omxy * jnp.sin(ao), omz])
    return pos, vel, q, om


def _decalage_modele(k, p):
    ks = jax.random.split(k, 12)
    q = dict(p)
    sgn = lambda kk: jnp.where(jax.random.uniform(kk) < 0.5, -1.0, 1.0)
    q['masse'] = p['masse'] * jnp.where(jax.random.uniform(ks[0]) < 0.5, 1.15, 0.90)
    a = _u(ks[1], 0.0, 2 * jnp.pi)
    q['cdg'] = p['cdg'] + jnp.array([0.005 * jnp.cos(a), 0.005 * jnp.sin(a), 0.015 * sgn(ks[2])])
    s = jnp.sqrt(1.0 + 0.25 * jnp.array([sgn(ks[3]), sgn(ks[4]), sgn(ks[5])]))
    q['inertie_cdg'] = p['inertie_cdg'] * s[:, None] * s[None, :]
    q['kT_haut'] = p['kT_haut'] * (1.0 + 0.12 * sgn(ks[6]))
    haut = jax.random.uniform(ks[7]) < 0.5
    q['coax_poussee_haut'] = p['coax_poussee_haut'] * jnp.where(haut, 0.85, 1.0)
    q['coax_poussee_bas'] = p['coax_poussee_bas'] * jnp.where(haut, 1.0, 0.85)
    q['tau_moteur'] = p['tau_moteur'] * 1.5
    q['retard_moteur'] = p['retard_moteur'] + 0.02
    q['servo_retard'] = p['servo_retard'] * 2.0
    q['servo_vitesse_max'] = p['servo_vitesse_max'] * 0.7
    q['cardan_decalage'] = jnp.radians(0.25) * jnp.array([sgn(ks[8]), sgn(ks[9])])
    return q


def _decalage_capteurs(p):
    q = dict(p)
    for k in ('bruit_gps_h', 'bruit_gps_v', 'biais_gyro', 'biais_acc'):
        q[k] = p[k] * 3.0
    q['derive_baro'] = jnp.float32(1.0)
    q['portee_telemetre'] = jnp.float32(0.0)
    return q


def tirer_un(key, batterie, p_nom, plages):
    """Un scénario : dict(p, pos, vel, q, om, soc, vent_moyen, rafale)."""
    kp, ks, kv, km, kr, kb = jax.random.split(key, 6)
    nominal = batterie == 'N'
    # batteries de diagnostic : 'V-p' (paramètres tirés, sans vent), 'V-w' (paramètres nominaux, vent de V)
    p = dict(p_nom) if batterie in ('N', 'V-w') else prm.tirer(kp, p_nom, plages, 1.0)
    nominal = nominal or batterie == 'V-p'
    pos, vel, q, om = _etat_initial(ks, batterie in ('U-etats', 'U-tout'))
    kk = jax.random.split(kv, 6)
    if batterie in ('U-vent', 'U-tout'):
        vm = _u(kk[0], 5.0, 8.0)
        p['vent_sigma'] = _u(kk[1], 1.0, 2.0)
        raf = 3.0
    elif nominal:
        vm = jnp.zeros(())
        p['vent_sigma'] = jnp.zeros(())
        raf = 0.0
    else:
        vm = _u(kk[0], 0.0, 4.0)
        p['vent_sigma'] = _u(kk[1], 0.0, 0.25) * vm
        raf = 0.0
    dv = _u(kk[2], 0.0, 2 * jnp.pi)
    vent = jnp.array([vm * jnp.cos(dv), vm * jnp.sin(dv), 0.0])
    dr = _u(kk[3], 0.0, 2 * jnp.pi)
    rafale = jnp.array([_u(kk[4], 1.0, 10.0), _u(kk[5], 1.0, 2.0), raf * jnp.cos(dr), raf * jnp.sin(dr), 0.0])
    soc = _u(kb, 0.4, 1.0)
    if batterie in ('U-modele', 'U-tout'):
        p = _decalage_modele(km, p)
        soc = _u(kb, 0.2, 0.4)
    if batterie in ('U-capteurs', 'U-tout'):
        p = _decalage_capteurs(p)
    return dict(p=p, pos=pos, vel=vel, q=q, om=om, soc=soc, vent_moyen=vent, rafale=rafale, key=kr)


def tirer_scenarios(key, n, batterie, p_nom, plages):
    return jax.vmap(lambda k: tirer_un(k, batterie, p_nom, plages))(jax.random.split(key, n))


# ======================================================================= boucle fermée
def _reset_scenario(sc, cfg, p_nom, plages):
    p = sc['p']
    e, _ = E.reset(sc['key'], cfg, p_nom, plages, p_fixe=p)
    w0, g0 = E.gaz_stationnaire(p, sc['soc'])
    x = dy.etat_initial(sc['pos'], sc['vel'], sc['q'], sc['om'], w0, sc['soc'])
    a0 = jnp.concatenate([jnp.zeros(2), g0])
    buf_cmd = jnp.tile(E.action_vers_commande(a0, p), (E.NBUF_CMD, 1))
    e = e._replace(x=x, buf_cmd=buf_cmd, vent_moyen=sc['vent_moyen'], rafale=sc['rafale'], derniere_action=a0,
                   gps_tenu=jnp.concatenate([x[0:3], x[3:6]]))
    _, info = dy.derivee(x, buf_cmd[0], sc['vent_moyen'], p, aux=True)
    z, gps = E.mesures(x, p, info, e, e.key, cfg, e.gps_tenu, True)
    e = e._replace(buf_obs=jnp.tile(z, (E.NBUF_OBS, 1)), gps_tenu=gps)
    return e, z


def _metriques0():
    f, b = jnp.zeros(()), jnp.zeros((), bool)
    return dict(contact=b, t_contact=jnp.full((), T_MAX), x_contact=jnp.zeros(dy.NX), x_prec=jnp.zeros(dy.NX), bascule=b, ecrase=b, perte=b,
                pose=b, fin=b, energie=f, J=f, viol_incl=b, viol_incl_bas=b, viol_cone=b, viol_vit=b, t_sat=f,
                incl_max=f, err_est_max=f)


def _maj_metriques(m, e, info, action, coupe, p_nom, dt):
    x = e.x
    p = e.p
    vivant = ~m['fin']
    vol = vivant & ~m['contact']
    contact = info['n_contact'] > 0
    premier = contact & ~m['contact'] & vivant
    incl = info['inclinaison']
    h = x[2] - C.hauteur_cdg_au_sol(p)
    dxy = jnp.linalg.norm(x[0:2])
    _, kQ = C.coefs_rotors(p)
    V, I = dy.tension_batterie(p, x[dy.ISOC], jnp.maximum(x[dy.IW], 0.0), kQ)
    perte = vol & ((incl > jnp.radians(60.0)) | info['sortie'] | ~jnp.all(jnp.isfinite(x)))
    m2 = dict(m)
    m2['x_contact'] = jnp.where(premier, m['x_prec'], m['x_contact'])     # état juste avant l'impact (10 ms avant)
    m2['x_prec'] = x
    m2['t_contact'] = jnp.where(premier, info['t'], m['t_contact'])
    m2['contact'] = m['contact'] | premier
    m2['ecrase'] = m['ecrase'] | (vivant & info['ecrase'])
    m2['bascule'] = m['bascule'] | (vivant & info['bascule'])
    m2['pose'] = m['pose'] | (vivant & info['succes'])
    m2['perte'] = m['perte'] | perte
    m2['energie'] = m['energie'] + jnp.where(vivant, V * I * dt, 0.0)
    m2['J'] = m['J'] + jnp.where(vol, dt * (0.05 * dxy ** 2 + 0.5 * incl ** 2 + 0.05 * jnp.sum(x[dy.IOM] ** 2)), 0.0)
    m2['viol_incl'] = m['viol_incl'] | (vol & (incl > jnp.radians(35.0)))
    m2['viol_incl_bas'] = m['viol_incl_bas'] | (vol & (h < 1.0) & (incl > jnp.radians(10.0)))
    m2['viol_cone'] = m['viol_cone'] | (vol & (h < 3.0) & (dxy > h / jnp.tan(jnp.radians(30.0)) + 0.5))
    m2['viol_vit'] = m['viol_vit'] | (vol & (jnp.linalg.norm(x[3:6]) > 8.0))
    sat = jnp.any(jnp.abs(action[0:2]) >= 0.999) & ~coupe
    m2['t_sat'] = m['t_sat'] + jnp.where(vol & sat, dt, 0.0)
    m2['incl_max'] = jnp.maximum(m['incl_max'], jnp.where(vol, incl, 0.0))
    fin = m['fin'] | perte | (m2['contact'] & (info['t'] > m2['t_contact'] + APRES_CONTACT)) | (info['t'] >= T_MAX + APRES_CONTACT)
    fin = fin | (~m2['contact'] & (info['t'] >= T_MAX))
    m2['fin'] = fin
    return m2


def simuler(ctrl, scen, p_nom, plages, oracle=False, trace=False, t_bouton=None, p_ref=None, pas_trace=5, enregistrer=None,
            obs_extra=None, estimateur=None):
    """Boucle fermée vectorisée. ctrl : objet contrôleur (baselines.py, mpc.py). scen : sortie de tirer_scenarios.
    t_bouton (s) / p_ref (3,) : mode drone (consigne p_ref) jusqu'à t_bouton, puis atterrissage (None : atterrissage
    dès t = 0). enregistrer(cs, xh, Vb) -> dict : grandeurs du contrôleur enregistrées à chaque pas de 10 ms (après
    ctrl.rapide), avec 'actif' = vol avant le premier contact et avant le ralenti de toucher (couples
    observation / commande de l'expert pour DAgger) ; remplace les traces d'état. Renvoie (métriques, traces ou None).
    obs_extra(es, z, p_nom) -> vecteur (optionnel, volet information) : grandeurs supplémentaires de l'observation (télémètre brut,
    incertitude de l'estimateur) placées dans l'état du contrôleur sous la clé 'obs_extra', mises à jour à chaque pas de
    10 ms après le filtre (None : comportement inchangé).
    estimateur (optionnel) : module ou objet exposant init(z, p_nom) et pas(es, z, p_nom, dt) -> (es, xh, Vb),
    à la place de l'estimateur commun (None : estimateur commun, comportement inchangé)."""
    est_m = est if estimateur is None else estimateur
    cfg = cfg_eval()
    dt = cfg.dt
    n_lent = ctrl.n_lent
    trace = trace or (enregistrer is not None)
    n_per = int(math.ceil((T_MAX + APRES_CONTACT) / (dt * n_lent)))

    def un(sc):
        e, z = _reset_scenario(sc, cfg, p_nom, plages)
        es = est_m.init(z, p_nom)
        es, xh, Vb = est_m.pas(es, z, p_nom, dt)
        if oracle:
            xh = e.x
        cs = ctrl.init(xh, Vb) if t_bouton is None else _init_drone(ctrl, xh, Vb, p_ref)
        if obs_extra is not None:
            cs = dict(cs, obs_extra=obs_extra(es, z, p_nom))
        m = _metriques0()

        def periode(c, _):
            e, es, xh, Vb, cs, m = c
            if t_bouton is not None:
                cs = dict(cs, mode=jnp.where(e.t >= t_bouton, 1, 0).astype(jnp.int32))
            cs = ctrl.lent(cs, xh, Vb, e.t)

            def pas(c2, j):
                e, es, xh, Vb, cs, m = c2
                a, cs = ctrl.rapide(cs, xh, Vb, e.t, j)
                e2, z, r, fini, info = E.step(e, a, cfg)
                es2, xe2, Vb2 = est_m.pas(es, z, p_nom, dt)
                if obs_extra is not None:
                    cs = dict(cs, obs_extra=obs_extra(es2, z, p_nom))
                xh2 = e2.x if oracle else xe2
                m2 = _maj_metriques(m, e2, info, a, cs['coupe'], p_nom, dt)
                m2['err_est_max'] = jnp.maximum(m['err_est_max'],
                                                jnp.where(m['fin'] | m['contact'], 0.0, jnp.linalg.norm(xe2[0:3] - e2.x[0:3])))
                if enregistrer is not None:
                    tr = dict(enregistrer(cs, xh, Vb), actif=~m['fin'] & ~m['contact'] & ~cs['coupe'] & (cs['t_bas'] <= 0))
                else:
                    tr = dict(x=e2.x, a=a, xh=xe2[0:6], vent=info['vent']) if trace else None
                return (e2, es2, xh2, Vb2, cs, m2), tr

            (e, es, xh, Vb, cs, m), tr = jax.lax.scan(pas, (e, es, xh, Vb, cs, m), jnp.arange(n_lent))
            return (e, es, xh, Vb, cs, m), tr

        (e, es, xh, Vb, cs, m), tr = jax.lax.scan(periode, (e, es, xh, Vb, cs, m), None, length=n_per)
        if trace:
            tr = jax.tree_util.tree_map(lambda a: a.reshape((-1,) + a.shape[2:])[::pas_trace], tr)
        return m, tr

    m, tr = jax.jit(jax.vmap(un))(scen)
    return jax.tree_util.tree_map(np.asarray, m), (jax.tree_util.tree_map(np.asarray, tr) if trace else None)


def _init_drone(ctrl, xh, Vb, p_ref):
    """Initialisation en mode drone (consigne p_ref)."""
    return ctrl.init(xh, Vb, mode=0, p_ref=p_ref)


# ======================================================================= résumé statistique
def wilson(k, n, z=1.96):
    if n == 0:
        return (float('nan'),) * 3
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return ph, max(0.0, c - h), min(1.0, c + h)


def bootstrap(v, f=np.mean, n=2000, graine=0):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return [float('nan')] * 3
    rng = np.random.default_rng(graine)
    bs = f(v[rng.integers(0, len(v), (n, len(v)))], axis=1)
    return [float(f(v)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def grandeurs_contact(m):
    x = m['x_contact']
    xy = np.linalg.norm(x[:, 0:2], axis=1)
    vz = x[:, 5]
    vxy = np.linalg.norm(x[:, 3:5], axis=1)
    q = x[:, 6:10]
    incl = np.degrees(np.arccos(np.clip(1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2), -1, 1)))
    om = np.linalg.norm(x[:, 10:13], axis=1)
    return xy, vz, vxy, incl, om


def succes(m):
    xy, vz, vxy, incl, om = grandeurs_contact(m)
    s = (m['contact'] & ~m['perte'] & ~m['bascule'] & ~m['ecrase'] & (xy <= SEUILS['xy']) & (np.abs(vz) <= SEUILS['vz'])
         & (vxy <= SEUILS['vxy']) & (incl <= SEUILS['incl_deg']) & (om <= SEUILS['om']))
    return s


def resumer(m):
    n = len(m['contact'])
    s = succes(m)
    xy, vz, vxy, incl, om = grandeurs_contact(m)
    c = m['contact'] & ~m['perte']
    J_tot = m['J'] + m['energie'] / 1000.0 + np.where(c, 10 * xy ** 2 + 10 * np.maximum(np.abs(vz) - 1, 0) ** 2
                                                     + 10 * vxy ** 2 + 50 * np.radians(incl) ** 2, 0.0) + 100.0 * ~s
    p = lambda k: float(np.mean(k))
    classes = dict(
        perte_de_controle=p(m['perte']),
        ecrase=p(m['ecrase'] & ~m['perte']),
        bascule=p(m['bascule'] & ~m['ecrase'] & ~m['perte']),
        delai=p(~m['contact'] & ~m['perte']),
        hors_cible=p(c & ~m['bascule'] & ~m['ecrase'] & (xy > SEUILS['xy'])),
        trop_dur=p(c & ~m['bascule'] & ~m['ecrase'] & (xy <= SEUILS['xy']) & ((np.abs(vz) > SEUILS['vz']) | (vxy > SEUILS['vxy']))),
        incline_ou_rotation=p(c & ~m['bascule'] & ~m['ecrase'] & (xy <= SEUILS['xy']) & (np.abs(vz) <= SEUILS['vz'])
                              & (vxy <= SEUILS['vxy']) & ((incl > SEUILS['incl_deg']) | (om > SEUILS['om'])))
    )
    viol = m['viol_incl'] | m['viol_incl_bas'] | m['viol_cone'] | m['viol_vit']
    sel = lambda v: v[c]
    return dict(
        n=n, succes=wilson(int(s.sum()), n),
        xy_moy=bootstrap(sel(xy)), xy_med=bootstrap(sel(xy), np.median), xy_p95=float(np.percentile(sel(xy), 95)) if c.any() else None,
        vz_moy=bootstrap(np.abs(sel(vz))), vz_p95=float(np.percentile(np.abs(sel(vz)), 95)) if c.any() else None,
        vxy_moy=bootstrap(sel(vxy)), vxy_p95=float(np.percentile(sel(vxy), 95)) if c.any() else None,
        incl_moy=bootstrap(sel(incl)), incl_p95=float(np.percentile(sel(incl), 95)) if c.any() else None,
        om_moy=bootstrap(sel(om)),
        energie_moy_J=bootstrap(sel(m['energie'])), duree_moy_s=bootstrap(sel(m['t_contact'])),
        J_moy=bootstrap(J_tot),
        violations=dict(au_moins_une=p(viol), incl_35=p(m['viol_incl']), incl_10_sous_1m=p(m['viol_incl_bas']),
                        cone=p(m['viol_cone']), vitesse_8=p(m['viol_vit']), t_sat_cardan_moy_s=float(np.mean(m['t_sat']))),
        classes_echec=classes, incl_max_vol_p95_deg=float(np.degrees(np.percentile(m['incl_max'], 95))),
        err_estimation_max_med_m=float(np.median(m['err_est_max'])))


def mcnemar(s1, s2):
    """Test de McNemar exact (binomial bilatéral) sur des succès appariés. Renvoie (b, c, p)."""
    b = int(np.sum(s1 & ~s2))
    c = int(np.sum(~s1 & s2))
    n = b + c
    if n == 0:
        return b, c, 1.0
    k = min(b, c)
    pv = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return b, c, float(min(1.0, 2 * pv))
