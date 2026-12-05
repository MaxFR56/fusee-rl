"""Boucle fermée vectorisée de l'étage (vmap + scan) et métriques (premier modèle de l'étage).

Commande à 20 Hz (dt 0,05 s), physique RK4 à 100 Hz avec les paramètres TIRÉS (le contrôleur ne connaît que le nominal),
vent moyen + rafale 1 − cos (traînée latérale), mesures bruitées de l'état de navigation (HYPOTHÈSE : σ position 0,5 m,
vitesse 0,1 m/s, θ 0,1°, ω 0,1 °/s, altitude 0,1 m par altimètre radar ; δ, T, m mesurés). Fin : toucher (base à
0,1 m du sol : course des jambes, coupure au contact ; état au premier sous-pas sous ce seuil),
perte de contrôle (|θ| > 60°), ergols épuisés (m ≤ m_sec) ou 90 s.
Contrôleur : init(s) -> e ; lent(e, s) -> e (tous les n_lent pas) ; rapide(e, s) -> (u normalisée (2), e).
"""
import jax
import jax.numpy as jnp
import numpy as np

from . import modele as Mo

DT, N_SOUS, T_MAX = 0.05, 5, 90.0
BRUIT = jnp.array([0.5, 0.1, 0.1, 0.1, jnp.radians(0.1), jnp.radians(0.1), 0.0, 0.0, 0.0])   # z : altimètre radar (HYPOTHÈSE)
H_CONTACT = 0.1      # m : toucher = base à 0,1 m du sol (course des jambes ; coupure du moteur au contact) — HYPOTHÈSE
BATTERIES = ('vu', 'non_vu')
GRAINE_TEST = 20261203 + 100


def tirer_scenarios(key, n, batterie, p):
    return jax.vmap(lambda k: Mo.tirer(k, p, batterie == 'non_vu'))(jax.random.split(key, n))


def vers_commande(p, un):
    return jnp.array([un[0] * p['delta_max'], p['T_min'] + un[1] * (p['T_max'] - p['T_min'])])


def simuler(ctrl, scen, p_nom, trace=False, pas_trace=4, enregistrer=None, graine=0):
    n_pas = int(T_MAX / DT)
    n_lent = ctrl.n_lent

    def un(s0, q, vent, rafale, k):
        mes = lambda s, kk: s + BRUIT * jax.random.normal(kk, (Mo.NS,))
        k, k0 = jax.random.split(k)
        e = ctrl.init(mes(s0, k0))
        m = dict(fin=jnp.zeros((), bool), toucher=jnp.zeros((), bool), s_toucher=s0, t=jnp.zeros(()),
                 perte=jnp.zeros((), bool), sec=jnp.zeros((), bool), incl_max=jnp.zeros(()), t_sat_vit=jnp.zeros(()))

        def pas(c, i):
            s, e, m, k = c
            k, km = jax.random.split(k)
            sm = mes(s, km)
            e = jax.lax.cond(i % n_lent == 0, lambda e_: ctrl.lent(e_, sm), lambda e_: e_, e)
            un_, e = ctrl.rapide(e, sm)
            rec = enregistrer(e, sm, un_) if enregistrer is not None else None
            u = vers_commande(p_nom, un_)
            t0 = i * DT

            def sous(c2, j):
                s2, tch, st = c2
                t = t0 + j * DT / N_SOUS
                s3 = Mo.pas_rk4(s2, u, q, DT / N_SOUS, Mo.vent_t(vent, rafale, t))
                nouveau = (s3[1] <= H_CONTACT) & ~tch
                st = jnp.where(nouveau, s3, st)
                return (jnp.where(tch, s2, s3), tch | nouveau, st), None
            (s2, tch, st), _ = jax.lax.scan(sous, (s, m['toucher'], m['s_toucher']), jnp.arange(N_SOUS))
            vivant = ~m['fin']
            dvit = jnp.abs(s2[6] - s[6]) / DT >= 0.98 * q['delta_vit'] * q.get('k_vit', 1.0)
            m2 = dict(m)
            m2['toucher'] = tch
            m2['s_toucher'] = st
            m2['t'] = jnp.where(vivant, t0 + DT, m['t'])
            m2['perte'] = m['perte'] | (vivant & (jnp.abs(s2[4]) > jnp.radians(60.0)))
            m2['sec'] = m['sec'] | (vivant & (s2[8] <= p_nom['m_sec']))
            m2['incl_max'] = jnp.maximum(m['incl_max'], jnp.where(vivant, jnp.abs(s2[4]), 0.0))
            m2['t_sat_vit'] = m['t_sat_vit'] + jnp.where(vivant & dvit, DT, 0.0)
            m2['fin'] = m['fin'] | tch | m2['perte'] | m2['sec'] | (t0 + DT >= T_MAX)
            s2 = jnp.where(m['fin'], s, s2)
            tr = None
            if enregistrer is not None:
                tr = dict(rec, actif=vivant)
            elif trace:
                tr = dict(s=s2, u=un_)
            return (s2, e, m2, k), tr

        (s, e, m, k), tr = jax.lax.scan(pas, (s0, e, m, k), jnp.arange(n_pas))
        m['ergols'] = s0[8] - jnp.where(m['toucher'], m['s_toucher'][8], s[8])
        if tr is not None and enregistrer is None:
            tr = jax.tree_util.tree_map(lambda a: a[::pas_trace], tr)
        return m, tr

    keys = jax.random.split(jax.random.PRNGKey(graine), scen[0].shape[0])
    s0, q, vent, rafale = scen
    m, tr = jax.jit(jax.vmap(un))(s0, q, vent, rafale, keys)
    return jax.tree_util.tree_map(np.asarray, m), (jax.tree_util.tree_map(np.asarray, tr) if tr is not None else None)


def succes(m):
    s = m['s_toucher']
    S = Mo.SEUILS
    return (m['toucher'] & ~m['perte'] & (np.abs(s[:, 0]) <= S['x']) & (np.abs(s[:, 3]) <= S['vz']) & (np.abs(s[:, 2]) <= S['vx'])
            & (np.abs(s[:, 4]) <= np.radians(S['theta_deg'])) & (np.abs(s[:, 5]) <= np.radians(S['om_degs'])))


def resumer(m):
    from ..controle.evaluation import wilson, bootstrap
    n = len(m['toucher'])
    s = succes(m)
    st = m['s_toucher']
    c = m['toucher'] & ~m['perte']
    S = Mo.SEUILS
    sel = lambda v: v[c]
    classes = dict(
        perte_de_controle=float(np.mean(m['perte'])), ergols_epuises=float(np.mean(m['sec'] & ~m['perte'])),
        delai=float(np.mean(~m['toucher'] & ~m['perte'] & ~m['sec'])),
        hors_cible=float(np.mean(c & (np.abs(st[:, 0]) > S['x']))),
        trop_dur=float(np.mean(c & (np.abs(st[:, 0]) <= S['x']) & ((np.abs(st[:, 3]) > S['vz']) | (np.abs(st[:, 2]) > S['vx'])))),
        incline_ou_rotation=float(np.mean(c & (np.abs(st[:, 0]) <= S['x']) & (np.abs(st[:, 3]) <= S['vz']) & (np.abs(st[:, 2]) <= S['vx'])
                                          & ((np.abs(st[:, 4]) > np.radians(S['theta_deg'])) | (np.abs(st[:, 5]) > np.radians(S['om_degs']))))))
    return dict(n=n, succes=wilson(int(s.sum()), n), x_abs_moy=bootstrap(np.abs(sel(st[:, 0]))), vz_moy=bootstrap(sel(st[:, 3])),
                vx_abs_moy=bootstrap(np.abs(sel(st[:, 2]))), theta_abs_moy_deg=bootstrap(np.degrees(np.abs(sel(st[:, 4])))),
                om_abs_moy_degs=bootstrap(np.degrees(np.abs(sel(st[:, 5])))), ergols_kg=bootstrap(sel(m['ergols'])),
                ergols_succes_kg=bootstrap(m['ergols'][s]), duree_s=bootstrap(sel(m['t'])),
                incl_max_p95_deg=float(np.degrees(np.percentile(m['incl_max'], 95))),
                t_sat_vitesse_cardan_moy_s=float(np.mean(m['t_sat_vit'])), classes_echec=classes)
