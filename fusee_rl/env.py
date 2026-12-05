"""Environnement d'atterrissage de la fusée TVC, fonctionnel et vectorisable (JAX), avec une API de type Gymnasium.

- Physique : RK4 à dt_phys (500 Hz par défaut) ; commande tenue pendant n_sous pas (100 Hz par défaut).
- Retards : tampon des commandes au pas physique (servos, ESC) ; tampon des mesures au pas de commande (capteurs).
- Vent : moyen (tiré par épisode) + turbulence de type Dryden (filtre du 1er ordre par axe) + rafale « 1 - cos ».
- Randomisation de domaine : params.tirer (plages du fichier de paramètres), échelle réglable.

API fonctionnelle (vmap/jit) :
    etat, obs = reset(key, cfg, p_nominal, plages)
    etat, obs, r, fini, info = step(etat, action, cfg)
    action = [dx_cmd, dy_cmd] / course (dans [-1, 1]) + [gaz_haut, gaz_bas] (dans [0, 1])
Classe FuseeEnv : enveloppe numpy/Gymnasium (reset(seed) -> obs, info ; step(a) -> obs, r, terminated, truncated, info).
"""
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import dynamique as dy
from . import params as prm

NBUF_CMD = 32      # tampon de commandes (pas physiques) : retard max 64 ms à 500 Hz
NBUF_OBS = 24      # tampon de mesures (pas de commande) : retard max 240 ms à 100 Hz

# disposition de l'observation
OBS_NOMS = (['gyro_x', 'gyro_y', 'gyro_z', 'acc_x', 'acc_y', 'acc_z', 'q_w', 'q_x', 'q_y', 'q_z', 'baro_z',
             'gps_x', 'gps_y', 'gps_z', 'gps_vx', 'gps_vy', 'gps_vz', 'tele_dist', 'tele_valide',
             'flux_vx', 'flux_vy', 'flux_valide', 'w_haut', 'w_bas', 'cardan_x', 'cardan_y', 'v_batt',
             'a_dx', 'a_dy', 'a_gh', 'a_gb'])
NOBS = len(OBS_NOMS)


@dataclass(frozen=True)
class Config:
    dt_phys: float = 0.002
    n_sous: int = 5                      # 100 Hz de commande
    t_max: float = 20.0
    # domaine des états initiaux
    xy_max: float = 20.0
    z_min: float = 5.0
    z_max: float = 30.0
    v_max: float = 5.0                   # composantes horizontales ±, verticale [-v_max, v_max/2]
    incl_max_deg: float = 30.0
    om_max: float = 0.5
    soc_min: float = 0.6
    # vent
    vent_moyen_max: float = 3.0          # m/s (horizontal, direction quelconque)
    vent_sigma_echelle: float = 1.0      # x vent_sigma du fichier de paramètres
    rafale_max: float = 0.0              # amplitude max d'une rafale 1 - cos (m/s), 0 = aucune
    # incertitudes
    randomiser: bool = True
    echelle_random: float = 1.0
    bruit: bool = True
    obs_parfaite: bool = False           # True : observation = état vrai (pour baselines « oracle »)
    bruit_poussee: bool = True           # bruit de poussée dans l'anneau tourbillonnaire
    # fin d'épisode
    boite_xy: float = 60.0
    boite_z: float = 60.0
    v_crash: float = 3.0                 # vitesse au contact au-delà = écrasement (m/s)
    duree_pose: float = 0.5              # immobile sur ses pieds pendant ... = posé (s)
    # récompense par défaut (coût quadratique sur l'horizon, cf. docs/modele.md § 6)
    rec_pos: float = 0.02
    rec_vit: float = 0.05
    rec_incl: float = 0.5
    rec_om: float = 0.05
    rec_cmd: float = 0.01
    rec_succes: float = 100.0
    rec_echec: float = 100.0

    @property
    def dt(self):
        return self.dt_phys * self.n_sous


class Etat(NamedTuple):
    x: jnp.ndarray
    p: dict
    buf_cmd: jnp.ndarray
    buf_obs: jnp.ndarray
    vent_moyen: jnp.ndarray
    vent_turb: jnp.ndarray
    rafale: jnp.ndarray          # [t0, durée, ax, ay, az]
    biais: jnp.ndarray           # [gyro 3, acc 3, baro 1]
    gps_tenu: jnp.ndarray        # dernière mesure GPS (6)
    t: jnp.ndarray
    k: jnp.ndarray
    t_pose: jnp.ndarray
    contact_avant: jnp.ndarray
    v_toucher: jnp.ndarray       # vitesse au premier contact (3)
    derniere_action: jnp.ndarray
    bruit_T: jnp.ndarray         # bruit de poussée (anneau tourbillonnaire), normalisé
    key: jnp.ndarray


# ------------------------------------------------------------------ outils
def action_vers_commande(a, p):
    a = jnp.asarray(a)
    return jnp.concatenate([jnp.clip(a[0:2], -1.0, 1.0) * p['cardan_course_cmd'], jnp.clip(a[2:4], 0.0, 1.0)])


def gaz_stationnaire(p, soc=0.9):
    """Régimes et gaz (haut, bas) d'équilibre : couple de lacet nul, poussée = poids (vol stationnaire, à l'arrêt)."""
    kT = p['kT_haut'] * p['K_obstruction'] * jnp.array([p['coax_poussee_haut'], p['coax_poussee_bas']])
    kQ = p['kQ_haut'] * jnp.array([1.0, p['coax_couple_bas']])
    r = jnp.sqrt(kQ[0] / kQ[1])            # w_b / w_h pour annuler les couples aérodynamiques
    wh = jnp.sqrt(p['masse'] * p['gravite'] / (kT[0] + kT[1] * r * r))
    w = jnp.array([wh, wh * r])
    V, _ = dy.tension_batterie(p, soc, w, kQ)
    d = (p['R_moteur_eff'] * (p['Q0_moteur'] + kQ * w * w) / p['Kt_moteur'] + p['Kt_moteur'] * w) / V
    return w, (d - p['d0_rapport_cyclique']) / p['d1_rapport_cyclique']


def _delais_obs(p, cfg):
    """Retard (en pas de commande) de chaque voie de l'observation."""
    dt = cfg.dt
    d_imu, d_baro = 0, int(round(0.02 / dt))
    d_gps = jnp.round(p['retard_gps'] / dt).astype(jnp.int32)
    d_flux = jnp.round(p['retard_flux'] / dt).astype(jnp.int32)
    d = jnp.concatenate([jnp.full(10, d_imu), jnp.full(1, d_baro), jnp.full(6, 1) * d_gps, jnp.full(5, 1) * d_flux,
                         jnp.zeros(9, jnp.int32)])
    return jnp.clip(d, 0, NBUF_OBS - 1).astype(jnp.int32)


def mesures(x, p, info, e, key, cfg, gps_tenu, maj_gps):
    """Mesures instantanées (avant retards) et nouvel échantillon GPS tenu."""
    b = 1.0 if cfg.bruit else 0.0
    ks = jax.random.split(key, 8)
    n = lambda k, s, sh: b * s * jax.random.normal(k, sh)
    q = x[dy.IQ]
    R = dy.quat_rot(q)
    gyro = x[dy.IOM] + b * e.biais[0:3] + n(ks[0], p['bruit_gyro'], (3,))
    acc = info['acc_specifique_b'] + b * e.biais[3:6] + n(ks[1], p['bruit_acc'], (3,))
    dq = jnp.concatenate([jnp.ones(1), 0.5 * n(ks[2], p['bruit_attitude'], (3,))])
    qm = dy.quat_mul(q, dq)
    qm = qm / jnp.linalg.norm(qm) * jnp.sign(qm[0] + 1e-9)
    baro = x[2] + b * e.biais[6] + n(ks[3], p['bruit_baro'], (1,))
    gps = jnp.concatenate([x[0:2] + n(ks[4], p['bruit_gps_h'], (2,)), x[2:3] + n(ks[5], p['bruit_gps_v'], (1,)),
                           x[3:6] + n(ks[6], p['bruit_gps_vit'], (3,))])
    gps = jnp.where(maj_gps, gps, gps_tenu)
    # télémètre + flux optique (vers le bas, axe -z_B), valides si portée et inclinaison < 30°
    cz = R[2, 2]
    dist = x[2] / jnp.maximum(cz, 0.2)
    valide = (dist < p['portee_telemetre']) & (cz > jnp.cos(jnp.radians(30.0))) & (x[2] > 0.05)
    kk = jax.random.split(ks[7], 2)
    # bruit du télémètre : absolu (bruit_telemetre), ou relatif à la distance si la clé optionnelle bruit_telemetre_rel
    # est présente (modèle MTF-01 du volet information : sigma = max(4 cm, 2 % d)) ; sans la clé, comportement inchangé
    sig_t = jnp.maximum(p['bruit_telemetre'], p['bruit_telemetre_rel'] * dist) if 'bruit_telemetre_rel' in p else p['bruit_telemetre']
    tele = jnp.where(valide, dist + n(kk[0], sig_t, ()), 0.0)
    vb = R.T @ x[dy.IV]
    flux = jnp.where(valide, vb[0:2] + n(kk[1], p['bruit_flux'], (2,)), 0.0)
    wm = x[dy.IW] / 3000.0
    dm = jnp.round(x[dy.ID] / p['servo_quantum']) * p['servo_quantum'] / p['cardan_course_cmd']
    vbat = info['V'][None] / 25.0
    z = jnp.concatenate([gyro, acc, qm, baro, gps, tele[None], valide[None].astype(jnp.float32), flux,
                         valide[None].astype(jnp.float32), wm, dm, vbat, e.derniere_action])
    return z, gps


def obs_etat(x, e):
    """Observation « parfaite » : état vrai (même taille NOBS : p, v, q, om, d, w, soc, action...)."""
    z = jnp.concatenate([x[0:3], x[3:6], x[6:10], x[10:13], x[13:15], x[15:17] * 0.1, x[17:19] / 3000.0,
                         x[19:20], e.derniere_action, jnp.zeros(NOBS - 24)])
    return z


# ------------------------------------------------------------------ reset / step
def reset(key, cfg: Config, p_nom, plages, p_fixe=None):
    kp, ki, kv, kr, kb, kn = jax.random.split(key, 6)
    if p_fixe is not None:
        p = p_fixe
    elif cfg.randomiser:
        p = prm.tirer(kp, p_nom, plages, cfg.echelle_random)
    else:
        p = p_nom
    k = jax.random.split(ki, 8)
    U = lambda kk, lo, hi, sh=(): jax.random.uniform(kk, sh, minval=lo, maxval=hi)
    pos = jnp.concatenate([U(k[0], -cfg.xy_max, cfg.xy_max, (2,)), U(k[1], cfg.z_min, cfg.z_max, (1,))])
    vel = jnp.concatenate([U(k[2], -cfg.v_max, cfg.v_max, (2,)), U(k[3], -cfg.v_max, 0.5 * cfg.v_max, (1,))])
    incl = jnp.radians(cfg.incl_max_deg) * jnp.sqrt(U(k[4], 0.0, 1.0))
    az = U(k[5], 0.0, 2 * jnp.pi)
    lacet = U(k[6], -jnp.pi, jnp.pi)
    q = dy.quat_mul(dy.quat_axe_angle(jnp.array([jnp.cos(az), jnp.sin(az), 0.0]), incl),
                    dy.quat_axe_angle(jnp.array([0.0, 0.0, 1.0]), lacet))
    kk = jax.random.split(k[7], 2)
    om = U(kk[0], -cfg.om_max, cfg.om_max, (3,))
    soc = U(kk[1], cfg.soc_min, 1.0)
    w0, g0 = gaz_stationnaire(p, soc)
    x = dy.etat_initial(pos, vel, q, om, w0, soc)
    a0 = jnp.concatenate([jnp.zeros(2), g0])
    buf_cmd = jnp.tile(action_vers_commande(a0, p), (NBUF_CMD, 1))
    kv1, kv2 = jax.random.split(kv)
    vm = U(kv1, 0.0, cfg.vent_moyen_max)
    dv = U(kv2, 0.0, 2 * jnp.pi)
    vent_moyen = jnp.array([vm * jnp.cos(dv), vm * jnp.sin(dv), 0.0])
    kr1, kr2, kr3, kr4 = jax.random.split(kr, 4)
    ar = U(kr3, 0.0, cfg.rafale_max)
    dr = U(kr4, 0.0, 2 * jnp.pi)
    rafale = jnp.array([U(kr1, 1.0, max(cfg.t_max - 3.0, 1.5)), U(kr2, 0.5, 3.0), ar * jnp.cos(dr), ar * jnp.sin(dr), 0.0])
    kb1, kb2, kb3 = jax.random.split(kb, 3)
    biais = jnp.concatenate([p['biais_gyro'] * jax.random.normal(kb1, (3,)), p['biais_acc'] * jax.random.normal(kb2, (3,)),
                             p['derive_baro'] * jax.random.normal(kb3, (1,))])
    e = Etat(x=x, p=p, buf_cmd=buf_cmd, buf_obs=jnp.zeros((NBUF_OBS, NOBS)), vent_moyen=vent_moyen,
             vent_turb=jnp.zeros(3), rafale=rafale, biais=biais, gps_tenu=jnp.concatenate([x[0:3], x[3:6]]),
             t=jnp.zeros(()), k=jnp.zeros((), jnp.int32), t_pose=jnp.zeros(()), contact_avant=jnp.zeros((), bool),
             v_toucher=jnp.zeros(3), derniere_action=a0, bruit_T=jnp.zeros(()), key=kn)
    _, info = dy.derivee(x, buf_cmd[0], vent_moyen, p, aux=True)
    z, gps = mesures(x, p, info, e, kn, cfg, e.gps_tenu, True)
    buf_obs = jnp.tile(z, (NBUF_OBS, 1))
    e = e._replace(buf_obs=buf_obs, gps_tenu=gps)
    obs = obs_etat(x, e) if cfg.obs_parfaite else z
    return e, obs


def vent_total(e, t):
    t0, dur = e.rafale[0], e.rafale[1]
    s = jnp.clip((t - t0) / dur, 0.0, 1.0)
    raf = 0.5 * (1 - jnp.cos(2 * jnp.pi * s)) * e.rafale[2:5]
    return e.vent_moyen + e.vent_turb + raf


def step(e: Etat, action, cfg: Config):
    p = e.p
    dt = cfg.dt_phys
    key, kw, km = jax.random.split(e.key, 3)
    cmd = action_vers_commande(action, p)
    d_s = jnp.clip(jnp.round(p['servo_retard'] / dt), 0, NBUF_CMD - 1).astype(jnp.int32)
    d_m = jnp.clip(jnp.round(p['retard_moteur'] / dt), 0, NBUF_CMD - 1).astype(jnp.int32)
    # turbulence : 1er ordre par axe, tau = L / V (V = vitesse air, >= 2 m/s), sigma_w = 0,6 sigma_u
    sig = cfg.vent_sigma_echelle * p['vent_sigma'] * jnp.array([1.0, 1.0, 0.6])
    bruits = jax.random.normal(kw, (cfg.n_sous, 4))
    aT = dt / p['vrs_bruit_tau']

    def sous_pas(c, bw4):
        x, buf, vt, t, bT = c
        bw = bw4[0:3]
        bT = bT * (1 - aT) + jnp.sqrt(2 * aT) * bw4[3]          # bruit de poussée normalisé (OU, variance 1)
        buf = jnp.concatenate([cmd[None], buf[:-1]], 0)
        u = jnp.concatenate([buf[d_s, 0:2], buf[d_m, 2:4]])
        vr = jnp.maximum(jnp.linalg.norm(x[dy.IV] - e.vent_moyen), 2.0)
        a = vr / p['vent_L']
        vt = vt * jnp.exp(-a * dt) + sig * jnp.sqrt(1 - jnp.exp(-2 * a * dt)) * bw
        ev = e._replace(vent_turb=vt)
        x = dy.pas_rk4(x, u, vent_total(ev, t), p, dt, bruit_T=bT * (1.0 if cfg.bruit_poussee else 0.0))
        return (x, buf, vt, t + dt, bT), None

    (x, buf, vt, t, bT), _ = jax.lax.scan(sous_pas, (e.x, e.buf_cmd, e.vent_turb, e.t, e.bruit_T), bruits)
    e = e._replace(x=x, buf_cmd=buf, vent_turb=vt, t=t, bruit_T=bT, k=e.k + 1, key=key, derniere_action=jnp.asarray(action, jnp.float32))
    u_app = jnp.concatenate([buf[d_s, 0:2], buf[d_m, 2:4]])
    _, info = dy.derivee(x, u_app, vent_total(e, t), p, aux=True)

    # mesures + retards
    per_gps = jnp.maximum(jnp.round(p['periode_gps'] / cfg.dt), 1).astype(jnp.int32)
    z, gps = mesures(x, p, info, e, km, cfg, e.gps_tenu, (e.k % per_gps) == 0)
    buf_obs = jnp.concatenate([z[None], e.buf_obs[:-1]], 0)
    dl = _delais_obs(p, cfg)
    obs = jnp.take_along_axis(buf_obs, dl[None, :], 0)[0]
    e = e._replace(buf_obs=buf_obs, gps_tenu=gps)
    if cfg.obs_parfaite:
        obs = obs_etat(x, e)

    # événements
    incl = dy.inclinaison(x[dy.IQ])
    contact = info['n_contact'] > 0
    premier = contact & ~e.contact_avant
    v_toucher = jnp.where(premier, x[dy.IV], e.v_toucher)
    pieds = jnp.sum(info['contact_pieds']) >= 3
    immobile = (jnp.linalg.norm(x[dy.IV]) < 0.3) & (jnp.linalg.norm(x[dy.IOM]) < 0.5) & (incl < jnp.radians(10.0))
    t_pose = jnp.where(pieds & immobile, e.t_pose + cfg.dt, 0.0)
    ecrase = premier & (jnp.linalg.norm(x[dy.IV]) > cfg.v_crash)
    angle_bascule = jnp.arctan(p['pied_rayon'] * 0.5 / (p['cdg'][2] - p['pied_z']))
    bascule = contact & ((incl > angle_bascule) | info['contact_autre'])
    sortie = (jnp.abs(x[0]) > cfg.boite_xy) | (jnp.abs(x[1]) > cfg.boite_xy) | (x[2] > cfg.boite_z) | ~jnp.all(jnp.isfinite(x))
    succes = t_pose >= cfg.duree_pose
    echec = ecrase | bascule | sortie
    tronque = (e.k >= int(round(cfg.t_max / cfg.dt))) & ~succes & ~echec
    e = e._replace(t_pose=t_pose, contact_avant=contact | e.contact_avant, v_toucher=v_toucher)

    # récompense par défaut : - coût quadratique par pas + bonus/malus terminaux
    a = jnp.asarray(action)
    cout = (cfg.rec_pos * jnp.sum(x[0:2] ** 2) + cfg.rec_pos * x[2] ** 2 * 0.1 + cfg.rec_vit * jnp.sum(x[3:6] ** 2)
            + cfg.rec_incl * incl ** 2 + cfg.rec_om * jnp.sum(x[dy.IOM] ** 2) + cfg.rec_cmd * jnp.sum(a[0:2] ** 2))
    r = -cout * cfg.dt + jnp.where(succes, cfg.rec_succes * (1.0 - jnp.minimum(jnp.linalg.norm(x[0:2]), 5.0) / 5.0), 0.0) \
        - jnp.where(echec, cfg.rec_echec, 0.0)
    fini = succes | echec
    info_out = dict(succes=succes, ecrase=ecrase, bascule=bascule, sortie=sortie, tronque=tronque, t=t,
                    inclinaison=incl, v_toucher=v_toucher, erreur_xy=jnp.linalg.norm(x[0:2]), n_contact=info['n_contact'],
                    poussee=jnp.sum(info['T']), tension=info['V'], etat=x, vent=vent_total(e, t))
    return e, obs, r, fini, info_out


def step_auto_reset(e, action, cfg, p_nom, plages):
    """step puis reset automatique des environnements finis ou tronqués (pour PPO vmappé)."""
    e2, obs, r, fini, info = step(e, action, cfg)
    fin = fini | info['tronque']
    kr, k2 = jax.random.split(e2.key)
    e_new, obs_new = reset(kr, cfg, p_nom, plages)
    e2 = e2._replace(key=k2)
    e_out = jax.tree_util.tree_map(lambda a, b: jnp.where(fin, a, b), e_new, e2)
    obs_out = jnp.where(fin, obs_new, obs)
    return e_out, obs_out, r, fini, info


# ------------------------------------------------------------------ enveloppe Gymnasium (numpy, N environnements)
class FuseeEnv:
    """API de type Gymnasium, sans dépendance : N environnements vectorisés sur GPU.
    reset(seed) -> obs (N, NOBS), info ; step(a (N, 4)) -> obs, r, terminated, truncated, info (numpy)."""

    def __init__(self, n=1, cfg: Config = Config(), fichier_params=None, auto_reset=False):
        self.n, self.cfg = n, cfg
        self.p_nom, self.plages, self.source = prm.charger(fichier_params)
        self.observation_shape = (NOBS,)
        self.action_low = np.array([-1, -1, 0, 0], np.float32)
        self.action_high = np.array([1, 1, 1, 1], np.float32)
        self._reset = jax.jit(jax.vmap(lambda k: reset(k, cfg, self.p_nom, self.plages)))
        if auto_reset:
            f = lambda e, a: step_auto_reset(e, a, cfg, self.p_nom, self.plages)
        else:
            f = lambda e, a: step(e, a, cfg)
        self._step = jax.jit(jax.vmap(f))
        self.etat = None

    def reset(self, seed=0):
        self.etat, obs = self._reset(jax.random.split(jax.random.PRNGKey(seed), self.n))
        return np.asarray(obs), {}

    def step(self, action):
        self.etat, obs, r, fini, info = self._step(self.etat, jnp.asarray(action, jnp.float32))
        return (np.asarray(obs), np.asarray(r), np.asarray(fini), np.asarray(info['tronque']),
                jax.tree_util.tree_map(np.asarray, info))
