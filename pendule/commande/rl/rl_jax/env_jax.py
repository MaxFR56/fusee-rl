"""Environnement JAX vectorisé du pendule RL, fidèle au banc (15/11/2026).

Construit sur sim/jax/pendule_jax.py (même modèle physique : servo réajusté, poussée en place + avance de l'hélice,
frottements, tête décentrée), étendu avec :
  - décision 10 ms, 20 sous-pas de 0,5 ms (Euler semi-implicite, même ordre que commande.simuler_boucle) ;
  - un pas de retard de commande (la commande calculée en k s'applique en k+1) ;
  - retard du servo τ_d et de la poussée t_d (en sous-pas), rampes du firmware sur le gaz (+5 ‰/ms, −15 ‰/ms) ;
  - gaz 0-80 %, tête ±80°, bus V = V0 − kV·gaz² ;
  - mesures du banc : codeur 0,15° (+ biais de zéro), servo 0,088°, α̇ par différence 10 ms + filtre 15 ms, bruits ;
  - randomisation par environnement (plages de sim/robustesse.py + biais codeur ±0,7° + couple parasite ±0,08 N·m) ;
  - poussées aléatoires sur le bras (couple, 20-200 ms) ;
  - récompense montée + tenue, consigne d'angle δ_ref optionnelle ; arrêt si |α̇| > 900 °/s.

Conventions : α = θ − π (0 en bas, π au sommet), δ = α − π ramené dans [−π, π].
Tout est en float32, une ligne par environnement ; les paramètres sont un dict de tableaux (N,).
"""
import json, os
from dataclasses import dataclass
from typing import NamedTuple
import jax
import jax.numpy as jnp
import numpy as np
PENDULE_RL = os.environ.get("PENDULE_RL", "pendule_RL")   # racine du projet d'origine du banc (journaux bruts, paramètres)

PARAMS_DIR = PENDULE_RL + "/sim/params"
A, G, EPS = 0.5434, 9.81, 0.005
TS, H, NSOUS = 0.01, 0.0005, 20
QA, QP = 2 * np.pi / 2400, 2 * np.pi / 4096          # quantification codeur / servo (rad)
PHI_MAX, GAZ_MAX = np.radians(80.0), 0.80
V_SECU = np.radians(900.0)                           # arrêt de sécurité (rad/s)
MONTEE, DESCENTE = 0.005 * H * 1000, 0.015 * H * 1000  # rampes du firmware par sous-pas (fraction)
TAU_FILTRE = 0.015
K_FILTRE = TS / (TS + TAU_FILTRE)
OBS_DIM, ACT_DIM = 8, 2
ZONE_INTEG, INTEG_MAX = np.radians(20.0), 0.1   # intégrale de l'écart mesuré près de la cible (rad·s)


# ----------------------------------------------------------------------------------------------- paramètres
def params_nominaux(d=PARAMS_DIR):
    """Paramètres identifiés (dict de scalaires numpy)."""
    L = json.load(open(os.path.join(d, "lachers_20261114.json")))
    Hh = json.load(open(os.path.join(d, "tete_20261114.json")))
    P = json.load(open(os.path.join(d, "poussee_20261114.json")))
    S = json.load(open(os.path.join(d, "servo_pendule_20261114.json")))
    v = dict(w02=L["w02"], bJ=L["b_J"], CJ=L["C_J"], caJ=L["ca_J"], eta=Hh["eta"], kap=Hh["kappa"],
             tk=P["k"], tx0=P["x0"], tc=P["c"], sT=P.get("s_T_dynamique", 1.0), tau_m=P.get("tau_m", 0.035),
             kp=P.get("k_p", 0.0195), mgr=P.get("mgr_si_banc", 2.81), kT=1.57e-6,
             s_ws=S["ws"], s_g=S["g"], s_b=S["b"], s_A=S["A"], s_Ai=S["Ai"], s_F=S["F"], s_eps=0.0053,
             V0=12.02, kV=2.0,                       # bus (sim/prediction.py)
             s_td=S["tau_d"], t_d=P.get("t_d", 0.010),
             biais_a=0.0, c_par=0.0,                 # biais du codeur (rad), couple parasite (rad/s², = N·m / J0)
             bruit_acc=0.0, bruit_va=0.0, bruit_phi=0.0)
    return {k: np.float32(x) for k, x in v.items()}


def nd_retard(t):
    """Retard en sous-pas, convention de simuler_boucle (file de round(t/h)+1)."""
    return jnp.round(t / H).astype(jnp.int32) + 1


def tirer_params(key, n, cfg, p0=None):
    """Un jeu de paramètres par environnement. cfg.rando = 0 → nominal ; 1 → plages de robustesse.py (+ biais, couple)."""
    p0 = p0 or params_nominaux()
    p = {k: jnp.full((n,), v, jnp.float32) for k, v in p0.items()}
    if cfg.rando > 0:
        ks = jax.random.split(key, 16)
        U = lambda k, lo, hi: jax.random.uniform(k, (n,), minval=lo, maxval=hi)
        s = cfg.rando
        p["sT"] = p["sT"] * U(ks[0], 1 - 0.15 * s, 1 + 0.15 * s)
        p["CJ"] = p["CJ"] * jnp.exp(U(ks[1], -np.log(2) * s, np.log(2) * s))
        p["bJ"] = p["bJ"] * jnp.exp(U(ks[2], -np.log(2) * s, np.log(2) * s))
        p["w02"] = p["w02"] * U(ks[3], 1 - 0.03 * s, 1 + 0.03 * s)
        p["s_td"] = p["s_td"] + U(ks[4], 0.0, 0.010 * s)
        p["tau_m"] = p["tau_m"] * U(ks[5], 1 - 0.3 * s, 1 + 0.3 * s)
        p["t_d"] = p["t_d"] + U(ks[6], 0.0, 0.010 * s)
        p["kp"] = p["kp"] * U(ks[7], 1 - 0.3 * s, 1 + 0.3 * s)
        p["V0"] = p["V0"] + U(ks[8], -0.25 * s, 0.25 * s)
        p["biais_a"] = U(ks[9], -np.radians(0.7) * s, np.radians(0.7) * s)
        p["c_par"] = U(ks[10], -0.08 * s, 0.08 * s) * p["w02"] / p["mgr"]       # N·m → rad/s²
        p["kap"] = p["kap"] * U(ks[11], 1 - 0.5 * s, 1 + 0.5 * s)            # κ peu déterminé
    if cfg.bruit > 0:
        ks = jax.random.split(jax.random.fold_in(key, 7), 3)
        U = lambda k, hi: jax.random.uniform(k, (n,), minval=0.0, maxval=hi * cfg.bruit)
        p["bruit_acc"] = U(ks[0], 0.5)                 # rad/s² par sous-pas (robustesse.py : 0,3)
        p["bruit_va"] = U(ks[1], 0.08)                 # rad/s sur α̇ estimée (réel : ~0,05 rms pendant la tenue)
        p["bruit_phi"] = U(ks[2], np.radians(0.3))     # rad sur φ mesuré
    return p


# ----------------------------------------------------------------------------------------------- physique
def t_ss(p, gaz, V):
    x = jnp.clip(gaz * V - p["tx0"], 0.0, None)
    return p["sT"] * (p["tk"] * x * x + p["tc"] * x)


def acc_servo(p, phi, w, c):
    u = jnp.clip(p["s_ws"] ** 2 * (c - phi) - p["s_g"] * w, -p["s_A"], p["s_A"])
    return jnp.clip(u - p["s_b"] * w, -p["s_Ai"], p["s_Ai"]) - p["s_F"] * jnp.tanh(w / p["s_eps"])


def acc_bras(p, a, v, phi, w, ww, tt):
    om = jnp.sqrt(jnp.maximum(tt, 1e-9) * p["mgr"] / p["kT"])
    te = tt * jnp.maximum(0.0, 1.0 - (-A * v * jnp.sin(phi)) / (p["kp"] * om))
    te = jnp.where(tt > 0, te, 0.0)
    w02, eta = p["w02"], p["eta"]
    r2 = eta * G / (A * w02)
    J = 1 - 2 * eta * (1 - jnp.cos(phi)); K = p["kap"] + eta * jnp.cos(phi)
    num = (w02 * (-(1 - r2) * jnp.sin(a) - r2 * jnp.sin(a + phi) - A * te * jnp.sin(phi))
           - K * ww + eta * jnp.sin(phi) * (2 * v * w + w * w)
           - p["bJ"] * v - p["CJ"] * jnp.tanh(v / EPS) - p["caJ"] * v * jnp.abs(v))
    return num / J


def sous_pas(p, x, c, gz, ext):
    """Un sous-pas h : x = (a, v, phi, w, tt) ; c = φ commandé (déjà retardé), gz = gaz à l'ESC (après rampe et retard),
    ext = accélération extérieure du bras (couple parasite + poussée + bruit, rad/s²). Ordre de simuler_boucle."""
    a, v, phi, w, tt = x
    ww = acc_servo(p, phi, w, c); w = w + H * ww; phi = phi + H * w
    V = p["V0"] - p["kV"] * gz * gz
    tt = tt + (t_ss(p, gz, V) - tt) * (1 - jnp.exp(-H / p["tau_m"]))
    acc = acc_bras(p, a, v, phi, w, ww, tt) + ext
    v = v + H * acc; a = a + H * v
    return (a, v, phi, w, tt)


# ----------------------------------------------------------------------------------------------- environnement
@dataclass(frozen=True)
class Config:
    rando: float = 1.0             # échelle des plages de randomisation (0 = nominal)
    bruit: float = 1.0             # échelle des bruits (0 = sans bruit ; la quantification reste)
    rampes: bool = True            # rampes du firmware sur le gaz
    un_pas: bool = True            # un pas de retard sur φ ET gaz (False : seulement φ, comme simuler_boucle)
    poussee_max: float = 0.0       # amplitude maxi des poussées aléatoires (N·m), 0 = aucune
    poussee_periode: float = 4.0   # intervalle moyen entre poussées (s)
    consigne: bool = False         # consignes δ_ref aléatoires dans [−consigne_max, consigne_max]
    consigne_max: float = np.radians(30.0)
    T_ep: float = 20.0             # durée d'un épisode (s)
    init: str = "mix"              # "bas" (repos en bas) ou "mix" (bas / près du sommet / quelconque)
    w_top: float = 1.0             # bonus de tenue au sommet
    l_top: float = 0.05            # largeur du bonus (rad)
    lam_gaz: float = 0.05          # pénalité de gaz (gaz²)
    lam_du: float = 0.02           # pénalité de variation de la tête (Δφ_cmd², rad²)
    lam_dg: float = 0.0            # pénalité de variation du gaz (Δgaz²)
    pen_arret: float = 20.0        # pénalité de l'arrêt de sécurité
    echelle_r: float = 0.1


class Etat(NamedTuple):
    x: tuple                 # (a, v, phi, w, tt), (N,) chacun
    gz: jnp.ndarray          # gaz à l'ESC après rampe (N,)
    hphi: jnp.ndarray        # commandes φ appliquées aux décisions k, k−1, k−2, k−3 (N, 4)
    hgaz: jnp.ndarray        # idem gaz (N, 4)
    u_prec: jnp.ndarray      # dernière commande calculée (N, 2) : (φ_cmd rad, gaz fraction)
    am: jnp.ndarray          # dernière mesure codeur (rad, quantifiée, biaisée)
    va: jnp.ndarray          # α̇ estimée (état du filtre, sans bruit)
    va_obs: jnp.ndarray      # α̇ estimée + bruit (ce que voit la loi)
    pm: jnp.ndarray          # φ mesuré
    k: jnp.ndarray           # pas de décision dans l'épisode (int)
    p_t0: jnp.ndarray        # début de la prochaine poussée (sous-pas depuis le début de l'épisode)
    p_dur: jnp.ndarray       # durée (sous-pas)
    p_amp: jnp.ndarray       # amplitude (rad/s², signée)
    dref: jnp.ndarray        # consigne courante (rampe 20 °/s)
    integ: jnp.ndarray       # ∫ (α_mes − π − δ_ref) dt près de la cible, bornée, remise à 0 hors zone (rad·s)
    dcible: jnp.ndarray      # consigne visée
    k_cons: jnp.ndarray      # prochain changement de consigne (pas)
    arret: jnp.ndarray       # arrêt de sécurité déclenché (bool)
    p: dict                  # paramètres de l'environnement
    key: jnp.ndarray


def wrap(x):
    return (x + jnp.pi) % (2 * jnp.pi) - jnp.pi


def _prochaine_poussee(key, n, cfg, apres):
    k1, k2, k3, k4 = jax.random.split(key, 4)
    gap = jax.random.exponential(k1, (n,)) * cfg.poussee_periode / H
    dur = jax.random.uniform(k2, (n,), minval=0.020, maxval=0.200) / H
    amp = jax.random.uniform(k3, (n,), minval=0.0, maxval=cfg.poussee_max) * jnp.where(jax.random.bernoulli(k4, 0.5, (n,)), 1.0, -1.0)
    actif = cfg.poussee_max > 0
    t0 = jnp.where(actif, apres + jnp.round(gap).astype(jnp.int32), jnp.int32(2 ** 30))
    return t0, jnp.round(dur).astype(jnp.int32), amp


def reset(key, n, cfg, p=None):
    """Nouveaux épisodes pour n environnements (paramètres retirés si p est None)."""
    kp, ki, kpo, kc, kn = jax.random.split(key, 5)
    if p is None:
        p = tirer_params(kp, n, cfg)
    ks = jax.random.split(ki, 8)
    if cfg.init == "bas":
        a = jax.random.normal(ks[0], (n,)) * 0.01; v = jnp.zeros(n); g0 = jnp.zeros(n)
    else:
        u = jax.random.uniform(ks[1], (n,))
        a_bas = jax.random.normal(ks[0], (n,)) * 0.05
        a_haut = jnp.pi + jax.random.uniform(ks[2], (n,), minval=-0.5, maxval=0.5)
        a_qq = jax.random.uniform(ks[3], (n,), minval=-jnp.pi, maxval=jnp.pi)
        a = jnp.where(u < 0.4, a_bas, jnp.where(u < 0.7, a_haut, a_qq))
        v = jnp.where(u < 0.4, 0.0, jax.random.normal(ks[4], (n,)) * jnp.where(u < 0.7, 1.0, 3.0))
        g0 = jnp.where(u < 0.4, 0.0, jax.random.uniform(ks[5], (n,), minval=0.0, maxval=0.6))
    V = p["V0"] - p["kV"] * g0 * g0
    x = (a, v, jnp.zeros(n), jnp.zeros(n), t_ss(p, g0, V))
    am = jnp.round((a + p["biais_a"]) / QA) * QA
    t0, dur, amp = _prochaine_poussee(kpo, n, cfg, jnp.int32(int(1.0 / H)))
    if cfg.consigne:
        dc = jnp.where(jax.random.bernoulli(kc, 0.25, (n,)), 0.0,
                       jax.random.uniform(jax.random.fold_in(kc, 1), (n,), minval=-cfg.consigne_max, maxval=cfg.consigne_max))
    else:
        dc = jnp.zeros(n)
    z = jnp.zeros(n)
    return Etat(x=x, gz=g0, hphi=jnp.zeros((n, 4)), hgaz=jnp.tile(g0[:, None], (1, 4)),
                u_prec=jnp.stack([z, g0], -1), am=am, va=z, va_obs=z, pm=z, k=jnp.zeros(n, jnp.int32),
                p_t0=t0, p_dur=dur, p_amp=amp * p["w02"] / p["mgr"], dref=z, integ=z, dcible=dc,
                k_cons=jnp.full((n,), 300, jnp.int32), arret=jnp.zeros(n, bool), p=p, key=kn)


def observer(s):
    """Observation de la politique (N, 8) : cos α, sin α, α̇/5, φ/φmax, φ_cmd précédent/φmax, gaz précédent/gazmax, δ_ref/0,5,
    intégrale de l'écart/0,05 (tout calculable sur le Pi à partir des mesures)."""
    return jnp.stack([jnp.cos(s.am), jnp.sin(s.am), s.va_obs / 5.0, s.pm / PHI_MAX,
                      s.u_prec[:, 0] / PHI_MAX, s.u_prec[:, 1] / GAZ_MAX, s.dref / 0.5, s.integ / 0.05], -1)


def action_vers_commande(act):
    """Action de la politique dans [−1, 1]² → (φ_cmd rad, gaz)."""
    act = jnp.clip(act, -1.0, 1.0)
    return jnp.stack([act[:, 0] * PHI_MAX, (act[:, 1] + 1.0) * 0.5 * GAZ_MAX], -1)


def avancer(s, cmd, cfg):
    """Avance de 10 ms avec la commande cmd (N, 2) = (φ_cmd, gaz) calculée maintenant. Sans réinitialisation.
    Retourne (nouvel état, infos)."""
    n = cmd.shape[0]; p = s.p
    cmd = jnp.stack([jnp.clip(cmd[:, 0], -PHI_MAX, PHI_MAX), jnp.clip(cmd[:, 1], 0.0, GAZ_MAX)], -1)
    cmd = jnp.where(s.arret[:, None], jnp.stack([jnp.zeros(n), jnp.zeros(n)], -1), cmd)   # coupure après arrêt
    app = s.u_prec if cfg.un_pas else jnp.stack([s.u_prec[:, 0], cmd[:, 1]], -1)
    hphi = jnp.concatenate([app[:, :1], s.hphi[:, :3]], 1)
    hgaz = jnp.concatenate([app[:, 1:], s.hgaz[:, :3]], 1)
    nds, ndg = nd_retard(p["s_td"]), nd_retard(p["t_d"])
    key, kb, kn = jax.random.split(s.key, 3)
    bruit = jax.random.normal(kb, (NSOUS, n)) * p["bruit_acc"]
    t_sub0 = s.k * NSOUS

    def corps(c, j):
        x, gz = c
        i_s = jnp.clip(-((j - nds) // NSOUS), 0, 3); i_g = jnp.clip(-((j - ndg) // NSOUS), 0, 3)
        cs = jnp.take_along_axis(hphi, i_s[:, None], 1)[:, 0]
        cg = jnp.take_along_axis(hgaz, i_g[:, None], 1)[:, 0]
        gz = gz + jnp.clip(cg - gz, -DESCENTE, MONTEE) if cfg.rampes else cg
        t = t_sub0 + j
        pousse = jnp.where((t >= s.p_t0) & (t < s.p_t0 + s.p_dur), s.p_amp, 0.0)
        x = sous_pas(p, x, cs, gz, p["c_par"] + pousse + bruit[j])
        return (x, gz), None

    (x, gz), _ = jax.lax.scan(corps, (s.x, s.gz), jnp.arange(NSOUS))
    # mesures
    k1, k2 = jax.random.split(kn)
    am = jnp.round((x[0] + p["biais_a"]) / QA) * QA
    va = s.va + K_FILTRE * ((am - s.am) / TS - s.va)
    pm = jnp.round(x[2] / QP) * QP + jax.random.normal(k1, (n,)) * p["bruit_phi"]
    va_obs = va + jax.random.normal(k2, (n,)) * p["bruit_va"]
    # poussées : planifier la suivante quand la courante est finie
    k_n = s.k + 1
    fin = (k_n * NSOUS >= s.p_t0 + s.p_dur)
    key, kp2 = jax.random.split(key)
    t0n, durn, ampn = _prochaine_poussee(kp2, n, cfg, k_n * NSOUS)
    p_t0 = jnp.where(fin, t0n, s.p_t0); p_dur = jnp.where(fin, durn, s.p_dur)
    p_amp = jnp.where(fin, ampn * p["w02"] / p["mgr"], s.p_amp)
    # consignes : nouvelle cible toutes les 3-6 s, rampe 20 °/s
    key, kc1, kc2, kc3 = jax.random.split(key, 4)
    if cfg.consigne:
        chg = k_n >= s.k_cons
        nc = jnp.where(jax.random.bernoulli(kc1, 0.25, (n,)), 0.0,
                       jax.random.uniform(kc2, (n,), minval=-cfg.consigne_max, maxval=cfg.consigne_max))
        dcible = jnp.where(chg, nc, s.dcible)
        k_cons = jnp.where(chg, k_n + jax.random.randint(kc3, (n,), 300, 600), s.k_cons)
        dref = s.dref + jnp.clip(dcible - s.dref, -np.radians(20) * TS, np.radians(20) * TS)
    else:
        dcible, k_cons, dref = s.dcible, s.k_cons, s.dref
    arret = s.arret | (jnp.abs(x[1]) > V_SECU)
    e = wrap(am - jnp.pi - dref)
    integ = jnp.where(jnp.abs(e) < ZONE_INTEG, jnp.clip(s.integ + e * TS, -INTEG_MAX, INTEG_MAX), 0.0)
    s2 = Etat(x=x, gz=gz, hphi=hphi, hgaz=hgaz, u_prec=cmd, am=am, va=va, va_obs=va_obs, pm=pm, k=k_n,
              p_t0=p_t0, p_dur=p_dur, p_amp=p_amp, dref=dref, integ=integ, dcible=dcible, k_cons=k_cons, arret=arret, p=p, key=key)
    return s2, cmd


def recompense(s, s2, cmd, cfg):
    a, v = s2.x[0], s2.x[1]
    d = wrap(a - jnp.pi - s2.dref)
    haut = 0.5 * (1.0 - jnp.cos(a - s2.dref))                           # 0 en bas, 1 au sommet (ou à la consigne)
    top = jnp.exp(-(d / cfg.l_top) ** 2) * jnp.exp(-(v / 1.0) ** 2)
    du = cmd[:, 0] - s.u_prec[:, 0]
    dg = cmd[:, 1] - s.u_prec[:, 1]
    r = haut + cfg.w_top * top - cfg.lam_gaz * cmd[:, 1] ** 2 - cfg.lam_du * du ** 2 - cfg.lam_dg * dg ** 2
    r = r - cfg.pen_arret * (s2.arret & ~s.arret)
    return r * cfg.echelle_r


def pas_env(s, act, cfg):
    """Pas d'environnement pour l'apprentissage : action [−1,1]² → (état, obs, r, fini, infos), réinitialisation auto."""
    cmd = action_vers_commande(act)
    s2, cmd = avancer(s, cmd, cfg)
    r = recompense(s, s2, cmd, cfg)
    term = s2.arret
    tronq = s2.k >= int(round(cfg.T_ep / TS))
    fini = term | tronq
    d = wrap(s2.x[0] - jnp.pi - s2.dref)
    infos = dict(haut=(jnp.abs(d) < np.radians(5)).astype(jnp.float32), arret=term.astype(jnp.float32),
                 gaz=cmd[:, 1], tronq=tronq)
    key, kr = jax.random.split(s2.key)
    s2 = s2._replace(key=key)
    sr = reset(kr, cmd.shape[0], cfg)
    s3 = jax.tree_util.tree_map(lambda x, y: jnp.where(fini.reshape((-1,) + (1,) * (x.ndim - 1)), y, x)
                                if x.ndim >= 1 and x.shape[0] == cmd.shape[0] else x, s2, sr)
    s3 = s3._replace(key=key)
    return s3, observer(s3), r, fini, infos


# ----------------------------------------------------------------------------------------------- rejeu direct
def integrer(p, x0, c_seq, g_seq, ext_seq=None):
    """Intègre sous-pas par sous-pas : c_seq, g_seq (T, N) = φ commandé et gaz à l'ESC déjà retardés. Retourne (T, 5, N)."""
    if ext_seq is None:
        ext_seq = jnp.zeros_like(c_seq)
    def corps(x, u):
        c, g, e = u
        x = sous_pas(p, x, c, g, e)
        return x, jnp.stack(x)
    _, out = jax.lax.scan(corps, x0, (c_seq, g_seq, ext_seq))
    return out
