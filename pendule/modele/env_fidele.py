"""[sim_fidele] ENVIRONNEMENT FIDÈLE (15/11/2026) — même interface que rl_banc2/env_jax.py, avec ce que les journaux du
14-15/11 ont montré :
  * servo ré-identifié sur les grands mouvements de tête (LQR tête seule, politiques) : plus raide (ω_s ≈ 195 au lieu de 140)
    mais RETARD commande → tête de 46 sous-pas (23 ms) au lieu de 39, et position mesurée retardée de 4,5 ms (nd_m) ;
  * bras moteur coupé ré-identifié par rejeu des 62 coupures (rms 0,07° ≈ quantification) : η × 1,25, κ ≈ 0 (× 0,08),
    fluage C_J 0,20 / ε 0,095, b_J × 0,78 ; collage statique de Karnopp (C_S, v_k) quand rien ne fait vibrer le bras ;
  * couple parasite : constante par épisode resserrée (écart-type ≈ 0,2 rad/s² avec le biais codeur), HYSTÉRÉSIS ±c_h selon
    le côté de la dernière grande excursion (|δ| > 30°), deux processus d'Ornstein-Uhlenbeck (rapide τ ≈ 2 s, lent τ ≈ 60 s) ;
  * mesure du servo périmée (même échantillon deux fois) avec la probabilité p_perime (≈ 1 % des ticks au banc) ;
  * paramètres randomisés selon params_fideles.json (distributions calibrées : section « distributions »).
[tete_seule2] copie de rl_banc2/env_jax.py : ε du frottement du pivot pris dans p["eps"] s'il existe (sinon EPS).
[rl_banc2] bus RECALÉ sur les essais du 15/11 (bus2_*.py) : courant de régime K_Q×1,15, J_R×0,9, V0 11,99, R_s 110 mΩ,
surcharge I_cont 8,5 A / Q_max 0,10 A·s, contrainte V ≥ 10,55 V ; RÉCUPÉRATION (frein actif de l'ESC) → bus = condensateur 10 mF
au-dessus de la LRS → HACHEUR à 12,5 V (2,3 Ω, 15 ms) ; enclenchements sous gaz comptés (risque de creux < 10 V ≈ 0,2 %/enclenchement).
[rl_banc] + MODÈLE DU BUS (bus_modele.py) : tension prédite à chaque sous-pas (courant moteur avec accélération du rotor,
servo, genou de limitation de la LRS-100-12, surcharge prolongée) ; la poussée dépend de cette tension ; contrainte V ≥ V_lim
(fin d'épisode + pénalité) et décrochage de la LRS. Observation inchangée.

Environnement JAX vectorisé du pendule RL, fidèle au banc (15/11/2026) — copie de rl_jax/env_jax.py
+ ÉNERGIE ÉLECTRIQUE par pas (bilan de energie_ref.py : moteur, lancement du rotor ½·J_r·Ω², servo) dans les infos
et la récompense (−λ_E·énergie en J).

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
# bilan électrique (energie_ref.py)
R_EFF, KT_M, KQ, Q0, KTH = 0.11, 5.0e-3, 1.62e-8, 0.010, 1.57e-6
J_R = 8.6e-6                                    # inertie rotor + hélice (énergie de lancement jamais récupérée)
# bus (bus_modele.py, identifié sur les journaux du 14/11)
BUS = dict(V0=11.99, R_s=0.110, I_k=10.5, k_lim=1.0, I_cont=8.5, Q_max=0.10, tau_V=0.003,   # recalé 15/11 (bus2_cl.py, jeu [24])
           a0=1.0, aQ=1.15, aJ=0.9, C=0.010, V_h=12.5, R_h=2.3, t_h=0.015)                    # courant, condensateur, hacheur
K_V = 1 - np.exp(-H / BUS["tau_V"])
PF_CHEMIN = os.environ.get("PARAMS_FIDELES", os.path.join(os.path.dirname(os.path.abspath(__file__)), "params_fideles.json"))
FIDELE = os.environ.get("ENV_FIDELE", "1") != "0" and os.path.exists(PF_CHEMIN)
PF = json.load(open(PF_CHEMIN)) if FIDELE else {}
COTE_SEUIL = np.radians(30.0)       # excursion qui fait basculer l'hystérésis du couple parasite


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
             V0=12.02, kV=2.0,                       # bus (sim/prediction.py) — kV n'est plus utilisé si cfg.bus
             b_V0=BUS['V0'], b_Rs=BUS['R_s'], b_Ik=BUS['I_k'], b_kl=BUS['k_lim'], b_Ic=BUS['I_cont'], b_Qm=BUS['Q_max'],
             b_aQ=BUS['aQ'], b_aJ=BUS['aJ'], b_C=BUS['C'],
             s_td=S["tau_d"], t_d=P.get("t_d", 0.010),
             biais_a=0.0, c_par=0.0,                 # biais du codeur (rad), couple parasite (rad/s², = N·m / J0)
             bruit_acc=0.0, bruit_va=0.0, bruit_phi=0.0)
    v.update(eps=EPS, CS=0.0, vk=0.002, nd_m=0.0, c_h=0.0, ou_f_s=0.0, ou_f_tau=2.0, ou_l_s=0.0, ou_l_tau=60.0, p_perime=0.0)
    if FIDELE:
        v.update(PF["nominal"])
    return {k: np.float32(x) for k, x in v.items()}


def nd_retard(t):
    """Retard en sous-pas, convention de simuler_boucle (file de round(t/h)+1)."""
    return jnp.round(t / H).astype(jnp.int32) + 1


def tirer_params(key, n, cfg, p0=None):
    """Un jeu de paramètres par environnement. cfg.rando = 0 → nominal ; 1 → plages de robustesse.py (+ biais, couple)."""
    p0 = p0 or params_nominaux()
    p = {k: jnp.full((n,), v, jnp.float32) for k, v in p0.items()}
    if cfg.rando > 0 and FIDELE:
        p = tirer_fideles(key, n, cfg, p)
    elif cfg.rando > 0:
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
        if cfg.bus_rando > 0:                                                 # incertitude du modèle du bus
            sb = cfg.bus_rando * s
            p["b_V0"] = p["b_V0"] + (p["V0"] - 12.02)                         # même dérive que V0
            kb = jax.random.split(jax.random.fold_in(key, 11), 3)
            p["b_aQ"] = p["b_aQ"] * U(kb[0], 1 - 0.08 * sb, 1 + 0.08 * sb)      # courant de régime ±8 %
            p["b_aJ"] = p["b_aJ"] * U(kb[1], 1 - 0.15 * sb, 1 + 0.15 * sb)      # courant de lancement ±15 %
            p["b_C"] = p["b_C"] * U(kb[2], 1 - 0.4 * sb, 1 + 0.4 * sb)          # condensateur du bus ±40 %
            p["b_Rs"] = p["b_Rs"] * U(ks[12], 1 - 0.2 * sb, 1 + 0.2 * sb)
            p["b_Ik"] = p["b_Ik"] + U(ks[13], -0.5 * sb, 0.5 * sb)
            p["b_Ic"] = p["b_Ic"] + U(ks[14], -0.4 * sb, 0.4 * sb)
            p["b_Qm"] = p["b_Qm"] * U(ks[15], 1 - 0.4 * sb, 1 + 0.4 * sb)
    if cfg.bruit > 0 and FIDELE:
        ks = jax.random.split(jax.random.fold_in(key, 7), 6)
        Dd = PF["distributions"]
        U = lambda k, lohi: jax.random.uniform(k, (n,), minval=lohi[0] * cfg.bruit, maxval=lohi[1] * cfg.bruit)
        p["bruit_acc"] = U(ks[0], Dd["bruit_acc"])
        p["bruit_va"] = U(ks[1], Dd["bruit_va"])
        p["bruit_phi"] = U(ks[2], Dd["bruit_phi"])
        p["ou_f_s"] = U(ks[3], Dd["ou_f_s"])
        if not (cfg.rando > 0 and "ou_l_s" in PF.get("posterieur", {})):
            p["ou_l_s"] = U(ks[4], Dd["ou_l_s"])
        p["p_perime"] = U(ks[5], Dd["p_perime"])
    elif cfg.bruit > 0:
        ks = jax.random.split(jax.random.fold_in(key, 7), 3)
        U = lambda k, hi: jax.random.uniform(k, (n,), minval=0.0, maxval=hi * cfg.bruit)
        p["bruit_acc"] = U(ks[0], 0.5)                 # rad/s² par sous-pas (robustesse.py : 0,3)
        p["bruit_va"] = U(ks[1], 0.08)                 # rad/s sur α̇ estimée (réel : ~0,05 rms pendant la tenue)
        p["bruit_phi"] = U(ks[2], np.radians(0.3))     # rad sur φ mesuré
    return p


def tirer_fideles(key, n, cfg, p):
    """Randomisation de domaine calibrée (params_fideles.json « distributions ») : lois uniformes [lo, hi] élargies autour de
    leur centre par cfg.rando ; « mult » = multiplicatif sur le nominal, « log » = log-uniforme multiplicatif, « abs » = valeur."""
    D = PF["distributions"]["params"]
    ks = jax.random.split(key, len(D) + 3)
    s = cfg.rando
    for i, (k, spec) in enumerate(sorted(D.items())):
        typ, lo, hi = spec
        c = 0.5 * (lo + hi); lo, hi = c + (lo - c) * s, c + (hi - c) * s
        if typ == "log":
            c = 0.5 * (np.log(spec[1]) + np.log(spec[2])); h = 0.5 * (np.log(spec[2]) - np.log(spec[1])) * s
            p[k] = p[k] * jnp.exp(jax.random.uniform(ks[i], (n,), minval=c - h, maxval=c + h))
        elif typ == "mult":
            p[k] = p[k] * jax.random.uniform(ks[i], (n,), minval=lo, maxval=hi)
        elif typ == "add":
            p[k] = p[k] + jax.random.uniform(ks[i], (n,), minval=lo, maxval=hi)
        else:
            p[k] = jax.random.uniform(ks[i], (n,), minval=max(lo, 0.0) if k in ("CS", "kap", "c_h") else lo, maxval=hi)
    if "c_par_Nm" in PF["distributions"]:
        lo, hi = PF["distributions"]["c_par_Nm"]
        p["c_par"] = jax.random.uniform(ks[-1], (n,), minval=lo * s, maxval=hi * s) * p["w02"] / p["mgr"]
    if "posterieur" in PF:          # constantes du banc tirées CONJOINTEMENT dans la loi a posteriori de l'ABC (corrélations gardées)
        Q = PF["posterieur"]
        i = jax.random.randint(ks[-2], (n,), 0, len(Q["eta"]))
        for k, v in Q.items():
            vv = jnp.asarray(v, jnp.float32)[i]
            if k == "dw":            # demi-largeur (N·m) du couple parasite constant de l'épisode
                p["c_par"] = jax.random.uniform(ks[-3], (n,), minval=-1.0, maxval=1.0) * vv * s * p["w02"] / p["mgr"]
            else:
                p[k] = vv
    if cfg.bus_rando > 0:                                                 # incertitude du modèle du bus (inchangée, rl_banc2)
        sb = cfg.bus_rando * s
        U = lambda k, lo, hi: jax.random.uniform(k, (n,), minval=lo, maxval=hi)
        kb = jax.random.split(jax.random.fold_in(key, 11), 7)
        p["b_V0"] = p["b_V0"] + (p["V0"] - 12.02)
        p["b_aQ"] = p["b_aQ"] * U(kb[0], 1 - 0.08 * sb, 1 + 0.08 * sb)
        p["b_aJ"] = p["b_aJ"] * U(kb[1], 1 - 0.15 * sb, 1 + 0.15 * sb)
        p["b_C"] = p["b_C"] * U(kb[2], 1 - 0.4 * sb, 1 + 0.4 * sb)
        p["b_Rs"] = p["b_Rs"] * U(kb[3], 1 - 0.2 * sb, 1 + 0.2 * sb)
        p["b_Ik"] = p["b_Ik"] + U(kb[4], -0.5 * sb, 0.5 * sb)
        p["b_Ic"] = p["b_Ic"] + U(kb[5], -0.4 * sb, 0.4 * sb)
        p["b_Qm"] = p["b_Qm"] * U(kb[6], 1 - 0.4 * sb, 1 + 0.4 * sb)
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
           - p["bJ"] * v - p["CJ"] * jnp.tanh(v / p.get("eps", EPS)) - p["caJ"] * v * jnp.abs(v))
    return num / J


def sous_pas(p, x, c, gz, ext, Vb=None):
    """Un sous-pas h : x = (a, v, phi, w, tt) ; c = φ commandé (déjà retardé), gz = gaz à l'ESC (après rampe et retard),
    ext = accélération extérieure du bras (couple parasite + poussée + bruit, rad/s²). Ordre de simuler_boucle."""
    a, v, phi, w, tt = x
    ww = acc_servo(p, phi, w, c); w = w + H * ww; phi = phi + H * w
    V = p["V0"] - p["kV"] * gz * gz if Vb is None else Vb
    tt = tt + (t_ss(p, gz, V) - tt) * (1 - jnp.exp(-H / p["tau_m"]))
    acc = acc_bras(p, a, v, phi, w, ww, tt) + ext
    if "CS" in p:                                                   # [sim_fidele] collage statique (Karnopp)
        J_ = 1 - 2 * p["eta"] * (1 - jnp.cos(phi))
        acc_nf = acc + p["CJ"] * jnp.tanh(v / p["eps"]) / J_
        colle = (jnp.abs(v) < p["vk"]) & (jnp.abs(acc_nf) < p["CS"])
        v = jnp.where(colle, 0.0, v + H * acc)
    else:
        v = v + H * acc
    a = a + H * v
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
    t_bonus: float = 0.0           # « échéance » : hauteur et tenue ne rapportent qu'à partir de t_bonus s dans l'épisode
    w_haut: float = 1.0            # poids du terme de hauteur ½(1 − cos α) (0 = seul le sommet tenu rapporte)
    l_top: float = 0.05            # largeur du bonus (rad)
    lam_gaz: float = 0.05          # pénalité de gaz (gaz²)
    lam_du: float = 0.02           # pénalité de variation de la tête (Δφ_cmd², rad²)
    lam_dg: float = 0.0            # pénalité de variation du gaz (Δgaz²)
    gaz_plafond: float = GAZ_MAX   # plafond de gaz imposé (essais à gaz réduit : l'élan unique à 80 % devient impossible)
    lam_E: float = 0.0             # pénalité d'énergie électrique (par J consommé pendant le pas)
    pen_arret: float = 20.0        # pénalité de l'arrêt de sécurité
    echelle_r: float = 0.1
    bus: bool = True               # modèle du bus (tension prédite) ; False = ancien V = V0 − kV·gaz²
    bus_rando: float = 1.0         # randomisation des paramètres du bus (× cfg.rando)
    V_lim: float = 10.55           # contrainte de tension (V) : en dessous → fin d'épisode + pen_bus (si fin_bus)
    fin_bus: bool = False          # la violation de la contrainte termine l'épisode (apprentissage)
    pen_bus: float = 20.0          # pénalité de violation (même échelle que pen_arret)
    lam_V: float = 0.0             # pénalité douce : lam_V·max(V_marge − V_min du pas, 0) (V)
    V_marge: float = 10.6
    arret_bus: bool = False        # la violation coupe le moteur comme au banc (évaluation « banc »)
    regen: bool = True             # récupération + condensateur + hacheur
    pen_hach: float = 0.0          # pénalité par enclenchement du hacheur sous gaz
    forcage_max: float = 0.0       # « poussées logicielles » du banc : tête forcée à ±80° + gaz forcage_gaz pendant 0-forcage_max s
    forcage_gaz: float = 0.40
    forcage_periode: float = 5.0   # intervalle moyen (s)
    forcage_butee: float = 0.5     # probabilité que la tête soit forcée VERS la butée où elle se trouve (sinon vers l'autre)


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
    Vb: jnp.ndarray          # tension du bus prédite (V)
    Qb: jnp.ndarray          # surcharge accumulée de la LRS (A·s)
    omp: jnp.ndarray         # vitesse du rotor au sous-pas précédent (rad/s)
    Vmin_pas: jnp.ndarray    # tension mini pendant le dernier pas (V)
    Imax_pas: jnp.ndarray    # courant maxi pendant le dernier pas (A)
    viol: jnp.ndarray        # contrainte de bus violée pendant le dernier pas (bool)
    bus_ko: jnp.ndarray      # contrainte violée depuis le début de l'épisode (bool)
    hon: jnp.ndarray         # temps restant du hacheur (s)
    nh_pas: jnp.ndarray      # enclenchements du hacheur sous gaz pendant le dernier pas
    nh: jnp.ndarray          # idem depuis le début de l'épisode
    f_k0: jnp.ndarray        # pas de début du prochain forçage (poussée logicielle)
    f_nk: jnp.ndarray        # durée (pas)
    f_rel: jnp.ndarray       # +1 : vers la butée où se trouve la tête, −1 : vers l'autre
    f_abs: jnp.ndarray       # signe absolu de la tête forcée (figé au début du forçage)
    ou_f: jnp.ndarray        # [sim_fidele] couple parasite, composante OU rapide (rad/s²)
    ou_l: jnp.ndarray        # [sim_fidele] composante OU lente (rad/s²)
    cote: jnp.ndarray        # [sim_fidele] côté de la dernière excursion |δ| > 30° (±1) → hystérésis ±c_h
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


def _prochain_forcage(key, n, cfg, apres):
    k1, k2, k3 = jax.random.split(key, 3)
    gap = jnp.round(jax.random.exponential(k1, (n,)) * cfg.forcage_periode / TS).astype(jnp.int32) + 100
    nk = jnp.round(jax.random.uniform(k2, (n,), minval=0.0, maxval=cfg.forcage_max) / TS).astype(jnp.int32)
    rel = jnp.where(jax.random.bernoulli(k3, cfg.forcage_butee, (n,)), 1.0, -1.0)
    k0 = jnp.where(cfg.forcage_max > 0, apres + gap, jnp.int32(2 ** 30))
    return dict(f_k0=k0, f_nk=nk, f_rel=rel)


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
                k_cons=jnp.full((n,), 300, jnp.int32), arret=jnp.zeros(n, bool),
                Vb=p["b_V0"] - p["b_Rs"] * courant_bus_ss(p, g0, x[4]), Qb=z, omp=omega_rotor(p, x), Vmin_pas=jnp.full((n,), 12.0),
                Imax_pas=z, viol=jnp.zeros(n, bool), bus_ko=jnp.zeros(n, bool), hon=z, nh_pas=z, nh=z, **_prochain_forcage(jax.random.fold_in(kpo, 5), n, cfg, jnp.int32(100)),
                f_abs=z, ou_f=jax.random.normal(jax.random.fold_in(kn, 1), (n,)) * p["ou_f_s"],
                ou_l=jax.random.normal(jax.random.fold_in(kn, 2), (n,)) * p["ou_l_s"],
                cote=jnp.where(jax.random.bernoulli(jax.random.fold_in(kn, 3), 0.5, (n,)), 1.0, -1.0), p=p, key=kn)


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
    cmd = jnp.stack([jnp.clip(cmd[:, 0], -PHI_MAX, PHI_MAX), jnp.clip(cmd[:, 1], 0.0, cfg.gaz_plafond)], -1)
    # poussée logicielle (banc) : tête forcée à ±80° et gaz forcé ; la commande forcée devient la « commande précédente »
    debut_f = s.k == s.f_k0
    f_abs = jnp.where(debut_f, s.f_rel * jnp.where(s.pm >= 0, 1.0, -1.0), s.f_abs)
    en_f = (s.k >= s.f_k0) & (s.k < s.f_k0 + s.f_nk)
    cmd = jnp.where(en_f[:, None], jnp.stack([f_abs * PHI_MAX, jnp.full((n,), cfg.forcage_gaz)], -1), cmd)
    cmd = jnp.where(s.arret[:, None], jnp.stack([jnp.zeros(n), jnp.zeros(n)], -1), cmd)   # coupure après arrêt
    app = s.u_prec if cfg.un_pas else jnp.stack([s.u_prec[:, 0], cmd[:, 1]], -1)
    hphi = jnp.concatenate([app[:, :1], s.hphi[:, :3]], 1)
    hgaz = jnp.concatenate([app[:, 1:], s.hgaz[:, :3]], 1)
    nds, ndg = nd_retard(p["s_td"]), nd_retard(p["t_d"])
    key, kb, kn = jax.random.split(s.key, 3)
    bruit = jax.random.normal(kb, (NSOUS, n)) * p["bruit_acc"]
    t_sub0 = s.k * NSOUS
    c_tot = p["c_par"] + p["c_h"] * s.cote + s.ou_f + s.ou_l          # [sim_fidele] couple parasite total (rad/s²)

    sous_gaz = cmd[:, 1] > 5e-4                                  # le banc ne surveille le bus que si le gaz commandé ≠ 0

    def corps(c, j):
        x, gz, Vb, Qb, omp, Vmin, Imax, hon, nh = c
        i_s = jnp.clip(-((j - nds) // NSOUS), 0, 3); i_g = jnp.clip(-((j - ndg) // NSOUS), 0, 3)
        cs = jnp.take_along_axis(hphi, i_s[:, None], 1)[:, 0]
        cg = jnp.take_along_axis(hgaz, i_g[:, None], 1)[:, 0]
        gz = gz + jnp.clip(cg - gz, -DESCENTE, MONTEE) if cfg.rampes else cg
        t = t_sub0 + j
        pousse = jnp.where((t >= s.p_t0) & (t < s.p_t0 + s.p_dur), s.p_amp, 0.0)
        w0 = x[3]
        x = sous_pas(p, x, cs, gz, c_tot + pousse + bruit[j], Vb if cfg.bus else None)
        if cfg.bus:
            om = omega_rotor(p, x)
            Im = (BUS["a0"] * Q0 + p["b_aQ"] * KQ * om * om + p["b_aJ"] * J_R * (om - omp) / H) / KT_M
            Im = jnp.where(gz > 1e-3, Im if cfg.regen else jnp.maximum(Im, 0.0), 0.0)
            I = (R_EFF * Im * Im + KT_M * om * Im) / Vb + 0.020 * jnp.abs(x[3]) + 0.00095 * jnp.abs((x[3] - w0) / H)
            if cfg.regen:
                I = I + jnp.where(hon > 0, Vb / BUS["R_h"], 0.0)
                Ip = jnp.maximum(I, 0.0)
                Vt = p["b_V0"] - p["b_Rs"] * Ip - p["b_kl"] * jnp.maximum(Ip - p["b_Ik"], 0.0)
                Vcap = Vb - I * H / p["b_C"]                             # LRS coupée : le condensateur fournit / absorbe
                Vb = jnp.where(Vcap > Vt, Vcap, jnp.maximum(Vb + (Vt - Vb) * K_V, 8.0))
                dec = (Vb >= BUS["V_h"]) & (hon <= 0)
                hon = jnp.where(dec, BUS["t_h"], jnp.maximum(hon - H, 0.0))
                nh = nh + (dec & sous_gaz)
            else:
                Vt = p["b_V0"] - p["b_Rs"] * I - p["b_kl"] * jnp.maximum(I - p["b_Ik"], 0.0)
                Vb = jnp.maximum(Vb + (Vt - Vb) * K_V, 8.0)
            Qb = jnp.maximum(Qb + (I - p["b_Ic"]) * H, 0.0)
            Vmin = jnp.minimum(Vmin, Vb); Imax = jnp.maximum(Imax, I); omp = om
        return (x, gz, Vb, Qb, omp, Vmin, Imax, hon, nh), x[2]

    z0 = jnp.zeros(n)
    (x, gz, Vb, Qb, omp, Vmin, Imax, hon, nh_pas), phis = jax.lax.scan(corps, (s.x, s.gz, s.Vb, s.Qb, s.omp, jnp.full((n,), 99.0), z0, s.hon, z0),
                                                                    jnp.arange(NSOUS))
    viol = ((Vmin < cfg.V_lim) | (Qb > p["b_Qm"])) & cfg.bus & ~s.arret
    # mesures
    k1, k2 = jax.random.split(kn)
    am = jnp.round((x[0] + p["biais_a"]) / QA) * QA
    va = s.va + K_FILTRE * ((am - s.am) / TS - s.va)
    i_m = jnp.clip(NSOUS - 1 - jnp.round(p["nd_m"]).astype(jnp.int32), 0, NSOUS - 1)      # φ mesuré avec retard nd_m
    phi_m = jnp.take_along_axis(phis.T, i_m[:, None], 1)[:, 0]
    pm = jnp.round(phi_m / QP) * QP + jax.random.normal(k1, (n,)) * p["bruit_phi"]
    k3, k4, k5 = jax.random.split(jax.random.fold_in(kn, 9), 3)
    pm = jnp.where(jax.random.uniform(k3, (n,)) < p["p_perime"], s.pm, pm)                  # mesure du servo périmée
    af = jnp.exp(-TS / p["ou_f_tau"]); al = jnp.exp(-TS / p["ou_l_tau"])
    ou_f = s.ou_f * af + p["ou_f_s"] * jnp.sqrt(1 - af ** 2) * jax.random.normal(k4, (n,))
    ou_l = s.ou_l * al + p["ou_l_s"] * jnp.sqrt(1 - al ** 2) * jax.random.normal(k5, (n,))
    dl_ = wrap(x[0] - jnp.pi)
    cote = jnp.where(jnp.abs(dl_) > COTE_SEUIL, jnp.sign(dl_), s.cote)
    va_obs = va + jax.random.normal(k2, (n,)) * p["bruit_va"]
    # poussées : planifier la suivante quand la courante est finie
    k_n = s.k + 1
    fin = (k_n * NSOUS >= s.p_t0 + s.p_dur)
    key, kp2 = jax.random.split(key)
    t0n, durn, ampn = _prochaine_poussee(kp2, n, cfg, k_n * NSOUS)
    p_t0 = jnp.where(fin, t0n, s.p_t0); p_dur = jnp.where(fin, durn, s.p_dur)
    p_amp = jnp.where(fin, ampn * p["w02"] / p["mgr"], s.p_amp)
    fin_f = k_n >= s.f_k0 + s.f_nk
    key, kf = jax.random.split(key)
    nf = _prochain_forcage(kf, n, cfg, k_n)
    f_k0 = jnp.where(fin_f, nf["f_k0"], s.f_k0); f_nk = jnp.where(fin_f, nf["f_nk"], s.f_nk); f_rel = jnp.where(fin_f, nf["f_rel"], s.f_rel)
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
    arret = s.arret | (jnp.abs(x[1]) > V_SECU) | (viol & cfg.arret_bus)
    e = wrap(am - jnp.pi - dref)
    integ = jnp.where(jnp.abs(e) < ZONE_INTEG, jnp.clip(s.integ + e * TS, -INTEG_MAX, INTEG_MAX), 0.0)
    s2 = Etat(x=x, gz=gz, hphi=hphi, hgaz=hgaz, u_prec=cmd, am=am, va=va, va_obs=va_obs, pm=pm, k=k_n,
              p_t0=p_t0, p_dur=p_dur, p_amp=p_amp, dref=dref, integ=integ, dcible=dcible, k_cons=k_cons, arret=arret,
              Vb=Vb, Qb=Qb, omp=omp, Vmin_pas=Vmin, Imax_pas=Imax, viol=viol, bus_ko=s.bus_ko | viol,
              hon=hon, nh_pas=nh_pas, nh=s.nh + nh_pas,
              f_k0=f_k0, f_nk=f_nk, f_rel=f_rel, f_abs=f_abs, ou_f=ou_f, ou_l=ou_l, cote=cote, p=p, key=key)
    return s2, cmd


def courant_bus_ss(p, gz, tt):
    """Courant du bus en régime établi (rotor à vitesse constante), pour l'état initial."""
    om = jnp.sqrt(jnp.maximum(tt, 0.0) * p["mgr"] / KTH)
    Im = jnp.where(gz > 1e-3, (BUS["a0"] * Q0 + p["b_aQ"] * KQ * om * om) / KT_M, 0.0)
    return (R_EFF * Im * Im + KT_M * om * Im) / p["b_V0"]


def omega_rotor(p, x):
    """Vitesse du rotor (rad/s) d'après la poussée réelle : Ω = √(T/k_T)."""
    return jnp.sqrt(jnp.maximum(x[4], 0.0) * p["mgr"] / KTH)


def puissance(p, x, gz, ww):
    """Puissance électrique instantanée (W) = moteur (selon la poussée réelle) + servo (recalé sur le courant mesuré).
    Identique à energie_ref.puissance."""
    om = omega_rotor(p, x)
    I = jnp.where(gz > 1e-3, (Q0 + KQ * om * om) / KT_M, 0.0)
    pm = R_EFF * I * I + KT_M * om * I
    V = p["V0"] - p["kV"] * gz * gz
    ps = V * (0.020 * jnp.abs(x[3]) + 0.00095 * jnp.abs(ww))
    return pm + ps, pm, ps


def energie_pas(s, s2):
    """Énergie électrique consommée pendant le pas s → s2 (J) et puissance (W), même approximation que energie_ref.evaluer :
    état de fin de pas, φ̈ = Δφ̇/TS, plus le lancement du rotor ½·J_r·max(Ω₂² − Ω₁², 0)."""
    ww = (s2.x[3] - s.x[3]) / TS
    P, pm, ps = puissance(s.p, s2.x, s2.gz, ww)
    om1, om2 = omega_rotor(s.p, s.x), omega_rotor(s.p, s2.x)
    rot = 0.5 * J_R * jnp.maximum(om2 ** 2 - om1 ** 2, 0.0)
    return P * TS + rot, dict(P=P, P_moteur=pm, P_servo=ps, E_rotor=rot)


def recompense(s, s2, cmd, cfg):
    a, v = s2.x[0], s2.x[1]
    d = wrap(a - jnp.pi - s2.dref)
    haut = 0.5 * (1.0 - jnp.cos(a - s2.dref))                           # 0 en bas, 1 au sommet (ou à la consigne)
    top = jnp.exp(-(d / cfg.l_top) ** 2) * jnp.exp(-(v / 1.0) ** 2)
    libre = ~((s.k >= s.f_k0) & (s.k < s.f_k0 + s.f_nk))                 # pas de pénalité de variation pendant un forçage
    du = (cmd[:, 0] - s.u_prec[:, 0]) * libre
    dg = (cmd[:, 1] - s.u_prec[:, 1]) * libre
    actif = (s2.k * TS >= cfg.t_bonus).astype(jnp.float32)
    r = actif * (cfg.w_haut * haut + cfg.w_top * top) - cfg.lam_gaz * cmd[:, 1] ** 2 - cfg.lam_du * du ** 2 - cfg.lam_dg * dg ** 2
    r = r - cfg.pen_arret * (s2.arret & ~s.arret)
    if cfg.bus:
        r = r - cfg.pen_bus * (s2.viol & ~s.bus_ko) - cfg.lam_V * jnp.maximum(cfg.V_marge - s2.Vmin_pas, 0.0) - cfg.pen_hach * s2.nh_pas
    e_pas, _ = energie_pas(s, s2)
    r = r - cfg.lam_E * e_pas
    return r * cfg.echelle_r, e_pas


def pas_env(s, act, cfg):
    """Pas d'environnement pour l'apprentissage : action [−1,1]² → (état, obs, r, fini, infos), réinitialisation auto."""
    cmd = action_vers_commande(act)
    s2, cmd = avancer(s, cmd, cfg)
    r, e_pas = recompense(s, s2, cmd, cfg)
    term = s2.arret | (s2.bus_ko if (cfg.bus and cfg.fin_bus) else False)
    tronq = s2.k >= int(round(cfg.T_ep / TS))
    fini = term | tronq
    d = wrap(s2.x[0] - jnp.pi - s2.dref)
    infos = dict(haut=(jnp.abs(d) < np.radians(5)).astype(jnp.float32), arret=term.astype(jnp.float32),
                 gaz=cmd[:, 1], tronq=tronq, energie=e_pas, viol=s2.viol.astype(jnp.float32), Vmin=s2.Vmin_pas)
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


# ----------------------------------------------------------------------------------------------- [sim_fidele] outils
def appliquer_mult(s, mult, key=None):
    """Modifie les paramètres d'un état après reset : clé « k » → p[k]·v ; « +k » → p[k] + v ; « =k » → v (v scalaire ou (N,)).
    Les états OU sont retirés avec les nouveaux écarts-types (sinon ils garderaient ceux du tirage initial)."""
    p = dict(s.p)
    for k, v in mult.items():
        v = jnp.asarray(v, jnp.float32)
        if k.startswith("+"):
            p[k[1:]] = p[k[1:]] + v
        elif k.startswith("="):
            p[k[1:]] = jnp.broadcast_to(v, p[k[1:]].shape)
        else:
            p[k] = p[k] * v
    key = jax.random.PRNGKey(12345) if key is None else key
    k1, k2 = jax.random.split(key)
    n = s.ou_f.shape[0]
    return s._replace(p=p, ou_f=jax.random.normal(k1, (n,)) * p["ou_f_s"], ou_l=jax.random.normal(k2, (n,)) * p["ou_l_s"])
