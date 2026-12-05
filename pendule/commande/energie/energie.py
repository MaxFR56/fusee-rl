"""Montée et tenue au sommet à énergie électrique minimale — étude en simulation (14-15/11/2026).

Environnement : copie de rl_jax/env_jax.py (retards, rampes, mesures, randomisation), réutilisé tel quel.
Bilan électrique (constantes du banc) :
  moteur : Ω = √(T/k_T), I_m = (Q0 + kQ Ω²)/K_t, P = R I_m² + K_e Ω I_m  (R = 0,11 Ω effectif)
           → à 80 % : 8,0 A sur le bus (= limite de la LRS, vue décrocher à 85 %) ; rendement maxi 55 mN/W vers 35 %
  servo  : P ≈ V·1,2 A·|φ̈|/A_i (pointes de 1,1-1,25 A mesurées à pleine vitesse, ~0 à l'arrêt)
Loi économe (paramètres θ) :
  pompage : impulsions de gaz G_p seulement quand |α| < θ_win (près du bas) et dans le sens du mouvement (tête ±φ_p),
            sinon gaz G_idle (0 = moteur coupé) et tête immobile ; arrêt du pompage dès E ≥ E_ref
  approche : gaz G_idle, tête au centre ; rattrapage si |δ| < seuil et |α̇| < vmax
  tenue   : LQR (table de gains selon le gaz) au gaz G_h ; retour au pompage si |δ| > 30°
"""
import json
from typing import NamedTuple
import jax
import jax.numpy as jnp
import numpy as np
import env_jax as E
import os
PENDULE_RL = os.environ.get("PENDULE_RL", "pendule_RL")   # racine du projet d'origine du banc (journaux bruts, paramètres)

R_EFF, KT_M, KQ, Q0, KTH = 0.11, 5.0e-3, 1.62e-8, 0.010, 1.57e-6
I_SERVO_MAX = 1.2
K_BIAIS = float(os.environ.get("K_BIAIS", "0.0"))   # intégrale de biais (nuit à faible gaz : 0 par défaut)
BIAIS_GEL = os.environ.get("BIAIS_GEL") == "1"
J_R = 8.6e-6             # inertie rotor + hélice : l'énergie de lancement ½·J_r·Ω² est comptée, jamais récupérée
DE_FREIN = 0.05
PN = {k: jnp.float32(v) for k, v in E.params_nominaux().items()}          # bande morte de la régulation d'énergie (freinage au-delà de E_ref + 0,05)


def puissance(p, x, gz, ww):
    """Puissance électrique instantanée (W) : moteur (selon la poussée réelle T̃·mgr) + servo."""
    tt = x[4]
    T = jnp.maximum(tt, 0.0) * p["mgr"]
    om = jnp.sqrt(T / KTH)
    I = jnp.where(gz > 1e-3, (Q0 + KQ * om * om) / KT_M, 0.0)
    pm = R_EFF * I * I + KT_M * om * I
    V = p["V0"] - p["kV"] * gz * gz
    ps = V * (0.020 * jnp.abs(x[3]) + 0.00095 * jnp.abs(ww))   # recalé sur le courant mesuré du servo (15/11)
    return pm + ps, pm, ps


class Theta(NamedTuple):
    """Paramètres de la loi (tableaux (N,) : un jeu par environnement)."""
    G_p: jnp.ndarray      # gaz des impulsions de pompage
    win: jnp.ndarray      # demi-largeur de la fenêtre d'impulsion autour du bas (rad)
    phi_p: jnp.ndarray    # inclinaison de la tête pendant le pompage (rad)
    E_ref: jnp.ndarray    # énergie visée (1 = sommet)
    G_idle: jnp.ndarray   # gaz hors impulsions (0 = coupé)
    G_h: jnp.ndarray      # gaz de tenue
    seuil: jnp.ndarray    # zone de rattrapage (rad)
    vmax: jnp.ndarray     # vitesse maxi pour rattraper (rad/s)
    dE: jnp.ndarray       # bande morte de la régulation d'énergie (0 = comme la loi du banc)
    G_eco: jnp.ndarray    # gaz de tenue économique atteint après le rattrapage
    t_desc: jnp.ndarray   # délai avant la descente du gaz (s)
    v_desc: jnp.ndarray   # vitesse de descente du gaz (fraction/s)


class EtatLoi(NamedTuple):
    k_lqr: jnp.ndarray    # pas passés en tenue (pour la descente du gaz)
    lqr: jnp.ndarray
    phic: jnp.ndarray
    biais: jnp.ndarray    # intégrale de biais (tête nulle en moyenne pendant la tenue ; KBIAIS du banc)
    capt: jnp.ndarray     # pas de décision de la 1re bascule réussie et tenue (−1 sinon)


def table_K(gazs):
    """Gains LQR (δ, α̇, u_prec) au sommet pour une grille de gaz, calculés avec sim/commande.py (numpy)."""
    import sys
    sys.path.insert(0, PENDULE_RL + "/sim")
    import commande as C, pendule as P
    p = P.Params(); out = []
    for g in gazs:
        A_, B_, _ = C.lineariser(p, float(g))
        K, *_ = C.lqr_retard(A_, B_, np.diag([100, 1, 0.1, 0.001]), np.array([[10]]))
        out.append([K[0, 0], K[0, 1], K[0, 4]])
    return np.array(gazs, np.float32), np.array(out, np.float32)


def loi(c, s, th, W02, tabG, tabK):
    a, v, phi, u_prec = s.am, s.va_obs, s.pm, s.u_prec[:, 0]
    d = E.wrap(a - jnp.pi)
    ab = E.wrap(a)
    En = (0.5 * v * v + W02 * (1 - jnp.cos(a))) / (2 * W02)
    entre = (~c.lqr) & (jnp.abs(d) < th.seuil) & (jnp.abs(v) < th.vmax)
    sort = c.lqr & (jnp.abs(d) > np.radians(30))
    lqr = jnp.where(entre, True, jnp.where(sort, False, c.lqr))
    k_lqr = jnp.where(lqr, c.k_lqr + 1, 0)
    kd = th.t_desc / E.TS
    g_t = jnp.where(k_lqr > kd, jnp.maximum(th.G_eco, th.G_h - th.v_desc * E.TS * (k_lqr - kd)), th.G_h)
    g_t = jnp.where(th.G_eco < th.G_h, g_t, th.G_h)
    K = jnp.stack([jnp.interp(g_t, tabG, tabK[:, i]) for i in range(3)], -1)
    # intégrale de biais (tête nulle en moyenne) ; BIAIS_GEL=1 : active seulement avant la descente du gaz, puis gelée
    # (auto-calibration à gaz confortable : le biais gelé contient biais du codeur + couple parasite, indépendant du gaz)
    actif = lqr & (k_lqr <= kd) if BIAIS_GEL else lqr
    biais = jnp.where(actif, jnp.clip(c.biais - K_BIAIS * u_prec * E.TS, -np.radians(5), np.radians(5)), jnp.where(lqr, c.biais, 0.0 if BIAIS_GEL else c.biais))
    if "c_par_est" in s.p:
        # couple parasite et biais du codeur mesurés (avec erreur) : biais retiré de la mesure, tête d'équilibre en anticipation
        # w02·sinφ_ff·(A·T̃(g) − r2) = c_par  (sommet, δ = 0 ; T̃ nominal du gaz commandé)
        pn = PN; V = pn["V0"] - pn["kV"] * g_t * g_t
        te = E.t_ss(pn, g_t, V); r2 = pn["eta"] * E.G / (E.A * pn["w02"])
        phi_ff = jnp.arcsin(jnp.clip(s.p["c_par_est"] / (pn["w02"] * (E.A * te - r2) + 1e-6), -0.9, 0.9))
        d = d + s.p["biais_est"]
    else:
        phi_ff = 0.0
    u_lqr = phi_ff - (K[:, 0] * (d - biais) + K[:, 1] * v + K[:, 2] * (u_prec - phi_ff))
    # régulation d'énergie par impulsions près du bas : pompe si E < E_ref, freine si E > E_ref + dE, sinon roue libre
    dans = jnp.abs(ab) < th.win
    pompe = (En < th.E_ref) & dans
    frein = (En > th.E_ref + th.dE) & dans
    sg = jnp.where(jnp.abs(v) > 0.05, jnp.sign(v), jnp.where(c.phic != 0, jnp.sign(c.phic), 1.0))
    sens = jnp.where(En < th.E_ref, 1.0, jnp.where(En > th.E_ref + th.dE, -1.0, 0.0))
    phic = -th.phi_p * sg * sens            # tête prépositionnée dès qu'une correction d'énergie est nécessaire
    g_pompe = jnp.where(pompe | frein, th.G_p, th.G_idle)
    cmd = jnp.stack([jnp.where(lqr, u_lqr, phic), jnp.where(lqr, g_t, g_pompe)], -1)
    return EtatLoi(k_lqr=k_lqr, lqr=lqr, phic=jnp.where(lqr, c.phic, phic), capt=c.capt, biais=biais), cmd


def evaluer(th, key, cfg, T=40.0, tenue=12.0, tabG=None, tabK=None, p=None):
    """Simule N épisodes (un jeu θ par environnement). Retourne énergie jusqu'à la stabilisation + 'tenue' s,
    réussite (tenu à < 5° pendant les 'tenue' dernières secondes), instant de stabilisation, puissance de tenue."""
    n = th.G_p.shape[0]
    s = E.reset(key, n, cfg, p)
    W02 = float(E.params_nominaux()["w02"])
    c0 = EtatLoi(k_lqr=jnp.zeros(n, jnp.int32), lqr=jnp.zeros(n, bool), phic=jnp.zeros(n), capt=-jnp.ones(n, jnp.int32), biais=jnp.zeros(n))
    nst = int(round(T / E.TS)); ntn = int(round(tenue / E.TS))

    def corps(carry, k):
        s, c, Ecum, Ecapt, haut_k, Ptenue, Emont = carry
        c, cmd = loi(c, s, th, W02, tabG, tabK)
        s2, cmd = E.avancer(s, cmd, cfg)
        # puissance moyenne sur le pas (approximation : état de fin de pas ; servo : variation de φ)
        ww = (s2.x[3] - s.x[3]) / E.TS
        P_, _, _ = puissance(s.p, s2.x, s2.gz, ww)
        om1 = jnp.sqrt(jnp.maximum(s.x[4], 0.0) * s.p["mgr"] / KTH); om2 = jnp.sqrt(jnp.maximum(s2.x[4], 0.0) * s.p["mgr"] / KTH)
        Ecum = Ecum + P_ * E.TS + 0.5 * J_R * jnp.maximum(om2 ** 2 - om1 ** 2, 0.0)
        d = jnp.abs(E.wrap(s2.x[0] - jnp.pi))
        haut = (d < np.radians(5)) & c.lqr
        haut_k = jnp.where(haut, haut_k + 1, 0)                 # pas consécutifs tenus
        stab = (haut_k == ntn) & (Ecapt < 0)
        Ecapt = jnp.where(stab, Emont, Ecapt)                   # énergie de MONTÉE (jusqu'au début de la tenue réussie)
        Emont = jnp.where(haut_k == 1, Ecum, Emont)             # énergie au début de la tenue en cours
        Ptenue = jnp.where(haut, 0.95 * Ptenue + 0.05 * P_, Ptenue)
        c = c._replace(capt=jnp.where(stab, k - ntn, c.capt))
        return (s2, c, Ecum, Ecapt, haut_k, Ptenue, Emont), None

    z = jnp.zeros(n)
    (s, c, Ecum, Ecapt, haut_k, Ptenue, Emont), _ = jax.lax.scan(corps, (s, c0, z, -jnp.ones(n), jnp.zeros(n, jnp.int32), z, z), jnp.arange(nst))
    ok = (Ecapt > 0) & (haut_k > 0)
    return dict(E=Ecapt, Etot=Ecum, ok=ok, t_stab=jnp.where(ok, c.capt * E.TS, jnp.nan), P_tenue=Ptenue, arret=s.arret)
