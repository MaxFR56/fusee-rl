# -*- coding: utf-8 -*-
"""Identification des actionneurs à partir des données du banc (donnees/). Fonctions pures numpy/scipy.

Moteur (banc de poussée, EMAX ECO II 2207 1900KV + Gemfan 51466, ESC F35A en DShot avec télémétrie) :
  T = k_T Ω²                     (hélice)               -> poussee_kT
  K_t I = Q_0 + k_Q Ω²           (moment cinétique établi) -> couple_kQ_Q0
  Ω(t) : 1er ordre + retard      (échelons de gaz)      -> echelons_regime
  F_stat(u, V) = a uV + b (uV)²  (loi empirique)        -> loi_empirique
Servo (Feetech ST3025, consignes aléatoires) :
  φ̈ = sat_A(ω_s² (φ_c(t − t_d) − φ) − 2 ζ ω_s φ̇), |φ̇| ≤ v_max   -> servo_ajuste
Voir donnees/README.md pour la provenance et les limites.
"""
import csv, gzip, os
import numpy as np
from scipy.optimize import least_squares

ICI = os.path.dirname(os.path.abspath(__file__))
G0 = 9.80665                      # m/s² (grammes-force -> N)
POLES_MOTEUR = 14                 # 12N14P : 7 paires de pôles
KV = 1900.0                       # tr/min/V (fiche)
KT_FICHE = 60.0 / (2 * np.pi * KV)  # N·m/A = 1/KV


# ----------------------------------------------------------------------------------------------- lecture
def lire_csv(nom):
    """CSV (éventuellement .gz) à en-tête -> dict de colonnes numpy (les colonnes non numériques restent des chaînes).
    Les lignes commençant par « # » sont des commentaires."""
    f = os.path.join(ICI, nom)
    op = gzip.open if f.endswith(".gz") else open
    with op(f, "rt", newline="") as fi:
        lignes = [l for l in fi if not l.startswith("#")]
    r = list(csv.reader(lignes))
    cols = r[0]
    out = {}
    for j, c in enumerate(cols):
        v = [x[j] if j < len(x) else "" for x in r[1:]]
        try:
            out[c] = np.array([float(x) if x not in ("", "nan") else np.nan for x in v])
        except ValueError:
            out[c] = np.array(v)
    return out


def omega_de_erpm(erpm):
    """Régime mécanique (rad/s) à partir des tours électriques par minute de la télémétrie DShot."""
    return np.asarray(erpm, float) / (POLES_MOTEUR / 2) * 2 * np.pi / 60


# ----------------------------------------------------------------------------------------------- moteur : paliers
def paliers_escalier(base="moteur/20261028_172846_dshot_tlm_escalier_5-100pc", t_etabli=1.2):
    """Moyennes par palier de l'escalier DShot : u, poussée (N), Ω (rad/s), courant et tension d'alimentation.

    - paliers repérés par les changements de gaz_pm (‰) ; on moyenne après t_etabli s (régime établi) ;
    - poussée : jauge (g), corrigée de la dérive du zéro (droite entre les paliers à gaz nul du début et de la fin) ;
    - Ω : télémétrie (eRPM, horloge ESP32, mêmes temps que la jauge) ;
    - courant / tension : alimentation de labo (≈ 2 Hz, horloge hôte) ; t_hôte <- t_ESP32 par la table de la jauge.
    """
    m, t, r = lire_csv(base + ".csv.gz"), lire_csv(base + "_tlm.csv.gz"), lire_csv(base + "_rd.csv.gz")
    te, g = m["t_esp_s"], m["gaz_pm"]
    ch = np.r_[0, np.nonzero(np.diff(g))[0] + 1, len(g)]
    seg = [(a, b) for a, b in zip(ch[:-1], ch[1:])]
    # dérive du zéro de la jauge : paliers à gaz nul (début et fin), moyenne de leur dernière seconde
    z = [(te[b - 1] - 0.5, np.mean(m["g"][(te > te[b - 1] - 1.0) & (te <= te[b - 1])])) for a, b in seg if g[a] == 0]
    tz, gz = np.array(z).T
    out = []
    for a, b in seg:
        if g[a] == 0:
            continue
        t0, t1 = te[a] + t_etabli, te[b - 1]
        mk = (te > t0) & (te < t1)
        T = np.mean(m["g"][mk] - np.interp(te[mk], tz, gz))
        mt = (t["t_esp_s"] > t0) & (t["t_esp_s"] < t1) & (t["erpm"] > 0)
        W = np.mean(omega_de_erpm(t["erpm"][mt]))
        h0, h1 = np.interp([t0, t1], te, m["t_s"])
        mr = (r["t_s"] > h0) & (r["t_s"] < h1)
        out.append((g[a] / 1000.0, T * G0 * 1e-3, W, np.mean(r["A"][mr]), np.mean(r["V"][mr]), mr.sum()))
    u, T, W, I, V, n = np.array(out).T
    return dict(u=u, T=T, omega=W, I_alim=I, V=V, n_alim=n)


def poussee_kT(p):
    """k_T par moindres carrés de T = k_T Ω² sur tous les paliers ; renvoie (k_T, rms relatif sur u ≥ 0,2)."""
    kT = np.sum(p["T"] * p["omega"] ** 2) / np.sum(p["omega"] ** 4)
    ok = p["u"] >= 0.2
    e = (kT * p["omega"][ok] ** 2 - p["T"][ok]) / p["T"][ok]
    return kT, float(np.sqrt(np.mean(e ** 2)))


def couple_kQ_Q0(p, u_min=0.1, I_limite=8.4, Kt=KT_FICHE):
    """K_t I = Q_0 + k_Q Ω² en régime établi, avec le courant moteur I = I_alim / u (puissance conservée dans l'ESC).

    On écarte les paliers où l'alimentation est en limitation de courant (I_alim ≥ I_limite : la tension s'effondre,
    u n'est plus le rapport tension moteur / tension bus) et les tout petits gaz (u < u_min, courant mal résolu).
    Renvoie (k_Q, Q_0, rms des résidus en N·m)."""
    ok = (p["u"] >= u_min) & (p["I_alim"] < I_limite)
    Q = Kt * p["I_alim"][ok] / p["u"][ok]
    X = np.c_[np.ones(ok.sum()), p["omega"][ok] ** 2]
    (Q0, kQ), *_ = np.linalg.lstsq(X, Q, rcond=None)
    return float(kQ), float(Q0), float(np.sqrt(np.mean((X @ [Q0, kQ] - Q) ** 2)))


# ----------------------------------------------------------------------------------------------- moteur : dynamique
def _premier_ordre_retard(p, x):
    y0, y1, td, tau = p
    return y1 + (y0 - y1) * np.exp(-np.clip(x - td, 0.0, None) / tau)


def echelons_regime(base="moteur/20261029_082941_dshot_tlm_echelons", avant=0.15, apres=0.5):
    """Ajuste Ω(t) = Ω_1 + (Ω_0 − Ω_1) exp(−(t − t_0 − t_d)/τ) (t > t_0 + t_d) sur chaque échelon de gaz (u_0, u_1 > 0).

    t_0 : instant de la commande, milieu entre les deux échantillons de la jauge qui l'encadrent (journal à ≈ 330 Hz,
    incertitude ±1,5 ms) ; Ω : télémétrie DShot (≈ 200 Hz). Renvoie un tableau (u_0, u_1, t_d, τ, rms en rad/s)."""
    m, t = lire_csv(base + ".csv.gz"), lire_csv(base + "_tlm.csv.gz")
    te, g = m["t_esp_s"], m["gaz_pm"]
    tt, W = t["t_esp_s"], omega_de_erpm(t["erpm"])
    res = []
    for i in np.nonzero(np.diff(g))[0] + 1:
        u0, u1 = g[i - 1], g[i]
        if u0 == 0 or u1 == 0:
            continue
        t0 = 0.5 * (te[i - 1] + te[i])
        mk = (tt > t0 - avant) & (tt < t0 + apres)
        x, y = tt[mk] - t0, W[mk]
        if mk.sum() < 50:
            continue
        p0 = [y[x < 0].mean(), y[x > 0.3].mean(), 0.005, 0.03]
        f = least_squares(lambda q: _premier_ordre_retard(q, x) - y, p0,
                          bounds=([0, 0, -0.01, 0.003], [1e4, 1e4, 0.05, 0.2]))
        res.append((u0 / 1000, u1 / 1000, f.x[2], f.x[3], np.sqrt(np.mean(f.fun ** 2))))
    return np.array(res)


# ----------------------------------------------------------------------------------------------- moteur : loi empirique
def paliers_pwm(nom="moteur/paliers_pwm_2026-10-21.csv"):
    """Paliers PWM du 21/10 : u, poussée (g), tension (V) ; lignes sans tension écartées."""
    d = lire_csv(nom)
    ok = ~np.isnan(d["tension_V"])
    return dict(u=d["gaz"][ok], T_g=d["poussee_g"][ok], V=d["tension_V"][ok], essai=d["essai"][ok])


def loi_empirique(d, u_max=0.78):
    """F_stat(u, V) = a uV + b (uV)² [g] par moindres carrés sur les paliers u ≤ u_max. Renvoie (a, b, n, rms g)."""
    ok = d["u"] <= u_max + 1e-9
    x = d["u"][ok] * d["V"][ok]
    X = np.c_[x, x ** 2]
    (a, b), *_ = np.linalg.lstsq(X, d["T_g"][ok], rcond=None)
    return float(a), float(b), int(ok.sum()), float(np.sqrt(np.mean((X @ [a, b] - d["T_g"][ok]) ** 2)))


def F_stat(u, V, a, b):
    x = np.asarray(u) * np.asarray(V)
    return a * x + b * x ** 2


# ----------------------------------------------------------------------------------------------- servo
def servo_donnees(base="servo/20261114_145841_aleatoire_G"):
    s = lire_csv(base + "_servo.csv.gz")
    c = lire_csv(base + "_consignes.csv")
    return dict(t=s["t_s"], phi=s["phi_mes_rad"], gaz=s["gaz"], tc=c["t_s"], phic=c["phi_cmd_rad"])


def servo_simuler(P, t_mes, tc, phic, phi0, h=5e-4):
    """Simule en parallèle plusieurs jeux de paramètres P (n, 5) = (t_d, ω_s, ζ, A, v_max) :
        φ̈ = clip(ω_s² (φ_c(t − t_d) − φ) − 2 ζ ω_s φ̇, ±A),  |φ̇| ≤ v_max   (Euler semi-implicite, pas h)
    φ_c : consignes en échelons aux instants tc ; le retard t_d est continu (échelon réparti au prorata dans le pas
    qui le contient). Départ au repos en φ0 à t_mes[0]. Renvoie φ aux instants t_mes, forme (n, len(t_mes))."""
    P = np.atleast_2d(np.asarray(P, float))
    td, ws, ze, A, vm = P.T
    t0 = t_mes[0]
    nst = int(np.ceil((t_mes[-1] - t0) / h)) + 2
    tg = t0 + h * np.arange(nst)
    # consigne moyenne sur chaque pas [tg_k, tg_k + h] pour chaque retard : primitive de l'échelon, différenciée
    k0 = np.searchsorted(tc, t0, side="right") - 1
    c0 = phic[max(k0, 0)]
    tcs, dc = tc[k0 + 1:], np.diff(phic[max(k0, 0):])
    if k0 < 0:
        tcs, dc = tc, np.diff(np.r_[c0, phic])
    def moyenne(d):
        # ∫ φ_c(s − d) ds sur [tg_k, tg_k + h] / h
        ta = tcs + d
        prim = lambda x: c0 * (x - t0) + np.sum(dc[None, :] * np.clip(x[:, None] - ta[None, :], 0, None), 1)
        return (prim(tg + h) - prim(tg)) / h
    C = np.stack([moyenne(d) for d in td])            # (n, nst)
    phi = np.full(len(td), phi0, float); w = np.zeros(len(td))
    ws2, amort = ws ** 2, 2 * ze * ws
    out = np.empty((len(td), nst))
    for k in range(nst):
        a = np.clip(ws2 * (C[:, k] - phi) - amort * w, -A, A)
        w = np.clip(w + h * a, -vm, vm)
        phi = phi + h * w
        out[:, k] = phi
    return np.stack([np.interp(t_mes, tg + h, o) for o in out])


NOMS_SERVO = ("t_d", "omega_s", "zeta", "A", "v_max")
# Retard de la lecture de position du servo (la valeur lue date d'environ 4,5 ms) : identifié à part sur le pendule,
# par le rejeu du bras qui « voit » la vraie tête par la réaction (9 sous-pas de 0,5 ms) ; non recalculable ici.
RETARD_LECTURE_SERVO = 0.0045


def servo_ajuste(d, t_debut=20.0, duree=25.0, p0=(0.012, 195.0, 1.0, 2000.0, 9.0), fixes=None, h=1e-3, max_nfev=30):
    """Ajuste (t_d, ω_s, ζ, A, v_max) sur la fenêtre [t_debut, t_debut + duree] (s) de l'essai aléatoire.
    fixes : dict {nom: valeur} des paramètres tenus fixes (ex. {"zeta": 1.0}).
    Jacobien par différences finies calculé en un seul passage vectorisé. Renvoie (paramètres (5,), rms en rad, résultat)."""
    fixes = fixes or {}
    p0 = np.array([fixes.get(n, v) for n, v in zip(NOMS_SERVO, p0)], float)
    lib = np.array([n not in fixes for n in NOMS_SERVO])
    mk = (d["t"] >= t_debut) & (d["t"] <= t_debut + duree)
    t, y = d["t"][mk], d["phi"][mk]
    pas = np.array([1e-3, 3.0, 0.03, 30.0, 0.1])[lib]
    bas = np.array([0.0, 50, 0.2, 200, 1.0])[lib]; haut = np.array([0.04, 600, 4.0, 2e4, 30.0])[lib]
    cache = {}

    def complet(q):
        p = p0.copy(); p[lib] = q
        return p

    def lot(q):
        key = tuple(np.round(q, 12))
        if key not in cache:
            Q = np.vstack([complet(q)] + [complet(q + np.eye(len(q))[i] * pas[i]) for i in range(len(q))])
            cache.clear(); cache[key] = servo_simuler(Q, t, d["tc"], d["phic"], y[0], h)
        return cache[key]

    fun = lambda q: lot(q)[0] - y
    jac = lambda q: ((lot(q)[1:] - lot(q)[0]) / pas[:, None]).T
    f = least_squares(fun, p0[lib], jac=jac, x_scale=pas * 10, bounds=(bas, haut), max_nfev=max_nfev)
    return complet(f.x), float(np.sqrt(np.mean(f.fun ** 2))), f


def servo_vitesse_max(d, lissage=3):
    """Vitesse maximale mesurée de l'arbre du servo (rad/s) : dérivée de la position lue (100 Hz), moyenne glissante
    sur `lissage` intervalles pour atténuer la quantification (4096 pas/tour) ; on retient le 99,9ᵉ centile de |φ̇|."""
    t, p = d["t"], d["phi"]
    v = (p[lissage:] - p[:-lissage]) / (t[lissage:] - t[:-lissage])
    return float(np.percentile(np.abs(v), 99.9)), float(np.max(np.abs(v)))


def servo_constantes(x):
    """Grandeurs dérivées du modèle ajusté : pôles réels (si ζ ≥ 1), 1er ordre équivalent 2ζ/ω_s, retard commande -> tête."""
    td, ws, ze, A, vm = x
    r = np.sqrt(max(ze ** 2 - 1.0, 0.0))
    return dict(t_d_mesure=td, t_d_tete=td - RETARD_LECTURE_SERVO, omega_s=ws, zeta=ze, A=A, v_max=vm,
                tau_equivalent=2 * ze / ws, pole_lent=ws * (ze - r), pole_rapide=ws * (ze + r))


def resume():
    """Toutes les identifications (≈ 15 s sur un cœur) -> dict {nom: valeur recalculée}."""
    p = paliers_escalier()
    kT, rms_kT = poussee_kT(p)
    kQ, Q0, _ = couple_kQ_Q0(p)
    R = echelons_regime()
    a, b, n, rms_F = loi_empirique(paliers_pwm())
    d = servo_donnees()
    x, rms_s, _ = servo_ajuste(d)
    c = servo_constantes(x)
    v99, _ = servo_vitesse_max(d)
    return dict(kT_haut=kT, kQ_haut=kQ, Q0_moteur=Q0, tau_moteur=float(np.median(R[:, 3])),
                retard_moteur=float(np.median(R[:, 2])), F_stat_a=a, F_stat_b=b, servo_omega=c["omega_s"],
                servo_zeta=c["zeta"], servo_tau=c["tau_equivalent"], servo_retard=c["t_d_tete"],
                servo_retard_mesure=c["t_d_mesure"], servo_vitesse_vide=v99, servo_v_max_modele=c["v_max"],
                servo_rms_deg=float(np.degrees(rms_s)))


if __name__ == "__main__":
    import json
    P = json.load(open(os.path.join(ICI, "..", "params", "fusee_params.json")))["parametres"]
    for k, v in resume().items():
        ref = P.get(k, {}).get("valeur")
        print("%-22s %-12.4g %s" % (k, v, "" if ref is None else "simulateur %.4g  écart %+.1f %%" % (ref, 100 * (v / ref - 1))))
