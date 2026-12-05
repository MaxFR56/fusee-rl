#!/usr/bin/env python3
"""Figures du 21/11/2026 pour les détails du NMPC :
  nmpc-observateur-v1 : à quoi sert l'observateur (vitesse estimée, accélération parasite d) — simulation d'un balancement libre
  nmpc-instabilite-v1 : constante de temps du mode instable au sommet (0,21 s)
  nmpc-cout-dt-v1     : pourquoi Δt_k devant ℓ dans le coût (somme ≈ aire sous la courbe)"""
import os, sys, copy
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sim"))
import pendule as P
DOS = sys.argv[1]
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False})
TS, NS = 0.01, 20; H = TS / NS
pn = P.Params(); pv = copy.copy(pn)
pv.bJ *= 1.5; pv.CJ *= 1.5; pv.couple_par = 0.05 / 0.122            # « vrai » pendule : frottements faux + couple parasite 0,05 N·m
def pas(p, a, v, d=0.0):
    for _ in range(NS):
        acc = P.acc_bras(p, a, v, 0.0, 0.0, 0.0, 0.0) + d; v += H * acc; a += H * v
    return a, v
# ---------------- 1. observateur
T = 6.0; n = int(T / TS); q = 2 * np.pi / 2400
a, v = np.radians(100.0), 0.0                                      # lâché à 100° du bas
L = np.array([0.699, 37.7, 72.6])
ah, vh, dh = None, None, 0.0; dif_f = 0.0; prev = None
R = []
for k in range(n):
    a, v = pas(pv, a, v)
    am = np.round(a / q) * q                                        # mesure quantifiée (codeur 2400 pas)
    if ah is None: ah, vh = am, 0.0; prev = am
    ap, vp = pas(pn, ah, vh, dh)                                    # 1. prédire (modèle nominal + d)
    e = am - ap                                                     # 2. écart
    ah, vh, dh = ap + L[0] * e, vp + L[1] * e, dh + L[2] * e        # 3. corriger
    dif = (am - prev) / TS; prev = am                               # dérivée brute de la mesure
    dif_f += TS / (TS + 0.015) * (dif - dif_f)                      # filtrée 15 ms (comme au banc)
    vrai_d = P.acc_bras(pv, a, v, 0, 0, 0, 0) - P.acc_bras(pn, a, v, 0, 0, 0, 0)
    R.append((k * TS, a, v, am, vh, dif, dif_f, dh, vrai_d))
R = np.array(R); t = R[:, 0]
fig, ax = plt.subplots(3, 1, figsize=(13, 10.5), gridspec_kw=dict(height_ratios=[1.2, 1, 1]))
z = (t > 2.45) & (t < 2.85)
ax[0].plot(t[z], R[z, 5], "o-", color="0.6", ms=3, lw=1, label="dérivée brute de la mesure (θₖ − θₖ₋₁)/Δt")
ax[0].plot(t[z], R[z, 6], color="#e67e22", lw=2, label="dérivée filtrée 15 ms (méthode du banc)")
ax[0].plot(t[z], R[z, 2], color="k", lw=2.6, label="vraie vitesse (simulation)")
ax[0].plot(t[z], R[z, 4], "--", color="#2a78d6", lw=2.4, label="observateur : modèle + correction (gains de Kalman)")
ax[0].set_ylabel("θ̇ (rad/s)"); ax[0].legend(fontsize=9, loc="lower center"); ax[0].grid(alpha=0.3)
ax[0].set_title("(a) Zoom sur 0,4 s : la mesure est un angle quantifié (0,15°) ; la vitesse, dont le NMPC a besoin, doit être reconstruite",
                loc="left", fontsize=10.5)
m = t > 1
eb = np.sqrt(np.mean((R[m, 5] - R[m, 2]) ** 2)); ef = np.sqrt(np.mean((R[m, 6] - R[m, 2]) ** 2)); eo = np.sqrt(np.mean((R[m, 4] - R[m, 2]) ** 2))
ax[1].plot(t, R[:, 5] - R[:, 2], color="0.6", lw=0.8, label=f"brute : bruit (marches de 0,26 rad/s) — rms {eb:.2f} rad/s")
ax[1].plot(t, R[:, 6] - R[:, 2], color="#e67e22", lw=1.4, label=f"filtrée : moins de bruit mais en retard — rms {ef:.2f} rad/s")
ax[1].plot(t, R[:, 4] - R[:, 2], color="#2a78d6", lw=1.6, label=f"observateur : ni bruit ni retard — rms {eo:.3f} rad/s")
ax[1].axhline(0, color="k", lw=0.8); ax[1].set_ylabel("erreur sur θ̇ (rad/s)"); ax[1].set_ylim(-0.8, 0.8)
ax[1].legend(fontsize=9, loc="upper right", ncol=1); ax[1].grid(alpha=0.3); ax[1].set_xlim(0, T)
ax[1].set_title("(b) Erreur de chaque méthode sur 6 s de balancement : l'observateur est 4 à 10 fois plus juste", loc="left", fontsize=10.5)
ax[2].plot(t, R[:, 8], color="k", lw=2.2, label="accélération que le modèle nominal n'explique pas (vraie)")
ax[2].plot(t, R[:, 7], "--", color="#2a78d6", lw=1.6, label="d estimé par l'observateur")
ax[2].set_ylabel("rad/s²"); ax[2].set_xlabel("t (s)"); ax[2].legend(fontsize=9, loc="upper right"); ax[2].grid(alpha=0.3); ax[2].set_xlim(0, T)
ax[2].set_title("(c) d suit la partie lente de ce que le modèle ignore (couple parasite 0,05 N·m + frottements 1,5× trop forts) ; le NMPC la compense",
                loc="left", fontsize=10.5)
fig.tight_layout(); fig.savefig(os.path.join(DOS, "nmpc-observateur-v1.png"), dpi=130, bbox_inches="tight"); plt.close(fig)
print("observateur rms", eb, ef, eo)
# ---------------- 2. instabilité au sommet
w02, b = pn.w02, pn.bJ
lam = (-b + np.sqrt(b * b + 4 * w02)) / 2; tau = 1 / lam
fig, ax = plt.subplots(figsize=(12, 4.6))
tt = np.linspace(0, 1.0, 400)
ax.plot(tt, np.exp(lam * tt), color="#c0392b", lw=2.5, label=f"écart au sommet / écart de départ = e^(λt), λ = {lam:.2f} s⁻¹")
for m, txt in ((1, "×e = ×2,7"), (np.log(10) / (lam * tau), "×10"), (3, "×20")):
    x = m * tau
    if x <= 1.0:
        ax.plot(x, np.exp(lam * x), "o", color="k"); ax.annotate(f"{x*1000:.0f} ms : {txt}", (x, np.exp(lam * x)), textcoords="offset points", xytext=(-60, 10), fontsize=9.5)
ax.axvline(tau, color="0.5", ls=":"); ax.text(tau + 0.01, 60, f"τ = 1/λ = {tau*1000:.0f} ms", fontsize=10)
ax.axvline(1.0, color="#2a78d6", ls="--"); ax.text(0.83, 100, "fin de l'horizon\n(1 s ≈ 4,8 τ)", color="#2a78d6", fontsize=10)
ax.set_xlabel("temps (s), sans aucune commande"); ax.set_ylabel("amplification de l'écart"); ax.set_ylim(0, 130); ax.grid(alpha=0.3)
ax.legend(loc="upper left", fontsize=10)
ax.set_title(f"Au sommet, sans commande, un petit écart grandit comme e^(λt) : λ racine de λ² + b'λ − ω₀² = 0, ω₀² = {w02:.1f} s⁻², b' = {b:.3f} s⁻¹",
             loc="left", fontsize=10.5)
fig.tight_layout(); fig.savefig(os.path.join(DOS, "nmpc-instabilite-v1.png"), dpi=130, bbox_inches="tight"); plt.close(fig)
print("lambda", lam, "tau", tau)
# ---------------- 3. Δt_k dans le coût
dts = np.r_[np.full(10, 0.01), np.full(30, 0.03)]; tn = np.r_[0, np.cumsum(dts)]
l = lambda x: 0.2 + np.exp(-x / 0.25)                               # un coût qui baisse le long du plan (exemple)
fig, ax = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
xx = np.linspace(0, 1, 400)
for j, (avec, titre) in enumerate(((True, "(a) Avec Δtₖ : chaque nœud pèse sa durée → la somme ≈ l'aire sous ℓ(t)"),
                                   (False, "(b) Sans Δtₖ : chaque nœud pèse autant → le début (nœuds serrés) compte trop"))):
    a_ = ax[j]; a_.plot(xx, l(xx), color="k", lw=2, label="coût instantané ℓ(t) le long du plan")
    tot = 0
    for k in range(40):
        poids = dts[k] if avec else 0.01                            # sans Δt : même largeur pour tous (on dessine 1 unité = 10 ms)
        x0 = tn[k] if avec else k * 0.01 * (1 / 0.4)
        c = "#2a78d6" if k < 10 else "#1abc9c"
        if avec: a_.add_patch(plt.Rectangle((tn[k], 0), dts[k], l(tn[k]), fc=c, ec="white", alpha=0.6))
        else:    a_.add_patch(plt.Rectangle((tn[k], 0), dts[k], l(tn[k]) * (0.01 / dts[k]), fc=c, ec="white", alpha=0.6))
        tot += l(tn[k]) * (dts[k] if avec else 1)
    a_.set_xlabel("temps dans le plan (s)"); a_.set_title(titre, loc="left", fontsize=10.5); a_.grid(alpha=0.3); a_.set_xlim(0, 1)
    a_.text(0.45, 1.05, "10 nœuds de 10 ms (bleu) puis 30 de 30 ms (vert)", fontsize=9.5)
ax[0].set_ylabel("ℓ"); ax[0].legend(loc="upper right", fontsize=9.5)
aire = np.trapezoid(l(xx), xx) if hasattr(np, "trapezoid") else np.trapz(l(xx), xx)
ax[0].text(0.35, 0.75, f"Σ Δtₖ ℓₖ = {sum(l(tn[k]) * dts[k] for k in range(40)):.3f}\naire exacte = {aire:.3f}", fontsize=10, color="#1f5fa8")
ax[1].text(0.35, 0.75, "les nœuds de 30 ms ne pèsent que le tiers\nde ce qu'ils représentent : la fin du plan\nest sous-évaluée par rapport au début", fontsize=10, color="#922b21")
ax[0].set_ylim(0, 1.25)
fig.tight_layout(); fig.savefig(os.path.join(DOS, "nmpc-cout-dt-v1.png"), dpi=130, bbox_inches="tight"); plt.close(fig)
print("ok")
