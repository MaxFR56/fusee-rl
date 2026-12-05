#!/usr/bin/env python3
"""Modèle physique de poussée statique avec rapport cyclique effectif d(u) = d0 + d1·u ajusté (moindres carrés en grammes)
sur les 213 paliers PWM du 21/10 (11,1 / 12 / 12,6 V). Constantes : k_T, k_Q, Q0 (28/10), K_t = K_e, R (fiche)."""
import csv, glob, os
import numpy as np
from scipy.optimize import least_squares
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import analyse_moteur as AM
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resultats")
FIG = "sorties/figures/moteur-exp-rapport-cyclique-v1.png"
KT, R, KQ, Q0, kT, G = 60 / (2 * np.pi * 1900), 0.059, 1.62e-8, 10.3e-3, 1.569e-6, 9.81e-3
def T_phys(u, V, d0=0.0, d1=1.0):
    dV = np.clip(d0 + d1 * np.asarray(u), 0, 1) * np.asarray(V)
    a, b = KT / R * dV - Q0, KT * KT / R
    W = np.where(a > 0, (-b + np.sqrt(b * b + 4 * a * KQ)) / (2 * KQ), 0.0)
    return kT * W ** 2 / G
L = [p for p in csv.DictReader(open(os.path.join(RES, "paliers_21-10.csv"))) if p['courant_A'] and p['tension_V'] and float(p['courant_A']) < 8.2]
u = np.array([float(p['gaz']) for p in L]); V = np.array([float(p['tension_V']) for p in L]); T = np.array([float(p['poussee_g']) for p in L])
f = least_squares(lambda q: T_phys(u, V, *q) - T, [0.0, 1.0]); d0, d1 = f.x
def stats(P, T, u):
    m = u >= 0.2; r = 100 * (P / T - 1)
    return np.sqrt(np.mean((P - T) ** 2)), np.sqrt(np.mean(r[m] ** 2)), r[m].mean()
E_emp = 6.19 * u * V + 4.31 * (u * V) ** 2
print(f"rapport cyclique effectif : d = {d0:+.4f} + {d1:.4f}·u   (seuil de démarrage u = {(Q0*R/(KT*12)-d0)/d1*100:.1f} % à 12 V)")
for nom, P in (("empirique", E_emp), ("physique d = u", T_phys(u, V)), ("physique d ajusté", T_phys(u, V, d0, d1))):
    a, b, c = stats(P, T, u); print(f"  {nom:20s} rms {a:5.1f} g   rms {b:4.1f} %   biais {c:+.1f} %  (21/10, 213 paliers)")
# validation sur les autres essais (non utilisés pour l'ajustement)
val = {}
for f_ in [f for f in glob.glob(os.path.join(RES, "*cage_P2d_escalier_*.csv")) if not f.endswith("_rd.csv")]:
    for q in AM.paliers(f_[:-4]):
        if q['I'] == q['I'] and q['I'] < 8.2: val.setdefault('PWM cage 24/10', []).append((q['u'], q['V'], q['T']))
for f_ in [f for f in glob.glob(os.path.join(RES, "*dshot_tlm_escalier*.csv")) if not f.endswith(("_rd.csv", "_tlm.csv"))]:
    for q in AM.paliers(f_[:-4]):
        if q['I'] == q['I'] and q['I'] < 8.2 and q['montee']: val.setdefault('DShot cage 28/10', []).append((q['u'], q['V'], q['T']))
for k, LL in val.items():
    uu, VV, TT = map(np.array, zip(*LL))
    for nom, P in (("empirique", 6.19 * uu * VV + 4.31 * (uu * VV) ** 2), ("physique d ajusté", T_phys(uu, VV, d0, d1))):
        a, b, c = stats(P, TT, uu); print(f"  validation {k:16s} {nom:18s} rms {a:5.1f} g   rms {b:4.1f} %   biais {c:+.1f} %")
fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
x = np.linspace(0, 0.8, 200)
for VV, col in ((11.1, 'tab:red'), (12.0, 'tab:gray'), (12.6, 'tab:green')):
    m = np.abs(V - VV) < 0.4
    ax[0].plot(u[m] * 100, T[m], 'o', ms=3, color=col, label=f'mesures {VV} V')
    ax[0].plot(x * 100, T_phys(x, VV, d0, d1), '-', color=col, lw=1.2)
    ax[0].plot(x * 100, 6.19 * x * VV + 4.31 * (x * VV) ** 2, ':', color=col, lw=1)
ax[0].plot([], [], '-', color='k', label='physique, d(u) ajusté'); ax[0].plot([], [], ':', color='k', label='empirique')
ax[0].set_xlabel('commande u (%)'); ax[0].set_ylabel('poussée (g)'); ax[0].grid(alpha=.3); ax[0].legend(fontsize=8); ax[0].set_title('Poussée statique (PWM, 21/10)')
for nom, P, col in (("empirique", E_emp, 'tab:purple'), ("physique, d = u", T_phys(u, V), 'tab:orange'), ("physique, d(u) ajusté", T_phys(u, V, d0, d1), 'tab:blue')):
    ax[1].plot(u * 100, P - T, 'o', ms=3, color=col, label=nom)
ax[1].axhline(0, color='k', lw=1); ax[1].set_xlabel('commande u (%)'); ax[1].set_ylabel('modèle − mesure (g)'); ax[1].grid(alpha=.3); ax[1].legend(fontsize=8)
ax[1].set_title('Écarts')
fig.tight_layout(); fig.savefig(FIG, dpi=120)
