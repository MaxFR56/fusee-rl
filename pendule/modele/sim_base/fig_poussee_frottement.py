#!/usr/bin/env python3
"""Poussée en place (essai E) : effet du frottement sec du pivot sur la mesure par l'angle d'équilibre — 18/11/2026.
T̃_calc (sans frottement) est sous-estimée de 0 à C'/(a w0²) ; correction au centre de la bande, courbe réajustée.
Sortie poussee-en-place-frottement-v1.png."""
import json, numpy as np
from scipy.optimize import least_squares
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import os
PENDULE_RL = os.environ.get("PENDULE_RL", "pendule_RL")   # racine du projet d'origine du banc (journaux bruts, paramètres)
P = json.load(open(PENDULE_RL + "/sim/params/poussee_20261114.json"))
L = json.load(open(PENDULE_RL + "/sim/params/lachers_20261114.json"))
A, MGR = 0.5434, 2.81
band = L["C_J"] / (A * L["w02"])                         # erreur maximale sur T̃ (m⁻¹)
pal = [r for r in P["paliers"] if r["T_sur_mgr"] == r["T_sur_mgr"]]
uV = np.array([r["u"] * r["V"] for r in pal]); Tc = np.array([r["T_sur_mgr"] for r in pal])
def courbe(q, x): x = np.maximum(x - q[1], 0); return q[0] * x * x + q[2] * x
def ajuste(T): return least_squares(lambda q: courbe(q, uV) - T, [0.015, 0.8, 0.05], bounds=([0, 0, 0], [1, 3, 1])).x
q0 = ajuste(Tc); q1 = ajuste(Tc + band / 2)
print("bande", band, "N", band * MGR, "\nactuelle k,x0,c", q0, "\ncorrigée", q1)
x = np.linspace(0, 6.2, 300)
fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
for a_, zoom in ((ax[0], False), (ax[1], True)):
    a_.errorbar(uV, Tc * MGR, yerr=[np.zeros_like(Tc), band * MGR * np.ones_like(Tc)], fmt='o', ms=4, color='tab:blue', capsize=2, label="mesure (angle d'équilibre), + bande de frottement")
    a_.plot(x, courbe(q0, x) * MGR, '-', color='tab:blue', lw=1, label="courbe en place actuelle (sans frottement)")
    a_.plot(x, courbe(q1, x) * MGR, '--', color='tab:green', lw=1.5, label="courbe corrigée (milieu de la bande)")
    a_.plot(x, (6.19 * x + 4.31 * x * x) * 1.035 * 0.98 * 9.81e-3, ':', color='tab:red', label="banc, jauge (§ 4)")
    xf = np.maximum(x - 0.11, 0); a_.plot(x, (0.01545 * xf * xf + 0.02219 * xf) * MGR, '-.', color='0.4', label="force mesurée au banc (sim-fidele)")
    a_.set_xlabel("tension effective uV (V)"); a_.set_ylabel("poussée (N)"); a_.grid(alpha=.3)
    if zoom: a_.set_xlim(0, 3.2); a_.set_ylim(-0.02, 0.6); a_.set_title("zoom bas gaz (gaz < 27 %)", fontsize=10)
    else: a_.set_title("poussée en place (essai E, 14/11)", fontsize=10); a_.legend(fontsize=7, loc='upper left')
fig.tight_layout(); fig.savefig("sorties/figures/poussee-en-place-frottement-v1.png", dpi=110)
for u in (0.1, 0.2, 0.3, 0.5):
    xx = u * 11.8; print(f"u={u:.0%}  actuelle {courbe(q0, xx)*MGR:.3f} N  corrigée {courbe(q1, xx)*MGR:.3f} N  écart {(courbe(q1,xx)-courbe(q0,xx))*MGR:.3f} N ({(courbe(q1,xx)/courbe(q0,xx)-1)*100:+.0f} %)")
