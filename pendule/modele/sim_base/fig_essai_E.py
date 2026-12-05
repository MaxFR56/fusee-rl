#!/usr/bin/env python3
"""Essai E (14/11) : déroulement (gaz, tête, angle du bras), poussée calculée par palier et moindres carrés de la courbe
T/mgr = k·x² + c·x, x = max(0, uV − x0) — 18/11/2026. Sortie essai-E-poussee-v1.png."""
import json, numpy as np
from scipy.optimize import least_squares
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import os
PENDULE_RL = os.environ.get("PENDULE_RL", "pendule_RL")   # racine du projet d'origine du banc (journaux bruts, paramètres)
f = PENDULE_RL + "/banc/essais/donnees/20261114_145306_poussee_E.log"
P = json.load(open(PENDULE_RL + "/sim/params/poussee_20261114.json"))
seq = json.loads(open(f).readline()[len("# sequence "):])
phi0 = json.load(open(PENDULE_RL + "/sim/params/tete_20261114.json"))["phi0"]
C, S = [], []
for l in open(f):
    if " #C," in l: m = l.split()[1].split(","); C.append([float(l.split()[0]), float(m[2]), float(m[3])])
    elif " #S," in l: m = l.split()[1].split(","); S.append([float(l.split()[0]), float(m[2])])
C, S = np.array(C), np.array(S); t0 = C[0, 0]
th = np.degrees((C[:, 1] * 2 * np.pi / 2400 + np.pi) % (2 * np.pi) - np.pi); gz = C[:, 2] / 10
ph = -np.degrees((S[:, 1] - phi0) * 2 * np.pi / 4096)
pal = [r for r in P["paliers"] if r["T_sur_mgr"] == r["T_sur_mgr"]]
uV = np.array([r["u"] * r["V"] for r in pal]); T = np.array([r["T_sur_mgr"] for r in pal]); cote = np.array([np.sign(r["phi_deg"]) for r in pal])
def courbe(q, x): x = np.maximum(x - q[1], 0); return q[0] * x * x + q[2] * x
sol = least_squares(lambda q: courbe(q, uV) - T, [0.015, 0.8, 0.05], bounds=([0, 0, 0], [1, 3, 1])); q = sol.x
print("k, x0, c =", q, " rms rel", np.sqrt(np.mean(((courbe(q, uV) - T) / T)[uV > 1.5] ** 2)))
fig = plt.figure(figsize=(13, 8)); g = fig.add_gridspec(2, 2, height_ratios=[1, 1.1])
a = fig.add_subplot(g[0, :]); a2 = a.twinx()
a.plot(C[:, 0] - t0, th, color='tab:blue', lw=1, label="angle du bras depuis le bas δ (°)")
a.plot(S[:, 0] - t0, ph / 10, color='tab:purple', lw=1, label="tête φ (°/10)")
a2.step(C[:, 0] - t0, gz, where='post', color='0.5', lw=1, label="gaz (%, axe de droite)")
a.set_xlabel("temps (s)"); a.set_ylabel("angle (°)"); a2.set_ylabel("gaz (%)", color='0.5'); a.grid(alpha=.3)
h1, l1 = a.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels(); a.legend(h1 + h2, l1 + l2, fontsize=8, loc='lower left')
a.set_title("essai E : paliers de gaz 10 → 50 %, tête à +90° puis −90° ; équilibre lu sur les 3 dernières secondes de chaque palier", fontsize=10)
b = fig.add_subplot(g[1, 0]); x = np.linspace(0, 6.2, 300)
b.plot(uV[cote > 0], T[cote > 0], 'o', color='tab:orange', label="tête à +90° (bras côté δ < 0)")
b.plot(uV[cote < 0], T[cote < 0], 's', mfc='none', color='tab:green', label="tête à −90° (bras côté δ > 0)")
b.plot(x, courbe(q, x), '-', color='k', lw=1, label=f"moindres carrés : k = {q[0]:.4f}, x0 = {q[1]:.3f} V, c = {q[2]:.4f}".replace('.', ','))
b.set_xlabel("tension effective uV (V)"); b.set_ylabel("T/mgr (1/m)"); b.grid(alpha=.3); b.legend(fontsize=7)
b.set_title("poussée calculée par palier (formule sans f ni c_par) et courbe ajustée", fontsize=10)
c_ = fig.add_subplot(g[1, 1]); c_.axhline(0, color='k', lw=.8)
c_.plot(uV[cote > 0], (T - courbe(q, uV))[cote > 0], 'o', color='tab:orange'); c_.plot(uV[cote < 0], (T - courbe(q, uV))[cote < 0], 's', mfc='none', color='tab:green')
c_.set_xlabel("tension effective uV (V)"); c_.set_ylabel("mesure − courbe (1/m)"); c_.grid(alpha=.3); c_.set_title("résidus", fontsize=10)
fig.tight_layout(); fig.savefig("sorties/figures/essai-E-poussee-v1.png", dpi=105)
