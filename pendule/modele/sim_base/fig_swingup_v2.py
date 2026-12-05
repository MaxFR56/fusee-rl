#!/usr/bin/env python3
"""Figure : swing-up n°1 (14/11), réel contre prédiction, angle ramené à l'écart au sommet θ ∈ ]−180°, 180°].
Sortie swingup-reel-vs-sim-1-v3.png. 18/11/2026."""
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import os
PENDULE_RL = os.environ.get("PENDULE_RL", "pendule_RL")   # racine du projet d'origine du banc (journaux bruts, paramètres)
P = np.load("predictions/swingup_E110.npz")
f = PENDULE_RL + "/banc/essais/donnees/20261114_172254_swingup_E110.log"
C, S = [], []
for l in open(f):
    if " #C," in l: m = l.split()[1].split(","); C.append([float(m[1]), float(m[2]), float(m[3])])
    elif " #S," in l: m = l.split()[1].split(","); S.append([float(m[1]), float(m[2])])
C, S = np.array(C), np.array(S); t0 = C[np.argmax(C[:, 2] > 0), 0]
tc = (C[:, 0] - t0) / 1e6; ts = (S[:, 0] - t0) / 1e6
al = C[:, 1] * 2 * np.pi / 2400                                    # depuis le bas
th = np.degrees(np.unwrap(al)); th = th - 360 * np.round(th[np.argmin(np.abs(tc))] / 360)   # angle cumulé depuis le bas, 0 au départ
ph = -np.degrees((S[:, 1] - 2112.65) * 2 * np.pi / 4096)
ths = np.degrees(np.unwrap(P["alpha"]))
fig, ax = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
m = (tc > -0.5) & (tc < 10)
ax[0].plot(tc[m], th[m], '-', lw=1.6, color='tab:blue', label='réel')
ms = P["t"] < 10; ax[0].plot(P["t"][ms], ths[ms], '--', lw=1.4, color='tab:orange', label='simulation (prédite avant l\'essai)')
for k in range(-3, 2):
    y = 180 + 360 * k; ax[0].axhspan(y - 20, y + 20, color='#e3f2e3', zorder=0); ax[0].axhline(y, color='g', lw=.8, ls=':')
    if y < 200: ax[0].text(9.85, y + 25, 'sommet', fontsize=7, color='g', ha='right')
ax[0].axvline(5.4, color='tab:orange', lw=.8); ax[0].axvline(7.0, color='tab:blue', lw=.8)
ax[0].text(5.45, 120, 'LQR (sim)', color='tab:orange', fontsize=8); ax[0].text(7.05, 120, 'LQR (réel)', color='tab:blue', fontsize=8)
ax[0].set_ylabel('angle du bras depuis le bas,\ncumulé (°)'); ax[0].set_ylim(-1000, 250); ax[0].legend(fontsize=8, loc='lower left')
ax[0].set_title('Swing-up n°1 : tenu au sommet dès 5,4 s en simulation, 7,0 s en réel (un tour de plus) ; vert : sommets (180° + n·360°) et zone de bascule ±20°', fontsize=10)
ax[1].plot(ts[(ts > -0.5) & (ts < 10)], ph[(ts > -0.5) & (ts < 10)], color='tab:blue', lw=1, label='tête réelle')
ax[1].plot(P["t"][ms], np.degrees(P["phi"][ms]), '--', color='tab:orange', lw=1, label='tête simulée'); ax[1].set_ylabel('tête φ (°)'); ax[1].legend(fontsize=8)
ax[2].plot(tc[m], C[m, 2] / 10, color='tab:blue', lw=1, label='gaz réel'); ax[2].plot(P["t"][ms], P["gaz"][ms] * 100, '--', color='tab:orange', lw=1, label='gaz simulé')
ax[2].set_ylabel('gaz (%)'); ax[2].set_xlabel('temps depuis le démarrage du moteur (s)'); ax[2].legend(fontsize=8)
for a in ax: a.grid(alpha=.3)
fig.tight_layout(); fig.savefig("sorties/figures/swingup-reel-vs-sim-1-v3.png", dpi=100)
