#!/usr/bin/env python3
"""Schéma : bras près du sommet, tête tournée de φ, centre de gravité de la tête décentré (r2),
poussée. Sortie schema-sommet-lqr-v1.png. 18/11/2026."""
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Arc, FancyArrowPatch
th, ph = np.radians(12), np.radians(35)        # exagérés pour la lisibilité
L, d = 1.0, 0.16
fig, ax = plt.subplots(figsize=(6.2, 6.4)); ax.set_aspect('equal'); ax.axis('off')
P = np.array([0, 0]); u = np.array([-np.sin(th), np.cos(th)])          # θ > 0 : bras penché à gauche (sens anti-horaire)
H = P + L * u
ax.plot([0, 0], [0, 1.25], ':', color='0.6'); ax.text(0.02, 1.27, 'verticale (sommet, θ = 0)', fontsize=8, color='0.4')
ax.plot(*zip(P, H), color='0.25', lw=6, solid_capstyle='round'); ax.plot(*P, 'ko', ms=8)
ax.text(-0.12, -0.07, 'pivot', fontsize=9)
ax.add_patch(Arc(P, 0.5, 0.5, theta1=90, theta2=90 + np.degrees(th), color='tab:blue', lw=1.5)); ax.text(-0.09, 0.32, 'θ', color='tab:blue', fontsize=12)
v = np.array([-np.sin(th + ph), np.cos(th + ph)])                      # axe de la tête (direction de l'hélice)
G = H + d * v
ax.plot(*zip(H - 0.05 * v, H + 0.22 * v), color='tab:purple', lw=4); ax.plot(*zip(H, H + 0.25 * u), ':', color='0.5')
ax.plot(*H, 'o', color='tab:purple', ms=9); ax.text(H[0] + 0.03, H[1] - 0.06, 'axe du servo', fontsize=8, color='tab:purple')
ax.plot(*G, 'o', color='tab:red', ms=7); ax.text(G[0] + 0.04, G[1] - 0.02, 'CdG de la tête\n(à d de l\'axe)', fontsize=8, color='tab:red')
ax.add_patch(Arc(H, 0.36, 0.36, theta1=90 + np.degrees(th), theta2=90 + np.degrees(th + ph), color='tab:purple', lw=1.5))
ax.text(H[0] - 0.12, H[1] + 0.2, 'φ', color='tab:purple', fontsize=12)
T = v                                                                  # poussée le long de l'axe du moteur (fait l'angle φ avec le bras)
ax.add_patch(FancyArrowPatch(H, H + 0.35 * T, arrowstyle='-|>', mutation_scale=15, color='tab:green', lw=2))
ax.text(*(H + 0.36 * T + np.array([-0.27, 0.02])), 'poussée T', color='tab:green', fontsize=9)
ax.add_patch(FancyArrowPatch(G, G + np.array([0, -0.2]), arrowstyle='-|>', mutation_scale=12, color='tab:red', lw=1.5))
ax.text(G[0] + 0.02, G[1] - 0.2, '$m_h g$', color='tab:red', fontsize=9)
Cb = P + 0.45 * u
ax.add_patch(FancyArrowPatch(Cb, Cb + np.array([0, -0.32]), arrowstyle='-|>', mutation_scale=14, color='0.3', lw=2))
ax.text(Cb[0] - 0.42, Cb[1] - 0.3, '$mg$ (bras + tête)', color='0.3', fontsize=9)
ax.set_xlim(-0.75, 0.55); ax.set_ylim(-0.15, 1.35)
ax.set_title("Près du sommet : gravité du bras (≈ θ), gravité de la tête décentrée (r₂ φ),\npoussée (−a T φ) — angles exagérés", fontsize=9)
fig.tight_layout(); fig.savefig("sorties/figures/schema-sommet-lqr-v1.png", dpi=120)
