#!/usr/bin/env python3
"""Figure : essai d'échelons du 29/10 avec la consigne de gaz sur les deux graphes.
Sortie moteur-exp-echelons-rpm-v2.png (remplace la v1)."""
import os, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "analyse_echelons_rpm.py")).read()
exec(src.split("# J_r et R ne se séparent pas")[0])
J, R, td = np.load(os.path.join(RES, 'echelons_rpm_fit.npy'))
ws = sim([J, R, td]); t0 = tg[0]
fig, ax = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
GRIS = '0.45'
def consigne(a):
    a2 = a.twinx(); a2.step([c[0] - t0 for c in ch], [c[1] / 10 for c in ch], where='post', color=GRIS, lw=1, label='consigne de gaz (axe de droite)')
    a2.set_ylabel('consigne de gaz (%)', color=GRIS); a2.tick_params(axis='y', colors=GRIS); a2.set_ylim(-5, 100); return a2
c0 = consigne(ax[0])
ax[0].plot(tg - t0, wg * 60 / 2 / np.pi, '.', ms=2, color='tab:blue', label='régime mesuré (télémétrie ESC)')
ax[0].plot(tg - t0, ws * 60 / 2 / np.pi, '-', lw=1, color='tab:orange', label=f'régime simulé ($J_r$ = 1,59·10⁻⁵, $t_d$ = {td*1e3:.1f} ms'.replace('.', ',') + f' ; écart 0,8 %)')
ax[0].set_ylabel('régime (tr/min)'); ax[0].grid(alpha=.3)
h1, l1 = ax[0].get_legend_handles_labels(); h2, l2 = c0.get_legend_handles_labels(); ax[0].legend(h1 + h2, l1 + l2, fontsize=8, loc='upper left')
ax[0].set_title('Essai d\'échelons du 29/10 : consigne, régime mesuré et simulé, poussée')
c1 = consigne(ax[1]); k = te > t0
ax[1].plot(te[k] - t0, g[k], '-', lw=0.6, color='tab:green', label='poussée mesurée (jauge)')
ax[1].plot(te[k] - t0, 1.569e-6 * np.interp(te[k], tg, ws) ** 2 / 9.81e-3, '-', lw=1, color='tab:orange', label='poussée du modèle $k_T\\Omega_{\\rm sim}^2$')
ax[1].set_xlabel('temps (s)'); ax[1].set_ylabel('poussée (g)'); ax[1].grid(alpha=.3)
h1, l1 = ax[1].get_legend_handles_labels(); h2, l2 = c1.get_legend_handles_labels(); ax[1].legend(h1 + h2, l1 + l2, fontsize=8, loc='upper left')
fig.tight_layout(); fig.savefig("sorties/figures/moteur-exp-echelons-rpm-v2.png", dpi=120)
