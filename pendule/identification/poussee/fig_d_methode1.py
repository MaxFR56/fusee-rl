#!/usr/bin/env python3
"""Figure, méthode 1 : rapport cyclique d calculé palier par palier (28/10, courant + régime),
droite des moindres carrés et loi du firmware AM32 (d_min = 2 %). Sortie moteur-d-methode1-v1.png."""
import os, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
__file__ = os.path.abspath(__file__) if '__file__' in dir() else __file__
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_rpm_paliers.py")).read())
KE, R = 60 / (2 * np.pi * 1900), 0.059
sel = lib & (u >= 0.1)
d = (KE * W + np.sqrt((KE * W) ** 2 + 4 * V * R * I)) / (2 * V)
d1, d0 = np.polyfit(u[sel], d[sel], 1)
fig, ax = plt.subplots(2, 1, figsize=(7, 5.6), sharex=True, gridspec_kw=dict(height_ratios=[3, 1.3]))
x = np.linspace(0, 0.8, 50)
ax[0].plot(x, x, ':', color='0.6', label='$d=u$ (idéal)')
ax[0].plot(x, 0.02 + 0.98 * x, '--', color='tab:green', label='firmware AM32 : $d=0{,}02+0{,}98u$')
ax[0].plot(x, d0 + d1 * x, '-', color='tab:orange', label=('moindres carrés : $d=%.3f+%.3fu$' % (d0, d1)).replace('.', '{,}'))
ax[0].plot(u[sel], d[sel], 'o', color='tab:blue', label='$d_i$ calculé (courant + régime)')
ax[0].set_ylabel('rapport cyclique $d$'); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
ax[0].set_title('Méthode 1 : $d$ palier par palier (28/10, 14 paliers)', fontsize=10)
r = 100 * (d[sel] - (d0 + d1 * u[sel]))
ax[1].axhline(0, color='tab:orange'); ax[1].plot(u[sel], r, 'o', color='tab:blue', label='écart à la droite')
ax[1].plot(u[sel], 100 * (d[sel] - (0.02 + 0.98 * u[sel])), 's', mfc='none', color='tab:green', label='écart au firmware')
ax[1].set_ylabel('écart (points de %)'); ax[1].set_xlabel('commande $u$'); ax[1].grid(alpha=.3); ax[1].legend(fontsize=7)
fig.tight_layout(); fig.savefig("sorties/figures/moteur-d-methode1-v1.png", dpi=120)
print(f"d0={d0:.4f} d1={d1:.4f} ; écarts {np.round(r,2)}")
