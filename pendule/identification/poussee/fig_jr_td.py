#!/usr/bin/env python3
"""Figure : effet de J_r et t_d sur un échelon (29/10, 45 -> 60 %). Sortie moteur-jr-td-effet-v1.png."""
import os, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "analyse_echelons_rpm.py")).read()
src = src.split("# J_r et R ne se séparent pas")[0]          # données + sim(), sans l'ajustement ni la figure
exec(src)
J, R, td = np.load(os.path.join(RES, 'echelons_rpm_fit.npy'))
t0 = [c[0] for c in ch if c[1] == 600][0]                    # premier passage 45 -> 60 %
cas = [("ajusté : $J_r$ = 1,59·10⁻⁵, $t_d$ = 2,6 ms", J, td, 'tab:orange', '-'),
       ("$J_r$ × 2", 2 * J, td, 'tab:red', '--'),
       ("$t_d$ + 10 ms", J, td + 0.010, 'tab:green', '--')]
fig, ax = plt.subplots(figsize=(7, 4))
m = (tg > t0 - 0.03) & (tg < t0 + 0.2)
ax.plot((tg[m] - t0) * 1e3, wg[m], 'o', ms=3, color='tab:blue', label='mesuré (télémétrie ESC)')
for nom, Jq, tq, col, ls in cas:
    ws = sim([Jq, R, tq]); ax.plot((tg[m] - t0) * 1e3, ws[m], ls, color=col, label=nom)
ax.axvline(0, color='0.5', lw=.8); ax.text(2, wg[m].max() - 10, 'ordre 45 → 60 %', fontsize=8, color='0.4')
ax.set_xlabel('temps après l\'ordre (ms)'); ax.set_ylabel('Ω (rad/s)'); ax.grid(alpha=.3); ax.legend(fontsize=8)
ax.set_title('$J_r$ change la pente, $t_d$ décale le départ', fontsize=10)
fig.tight_layout(); fig.savefig("sorties/figures/moteur-jr-td-effet-v1.png", dpi=120)
