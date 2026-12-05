#!/usr/bin/env python3
"""Figure : pompages réels contre la même loi simulée (paramètres courants de pendule.py) — 14/11/2026."""
import sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import pendule as P
from fit_avance_lib import sim_pompage_traj
fs = sys.argv[1:-1]; sortie = sys.argv[-1]
fig, ax = plt.subplots(len(fs), 1, figsize=(14, 3.2 * len(fs)))
for k, f in enumerate(fs):
    ent = open(f).readline().split(); G, PHM, FRAC = int(ent[3]) / 1000, float(ent[5]), float(ent[7])
    C = np.array([[float(x) for x in l.split()[1].split(",")[1:5]] for l in open(f) if " #C," in l])
    t = (C[:, 0] - C[0, 0]) / 1e6; a = np.unwrap((C[:, 1] * 2 * np.pi / 2400 + np.pi) % (2 * np.pi) - np.pi)
    i0 = np.argmax(C[:, 2] > 0); i_off = i0 + np.argmax(C[i0:, 2] == 0); V = float(np.mean(C[i0:i_off, 3]))
    ts, al = sim_pompage_traj(P.Params(), G, PHM, FRAC, V, 16.0)
    m = (t - t[i0] > -1) & (t - t[i0] < 16)
    ax[k].plot(t[m] - t[i0], np.degrees(a[m]), lw=1.2, label="mesure")
    ax[k].plot(ts, np.degrees(al), "--", lw=1, label="modèle")
    ax[k].set_title(f"pompage gaz {G*100:.0f} %, tête ±{PHM:.0f}°, coupure E ≥ {FRAC}", fontsize=10)
    ax[k].set_ylabel("α (°)"); ax[k].grid()
ax[0].legend(); ax[-1].set_xlabel("t depuis le départ du moteur (s)")
plt.tight_layout(); plt.savefig(sortie, dpi=70)
