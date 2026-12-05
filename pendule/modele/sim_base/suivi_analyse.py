#!/usr/bin/env python3
"""Analyse d'un suivi de consigne réel (#K de swingup.py) contre la prédiction — 14/11/2026.
Usage : python3 suivi_analyse.py essai.log prediction.npz amp_deg freq_hz figure.png"""
import sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
f, fp, amp, fr, ffig = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
L = [(float(l.split()[0]), l.split()[1].split(",")) for l in open(f) if " #L," in l]
K = {round(float(l.split()[0]), 2): [float(x) for x in l.split()[1].split(",")[1:]] for l in open(f) if " #K," in l}
tb = [float(l.split()[0]) for l in open(f) if "#BASCULE" in l][0]
t = np.array([x[0] for x in L]); d = np.degrees([(float(r[2]) - np.pi + np.pi) % (2 * np.pi) - np.pi for _, r in L])
ref = amp * np.sin(2 * np.pi * fr * (t - tb - 3)) * ((t - tb - 3 >= 0) & (t - tb - 3 < 30))
m = (t > tb + 8) & (t < tb + 33)
X = np.c_[np.sin(2 * np.pi * fr * (t[m] - tb - 3)), np.cos(2 * np.pi * fr * (t[m] - tb - 3)), np.ones(m.sum())]
cf = np.linalg.lstsq(X, d[m], rcond=None)[0]
print(f"réel : erreur rms {np.sqrt(np.mean((d[m] - ref[m]) ** 2)):.2f}°, gain {np.hypot(cf[0], cf[1]) / amp:.3f}, phase {np.degrees(np.arctan2(cf[1], cf[0])):+.1f}°, sorties {sum(1 for l in open(f) if '#SORTIE' in l and float(l.split()[0]) > tb + 3)}")
pr = np.load(fp); ts = pr["t"] - float(pr["t_bascule"]) + tb
ds = np.degrees((pr["alpha"] - np.pi + np.pi) % (2 * np.pi) - np.pi)
ms = (ts > tb + 8) & (ts < tb + 33); refs = amp * np.sin(2 * np.pi * fr * (ts[ms] - tb - 3))
print(f"simulé : erreur rms {np.sqrt(np.mean((ds[ms] - refs) ** 2)):.2f}°")
fig, ax = plt.subplots(2, 1, figsize=(15, 7), sharex=True)
w = (t > tb - 1) & (t < tb + 36)
ax[0].plot(t[w] - tb, ref[w], "k--", lw=1, label="consigne"); ax[0].plot(t[w] - tb, d[w], lw=1.2, label="réalité")
ws = (ts > tb - 1) & (ts < tb + 36); ax[0].plot(ts[ws] - tb, ds[ws], ":", lw=1.2, label="simulation (prédite avant)")
ax[0].set_ylim(-35, 35); ax[0].set_ylabel("écart au sommet (°)"); ax[0].grid(); ax[0].legend()
ax[1].plot(t[w] - tb, [float(r[8]) / 10 for (_, r), ok in zip(L, w) if ok], lw=1, label="gaz réel")
ax[1].plot(ts[ws] - tb, pr["gaz"][ws] * 100, ":", lw=1, label="gaz simulé"); ax[1].set_ylabel("gaz (%)"); ax[1].grid(); ax[1].legend(); ax[1].set_xlabel("t depuis la 1re bascule (s)")
plt.tight_layout(); plt.savefig(ffig, dpi=70)
