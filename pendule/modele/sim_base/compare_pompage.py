#!/usr/bin/env python3
"""Compare un pompage réel (banc/essais/pompage.py) à la même loi simulée dans le modèle — 14/11/2026.

Loi : contrôle à 100 Hz, α̇ sur 10 ms, φ = −φmax·sign(α̇) (coup de démarrage +φmax si immobile), gaz constant,
coupure à E/E_sommet ≥ FRAC. Les paramètres de la loi sont lus dans l'en-tête du journal.
Usage : python3 compare_pompage.py essai.log
"""
import sys
import numpy as np
from scipy.signal import savgol_filter
from pendule import Params, acc_bras, acc_servo

f = sys.argv[1]
ent = open(f).readline().split()
G, PHM, FRAC = int(ent[3]) / 1000, float(ent[5]), float(ent[7])
C = np.array([[float(x) for x in l.split()[1].split(",")[1:5]] for l in open(f) if " #C," in l])
t = (C[:, 0] - C[0, 0]) / 1e6
a = np.unwrap((C[:, 1] * 2 * np.pi / 2400 + np.pi) % (2 * np.pi) - np.pi)
i0 = np.argmax(C[:, 2] > 0); t_on = t[i0]; i_off = i0 + np.argmax(C[i0:, 2] == 0)
V = float(np.mean(C[i0:i_off, 3]))
v = savgol_filter(a, 51, 3, deriv=1)
idx = np.where(np.diff(np.sign(v)) != 0)[0] + 1
pm = [(t[i] - t_on, np.degrees(a[i])) for i in idx if abs(a[i]) > np.radians(10) and t[i] - t_on < 15]

p = Params(); h = 0.0005; n = int(15 / h); PH = np.radians(PHM)
al = v_ = phi = w = tt = 0.0; phic = 0.0; pompe = True; hist = []; west = 0.0; out = np.empty(n); tcut = None
cmdb = [0.0] * (int(round(p.s_td / h)) + 1); gb = [0.0] * (int(round(p.t_d / h)) + 1)
for k in range(n):
    if k % 20 == 0:
        hist = (hist + [al])[-2:]
        if len(hist) == 2: west = (hist[1] - hist[0]) / 0.01
        E = (0.5 * west**2 + p.w02 * (1 - np.cos(al))) / (2 * p.w02)
        if pompe and E >= FRAC: pompe = False; tcut = k * h
        phic = (-PH * np.sign(west) if abs(west) > 0.05 else (phic if phic else PH)) if pompe else 0.0
    cmdb.append(phic); c = cmdb.pop(0); gb.append(G if pompe else 0.0); gv = gb.pop(0)
    ww = acc_servo(p, phi, w, c); w += h * ww; phi += h * w
    tt += (p.t_ss(gv, V) - tt) * (1 - np.exp(-h / p.tau_m))
    v_ += h * acc_bras(p, al, v_, phi, w, ww, tt); al += h * v_
    out[k] = al
ts = np.arange(n) * h
vs = np.gradient(out)
ids = np.where(np.diff(np.sign(vs)) != 0)[0] + 1
ps = [(ts[i], np.degrees(out[i])) for i in ids if abs(out[i]) > np.radians(10)]
print(f"gaz {G*100:.0f} %, φmax {PHM:.0f}°, coupure E ≥ {FRAC}, bus {V:.2f} V")
print(" n°   mesuré            simulé")
for k in range(min(len(pm), len(ps), 14)):
    print(f"{k+1:3d}  {pm[k][0]:5.2f} s {pm[k][1]:+7.1f}°   {ps[k][0]:5.2f} s {ps[k][1]:+7.1f}°   écart {ps[k][1]-pm[k][1]:+5.1f}°")
print(f"coupure : mesurée {t[i_off]-t_on:.2f} s, simulée {tcut if tcut is None else round(tcut, 2)} s")
