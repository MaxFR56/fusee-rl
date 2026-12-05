#!/usr/bin/env python3
"""Régime par télémétrie AM32 (28/10, DShot300, cage P2d) : k_T, k_Q, Ω(u). Montée seule (la jauge a dérivé
de +11 g pendant la descente). Pôles : EMAX ECO II 2207 = 14 pôles -> 7 paires. Figure moteur-exp-rpm-v1.png."""
import csv, glob, os, statistics as st
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resultats")
FIG = None
PP, KT_MOT, G = 7, 60 / (2 * np.pi * 1900), 9.81e-3
base = sorted(glob.glob(os.path.join(RES, "*dshot_tlm_escalier_5-100pc.csv")))[-1][:-4]
d = list(csv.DictReader(open(base + ".csv"))); r = list(csv.DictReader(open(base + "_rd.csv"))); t = list(csv.DictReader(open(base + "_tlm.csv")))
ts = np.array([float(x['t_s']) for x in d]); pm = np.array([int(x['gaz_pm']) for x in d]); g = np.array([float(x['g']) for x in d])
tr = np.array([float(x['t_s']) for x in r]); Ir = np.array([float(x['A']) for x in r]); Vr = np.array([float(x['V']) for x in r])
tt = np.array([float(x['t_s']) for x in t]); er = np.array([float(x['erpm']) for x in t])
rows, i, prev = [], 0, 0
while i < len(pm):
    j = i
    while j < len(pm) and pm[j] == pm[i]: j += 1
    if pm[i] > prev and j - i > 20:                    # paliers montants seulement
        a, b = ts[i], ts[j - 1]; m = (a + b) / 2
        k = (ts >= m) & (ts <= b); kr = (tr >= m) & (tr <= b); kt = (tt >= m) & (tt <= b)
        if kt.any() and kr.any():
            rows.append(dict(u=pm[i] / 1000, T=g[k].mean() * G, I=Ir[kr].mean(), V=Vr[kr].mean(),
                             W=er[kt].mean() / PP * 2 * np.pi / 60))
    prev = pm[i]; i = j
u = np.array([x['u'] for x in rows]); T = np.array([x['T'] for x in rows]); I = np.array([x['I'] for x in rows])
V = np.array([x['V'] for x in rows]); W = np.array([x['W'] for x in rows])
lib = I < 8.3
kT = np.sum(T[lib] * W[lib] ** 2) / np.sum(W[lib] ** 4)
Qm = KT_MOT * I / u                                   # couple moteur ≈ K_t × I_moteur, I_moteur ≈ I_alim / u
sel = lib & (u >= 0.2)
A = np.c_[np.ones(sel.sum()), W[sel] ** 2]
Q0, kQ = np.linalg.lstsq(A, Qm[sel], rcond=None)[0]   # Q_m = Q0 (pertes : frottements, fer, ESC) + k_Q Ω²
Pm = V * I                                            # puissance électrique
print("u   T(N)   I(A)   rpm   Ω(rad/s)  T/Ω²(1e-6)  Q_m(mN·m)  Q/Ω²(1e-9)")
for x, q in zip(rows, Qm):
    print(f"{x['u']:.2f} {x['T']:.3f} {x['I']:.2f} {x['W']*60/2/np.pi:6.0f} {x['W']:7.0f} {x['T']/x['W']**2*1e6:8.3f} {q*1e3:8.2f} {q/x['W']**2*1e9:8.2f}")
print(f"k_T = {kT:.3e} N/(rad/s)^2 ; k_Q = {kQ:.3e} N.m/(rad/s)^2, Q0 = {Q0*1e3:.1f} mN.m (K_t = {KT_MOT:.4f}, I_moteur = I_alim/u) ; C_T = {kT*4*np.pi**2/(1.2*0.127**4):.3f}, C_Q = {kQ*4*np.pi**2/(1.2*0.127**5):.4f}")
