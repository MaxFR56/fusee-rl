#!/usr/bin/env python3
"""Modèle du servo (banc du 17/10) confronté au servo monté sur le pendule — 14/11/2026.

Consigne φ_cmd(t) : commandes « v<pos> » horodatées par l'ESP32 (#A), limitées à 925-3180 comme dans le firmware.
Mesure : #S (100 Hz). Simulation sur tout l'essai à pas de 0,1 ms (Euler semi-implicite, comme l'identification du banc),
sans recalage. Option --fit : réajuste (τ_d, ω_s, γ, β, A, A_i, F) sur le pendule.
Usage : python3 servo_pendule.py essai.log [--fit]
"""
import sys, json
import numpy as np
from scipy.optimize import least_squares
import os
PENDULE_RL = os.environ.get("PENDULE_RL", "pendule_RL")   # racine du projet d'origine du banc (journaux bruts, paramètres)

f = sys.argv[1]
PHI0 = json.load(open(PENDULE_RL + "/sim/params/tete_20261114.json"))["phi0"]
cmd, S_ = [], []
for l in open(f):
    if " #A," in l:
        m = l.split()[1].split(",", 2)
        if m[2].startswith("v") and m[2][1:].lstrip("-").isdigit():
            cmd.append((float(m[1]), min(3180, max(925, int(m[2][1:])))))
    elif " #S," in l:
        m = l.split()[1].split(","); S_.append([float(m[1]), float(m[2])])
S_ = np.array(S_); t0 = S_[0, 0]
ts = (S_[:, 0] - t0) / 1e6; phm = -(S_[:, 1] - PHI0) * 2 * np.pi / 4096
tcmd = np.array([(a - t0) / 1e6 for a, _ in cmd]); pcmd = np.array([-(b - PHI0) * 2 * np.pi / 4096 for _, b in cmd])
print(f"{len(cmd)} consignes, {len(ts)} mesures, {ts[-1]:.0f} s")
H = 1e-4


def simuler(par, t_fin):
    td, ws, g, b, A, Ai, F = par
    eps = 0.0053
    n = int(t_fin / H); out_t = ts[ts < t_fin]; out = np.empty(len(out_t)); j = 0
    phi, w = phm[0], 0.0; k = 0; c = pcmd[0] if len(pcmd) else phi
    for i in range(n):
        t = i * H
        while k < len(tcmd) and tcmd[k] + td <= t:
            c = pcmd[k]; k += 1
        u = min(A, max(-A, ws * ws * (c - phi) - g * w))
        a = min(Ai, max(-Ai, u - b * w)) - F * np.tanh(w / eps)
        w += H * a; phi += H * w
        while j < len(out_t) and out_t[j] <= t:
            out[j] = phi; j += 1
    return out_t[:j], out[:j]


banc = [0.0089, 157.0, 328.0, 94.7, 988.0, 328.0, 65.0]
T_FIN = min(ts[-1], 120.0)
tt, sim = simuler(banc, T_FIN)
e = np.degrees(sim - phm[:len(sim)])
print(f"modèle du banc : erreur rms {np.sqrt(np.mean(e**2)):.2f}°, médiane |e| {np.median(abs(e)):.2f}°, 95 % {np.percentile(abs(e), 95):.2f}°")
par = banc
if "--fit" in sys.argv:
    def res(p):
        _, s = simuler(p, 60.0); return np.degrees(s - phm[:len(s)])
    sol = least_squares(res, banc, x_scale=[0.003, 20, 50, 20, 200, 50, 20], diff_step=1e-3,
                        bounds=([0, 50, 10, 10, 100, 50, 0], [0.04, 400, 1000, 300, 3000, 2000, 300]))
    par = list(sol.x)
    print("pendule : τ_d %.1f ms, ω_s %.0f, γ %.0f, β %.1f, A %.0f, A_i %.0f, F %.0f" % (par[0] * 1e3, *par[1:]))
    tt, sim = simuler(par, T_FIN); e = np.degrees(sim - phm[:len(sim)])
    print(f"réajusté (60 s d'ajustement, validé sur {T_FIN:.0f} s) : rms {np.sqrt(np.mean(e**2)):.2f}°, médiane {np.median(abs(e)):.2f}°, 95 % {np.percentile(abs(e), 95):.2f}°")
    ev = e[tt > 60]; print(f"  sur 60-{T_FIN:.0f} s seulement (non ajusté) : rms {np.sqrt(np.mean(ev**2)):.2f}°")
    json.dump({"tau_d": par[0], "ws": par[1], "g": par[2], "b": par[3], "A": par[4], "Ai": par[5], "F": par[6], "fichier": f},
              open(PENDULE_RL + "/sim/params/servo_pendule_20261114.json", "w"), indent=1)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(2, 1, figsize=(16, 7))
for k, (a, b) in enumerate([(20, 30), (60, 64)]):
    m = (tt > a) & (tt < b); mc = (tcmd > a) & (tcmd < b)
    ax[k].step(tcmd[mc], np.degrees(pcmd[mc]), where="post", lw=.8, color="gray", label="consigne")
    ax[k].plot(tt[m], np.degrees(phm[:len(sim)][m]), lw=1.2, label="mesure")
    ax[k].plot(tt[m], np.degrees(sim[m]), "--", lw=1, label="modèle")
    ax[k].grid(); ax[k].set_ylabel("φ (°)")
ax[0].legend(); plt.tight_layout(); plt.savefig("/tmp/servo_pendule.png", dpi=65)
