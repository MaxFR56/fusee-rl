#!/usr/bin/env python3
"""Rejoue un essai enregistré dans le modèle et identifie la dynamique de poussée en place — 14/11/2026.

Entrées mesurées : gaz envoyé à l'ESC et V_bus (#C, 500 Hz), φ du servo (#S, 100 Hz) imposé.
Le bras est simulé par fenêtres de FEN s depuis l'état mesuré ; moindres carrés sur τ_m, t_d et un facteur de
poussée s_T (≈ 1 si la courbe des paliers vaut aussi en dynamique).
Usage : python3 rejeu.py essai.log [--fit]
"""
import sys, json
import numpy as np
from scipy.signal import savgol_filter
from scipy.optimize import least_squares
from pendule import Params, simuler

DT = 0.002; FEN = 4.0
f = sys.argv[1]
p = Params(); p.s_T = 1.0   # le facteur s_T est ajusté ici (3e paramètre)
C_, S_ = [], []
for l in open(f):
    if " #C," in l:
        m = l.split()[1].split(","); C_.append([float(m[1]), float(m[2]), float(m[3]), float(m[4])])
    elif " #S," in l:
        m = l.split()[1].split(","); S_.append([float(m[1]), float(m[2])])
C_, S_ = np.array(C_), np.array(S_)
t0 = C_[0, 0]
tc = (C_[:, 0] - t0) / 1e6; ts = (S_[:, 0] - t0) / 1e6
tg = np.arange(max(tc[0], ts[0]) + 0.1, min(tc[-1], ts[-1]) - 0.1, DT)
al = np.interp(tg, tc, (C_[:, 1] * 2 * np.pi / 2400 + np.pi) % (2 * np.pi) - np.pi)
# déroulage pour éviter les sauts ±π pendant les grands mouvements
al = np.unwrap(al)
gz = np.interp(tg, tc, C_[:, 2] / 1000); Vb = savgol_filter(np.interp(tg, tc, C_[:, 3]), 101, 1)
ph = -(np.interp(tg, ts, S_[:, 1]) - p.phi0) * 2 * np.pi / 4096
dph = savgol_filter(ph, 21, 3, deriv=1, delta=DT); ddph = savgol_filter(ph, 21, 3, deriv=2, delta=DT)
va = savgol_filter(al, 31, 3, deriv=1, delta=DT)
# consigne de la tête (commandes « v<pos> » horodatées par l'ESP32), pour le rejeu avec le modèle du servo
cmdA = [(float(l.split()[1].split(",", 2)[1]), min(3180, max(925, int(l.split()[1].split(",", 2)[2][1:]))))
        for l in open(f) if " #A," in l and l.split()[1].split(",", 2)[2][:1] == "v" and l.split()[1].split(",", 2)[2][1:].isdigit()]
pc = np.full(len(tg), ph[0])
for ta, pa in cmdA:
    pc[tg >= (ta - t0) / 1e6] = -(pa - p.phi0) * 2 * np.pi / 4096
SERVO = "--servo" in sys.argv
actif = savgol_filter((gz > 0).astype(float), 501, 1) > 0.05
fen = [(i, i + int(FEN / DT)) for i in range(0, len(tg) - int(FEN / DT), int(FEN / DT)) if actif[i:i + int(FEN / DT)].any()]
print(f"{len(fen)} fenêtres de {FEN} s avec du gaz, sur {tg[-1]:.0f} s")


def rejouer(par, i0, i1):
    p.tau_m, p.t_d, sT = par
    x0 = (al[i0], va[i0], ph[i0], dph[i0], sT * p.t_ss(gz[i0], Vb[i0]))
    sl = slice(i0, i1)
    tk_k, tc_k = p.tk, p.tc
    p.tk, p.tc = tk_k * sT, tc_k * sT
    if SERVO:
        out = simuler(p, x0, tg[sl], gz[sl], Vb[sl], phi_cmd=pc[sl], h=0.0005)
    else:
        out = simuler(p, x0, tg[sl], gz[sl], Vb[sl], phi_imp=(ph[sl], dph[sl], ddph[sl]), h=DT)
    p.tk, p.tc = tk_k, tc_k
    return out[:, 0]


def residus(par):
    return np.concatenate([(rejouer(par, i0, i1) - al[i0:i1]) / np.sqrt(i1 - i0) for i0, i1 in fen])


par = [0.0388, 0.010, 0.925]
if "--fit" in sys.argv:
    sol = least_squares(residus, par, bounds=([0.005, 0.0, 0.7], [0.2, 0.1, 1.3]), x_scale=[0.01, 0.01, 0.05], diff_step=1e-2)
    par = list(sol.x)
    print(f"τ_m = {par[0] * 1000:.1f} ms   t_d = {par[1] * 1000:.1f} ms   s_T = {par[2]:.3f}")
err = []
for i0, i1 in fen:
    e = rejouer(par, i0, i1) - al[i0:i1]; err.append(np.degrees(np.sqrt(np.mean(e**2))))
print(f"erreur rms par fenêtre de {FEN} s : médiane {np.median(err):.2f}°, 90 % {np.percentile(err, 90):.2f}°, max {max(err):.2f}°"
      f" (bras : {np.degrees(np.ptp(al)):.0f}° de débattement)")
json.dump({"tau_m": par[0], "t_d": par[1], "s_T": par[2], "rms_med_deg": float(np.median(err)), "fichier": f},
          open("/tmp/rejeu.json", "w"), indent=1)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(3, 1, figsize=(16, 9), sharex=True)
ax[0].plot(tg, gz * 100, lw=.6); ax[0].set_ylabel("gaz (%)"); ax[0].grid()
ax[1].plot(tg, np.degrees(ph), lw=.6); ax[1].set_ylabel("φ (°)"); ax[1].grid()
ax[2].plot(tg, np.degrees(al), lw=.8, label="mesure")
for i0, i1 in fen:
    ax[2].plot(tg[i0:i1], np.degrees(rejouer(par, i0, i1)), "--", lw=.8, color="C1")
ax[2].set_ylabel("α (°)"); ax[2].grid(); ax[2].set_xlabel("t (s)")
plt.tight_layout(); plt.savefig("/tmp/rejeu.png", dpi=65)
