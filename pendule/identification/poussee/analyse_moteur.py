#!/usr/bin/env python3
"""Analyse de la campagne moteur du 21/10/2026 (banc de poussée, hélice Gemfan 51466 en poussée).
Statique : paliers (2e moitié) -> poussée, courant, tension ; ajustements T(u).
Dynamique : échelons à 320 SPS (horodatage ESP32) -> premier ordre avec retard par échelon.
Sorties : figures dans sorties/, résumé JSON et CSV de paliers."""
import csv
import glob
import json
import os

import numpy as np
from scipy.optimize import least_squares
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resultats")
SORTIES = "sorties"
FIG = f"{SORTIES}/figures"
G = 9.81e-3  # N par gramme-force


def lire(f):
    return list(csv.DictReader(open(f)))


def paliers(nom):
    """Paliers d'un essai : (u, T moy g, sd, I moy A, V moy V, montee?)."""
    d = lire(nom + ".csv")
    rd = lire(nom + "_rd.csv")
    t = np.array([float(x["t_s"]) for x in d])
    pm = np.array([int(x["gaz_pm"]) for x in d])
    g = np.array([float(x["g"]) for x in d])
    trd = np.array([float(x["t_s"]) for x in rd])
    vrd = np.array([float(x["V"]) for x in rd])
    ird = np.array([float(x["A"]) for x in rd])
    out = []
    i = 0
    prev = 0
    while i < len(pm):
        j = i
        while j < len(pm) and pm[j] == pm[i]:
            j += 1
        if pm[i] > 0 and j - i > 20:
            a, b = t[i], t[j - 1]
            m = (t >= (a + b) / 2) & (t <= b) & (pm == pm[i])
            k = (trd >= (a + b) / 2) & (trd <= b)
            out.append(dict(u=pm[i] / 1000, T=g[m].mean(), sd=g[m].std(),
                            I=ird[k].mean() if k.any() else np.nan,
                            V=vrd[k].mean() if k.any() else np.nan,
                            montee=bool(pm[i] > prev)))
        prev = pm[i]
        i = j
    return out


ESS = {"12 V (0-100 %)": "20261021_161316_escalier_5-100pc", "12 V fin, série 1": "20261021_161647_fin_0-80pc_rep1",
       "12 V fin, série 2": "20261021_162024_fin_0-80pc_rep2", "12 V (0-50 %)": "20261021_161124_escalier_0-50pc",
       "11,1 V": "20261021_162811_escalier_11.1V", "12,6 V": "20261021_162610_escalier_12.6V"}
P = {k: paliers(os.path.join(RES, v)) for k, v in ESS.items()}

# tableau des paliers
with open(os.path.join(RES, "paliers_21-10.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["essai", "gaz", "sens", "poussee_g", "sd_g", "courant_A", "tension_V"])
    for k, L in P.items():
        for p in L:
            w.writerow([k, p["u"], "montee" if p["montee"] else "descente", round(p["T"], 2), round(p["sd"], 2),
                        round(p["I"], 3) if p["I"] == p["I"] else "", round(p["V"], 2) if p["V"] == p["V"] else ""])

# ---- ajustement statique 12 V, zone non limitée en courant
pts12 = [p for k, L in P.items() if k.startswith("12 V") for p in L]
lib = [p for p in pts12 if p["u"] <= 0.75 and not (p["I"] == p["I"] and p["I"] > 8.2)]
u = np.array([p["u"] for p in lib]); T = np.array([p["T"] for p in lib])
A = np.c_[u, u ** 2]
k1, k2 = np.linalg.lstsq(A, T, rcond=None)[0]
rA = T - A @ [k1, k2]
# modèle avec seuil : T = c (u - u0)^2 pour u > u0
f2 = least_squares(lambda q: np.where(u > q[1], q[0] * (u - q[1]) ** 2, 0) - T, [800, 0.03])
c, u0 = f2.x
rB = T - np.where(u > u0, c * (u - u0) ** 2, 0)
# courant : I = a u^n
li = [p for p in lib if p["I"] == p["I"]]
ui = np.array([p["u"] for p in li]); Ii = np.array([p["I"] for p in li])
fi = least_squares(lambda q: q[0] * ui ** q[1] - Ii, [10, 2.5])
ia, iN = fi.x
# saturation
sat = [p for p in pts12 if p["I"] == p["I"] and p["I"] > 8.2]
Tmax = max(p["T"] for p in pts12)
u_tmax = max(pts12, key=lambda p: p["T"])["u"]
print(f"T = {k1:.1f} u + {k2:.1f} u^2  (g) ; résidus rms {np.sqrt((rA**2).mean()):.2f} g, max {abs(rA).max():.2f}")
print(f"T = {c:.1f} (u - {u0:.3f})^2 ; résidus rms {np.sqrt((rB**2).mean()):.2f} g, max {abs(rB).max():.2f}")
print(f"I = {ia:.2f} u^{iN:.2f} A ; Tmax {Tmax:.0f} g à u = {u_tmax}")

# ---- figure statique
fig, ax = plt.subplots(2, 2, figsize=(12, 9))
st = {"12 V (0-100 %)": ("k", "o"), "12 V fin, série 1": ("tab:blue", "."), "12 V fin, série 2": ("tab:cyan", "."),
      "12 V (0-50 %)": ("tab:gray", "x"), "11,1 V": ("tab:red", "v"), "12,6 V": ("tab:green", "^")}
uu = np.linspace(0, 1, 200)
a0 = ax[0, 0]
for k, L in P.items():
    col, mk = st[k]
    a0.plot([p["u"] * 100 for p in L], [p["T"] for p in L], mk, color=col, ms=5 if mk != "." else 7, label=k, alpha=0.85)
a0.plot(uu[uu <= 0.78] * 100, (k1 * uu + k2 * uu ** 2)[uu <= 0.78], "-", color="tab:orange", lw=2,
        label=f"ajustement 12 V : T = {k1:.0f}·u + {k2:.0f}·u² (g)")
a0.axvspan(78, 100, color="tab:red", alpha=0.08, label="limite 8,5 A de l'alim (CC)")
a0.set_xlabel("commande de gaz (%)"); a0.set_ylabel("poussée (g)"); a0.grid(alpha=.3); a0.legend(fontsize=8)
a0.set_title("Poussée statique contre la commande")
a1 = ax[0, 1]
for k, L in P.items():
    col, mk = st[k]
    a1.plot([p["u"] * 100 for p in L], [p["I"] for p in L], mk, color=col, ms=5 if mk != "." else 7, label=k, alpha=0.85)
a1.plot(uu * 100, np.minimum(ia * uu ** iN, 8.5), "-", color="tab:orange", lw=2, label=f"I ≈ {ia:.1f}·u^{iN:.2f} (A)")
a1.set_xlabel("commande de gaz (%)"); a1.set_ylabel("courant d'alimentation (A)"); a1.grid(alpha=.3); a1.legend(fontsize=8)
a1.set_title("Courant contre la commande")
a2 = ax[1, 0]
for k, L in P.items():
    col, mk = st[k]
    q = [p for p in L if p["V"] == p["V"]]
    a2.plot([p["u"] * p["V"] for p in q], [p["T"] for p in q], mk, color=col, ms=5 if mk != "." else 7, label=k, alpha=0.85)
a2.set_xlabel("tension effective u·V (V)"); a2.set_ylabel("poussée (g)"); a2.grid(alpha=.3); a2.legend(fontsize=8)
a2.set_title("La commande règle une tension : courbes ramenées à u·V")
a3 = ax[1, 1]
for k, L in P.items():
    col, mk = st[k]
    q = [p for p in L if p["V"] == p["V"] and p["I"] > 0.05]
    a3.plot([p["I"] * p["V"] for p in q], [p["T"] / (p["I"] * p["V"]) for p in q], mk, color=col, ms=5 if mk != "." else 7, label=k, alpha=0.85)
a3.set_xlabel("puissance électrique (W)"); a3.set_ylabel("rendement (g/W)"); a3.grid(alpha=.3); a3.legend(fontsize=8)
a3.set_title("Rendement")
fig.tight_layout(); fig.savefig(f"{FIG}/moteur-exp-statique-v1.png", dpi=120)

# ---- dynamique
f = sorted(glob.glob(os.path.join(RES, "*echelons_320sps.csv")))[-1]
d = lire(f)
te = np.array([float(x["t_esp_s"]) for x in d]); pm = np.array([int(x["gaz_pm"]) for x in d]); g = np.array([float(x["g"]) for x in d])
idx = np.where(np.diff(pm) != 0)[0] + 1
ech = []
for n, i in enumerate(idx):
    j = idx[n + 1] if n + 1 < len(idx) else len(pm)
    if pm[i] == 0 and pm[i - 1] == 0:
        continue
    t0 = te[i] - 0.5 / 320  # changement de commande entre les deux échantillons
    tt = te[i - 30:j] - t0; yy = g[i - 30:j]
    y0 = g[i - 30:i].mean(); y1 = g[j - 100:j].mean() if j - i > 150 else g[j - 20:j].mean()
    m = tt >= 0
    def r(q):
        dl, tau = q
        mod = np.where(tt < dl, y0, y1 + (y0 - y1) * np.exp(-(tt - dl) / tau))
        return (mod - yy)[tt < 0.8]
    s = least_squares(r, [0.01, 0.05], bounds=([0, 0.003], [0.1, 1.0]))
    rms = np.sqrt((s.fun ** 2).mean())
    ech.append(dict(de=int(pm[i - 1]), a=int(pm[i]), y0=y0, y1=y1, retard=s.x[0], tau=s.x[1], rms=rms, tt=tt, yy=yy))
print("échelons :")
for e in ech:
    print(f"  {e['de']/10:4.0f} -> {e['a']/10:4.0f} % : {e['y0']:6.1f} -> {e['y1']:6.1f} g  retard {e['retard']*1000:5.1f} ms  tau {e['tau']*1000:6.1f} ms  rms {e['rms']:.1f}")

fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
groupes = [("petits échelons ±10 %", lambda e: abs(e["a"] - e["de"]) == 100),
           ("grands échelons 0 ↔ 75 %", lambda e: {e["a"], e["de"]} == {0, 750}),
           ("10 ↔ 60 %", lambda e: {e["a"], e["de"]} == {100, 600})]
for a, (titre, cond) in zip(ax, groupes):
    for e in ech:
        if cond(e):
            col = "tab:blue" if e["a"] > e["de"] else "tab:orange"
            y = (e["yy"] - e["y0"]) / (e["y1"] - e["y0"])
            a.plot(e["tt"] * 1000, y, "-", color=col, alpha=0.35, lw=0.8)
            tt = np.linspace(0, 0.8, 400)
            a.plot(tt * 1000, np.where(tt < e["retard"], 0, 1 - np.exp(-(tt - e["retard"]) / e["tau"])), "--", color=col, lw=0.8, alpha=0.7)
    a.set_xlim(-60, 600); a.set_ylim(-0.4, 1.5); a.grid(alpha=.3)
    a.set_title(titre); a.set_xlabel("temps après le changement de commande (ms)")
ax[0].set_ylabel("poussée normalisée (0 = avant, 1 = après)")
ax[0].plot([], [], color="tab:blue", label="montée (mesure)"); ax[0].plot([], [], color="tab:orange", label="descente (mesure)")
ax[0].plot([], [], "--", color="k", label="1er ordre + retard ajusté"); ax[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(f"{FIG}/moteur-exp-echelons-v1.png", dpi=120)

# τ contre le niveau
fig, a = plt.subplots(figsize=(7, 4.4))
for e in ech:
    col = "tab:blue" if e["a"] > e["de"] else "tab:orange"
    a.plot((e["y0"] + e["y1"]) / 2, e["tau"] * 1000, "o" if e["a"] > e["de"] else "s", color=col)
a.plot([], [], "o", color="tab:blue", label="montée"); a.plot([], [], "s", color="tab:orange", label="descente")
a.set_xlabel("poussée moyenne de l'échelon (g)"); a.set_ylabel("τ ajusté (ms)"); a.grid(alpha=.3); a.legend()
a.set_title("Constante de temps apparente (jauge 320 SPS)")
fig.tight_layout(); fig.savefig(f"{FIG}/moteur-exp-tau-v1.png", dpi=120)

# tensions extrêmes pendant les échelons
rd = lire(f.replace(".csv", "_rd.csv"))
vmax = max(float(x["V"]) for x in rd)
json.dump(dict(k1=k1, k2=k2, c=c, u0=u0, rmsA=float(np.sqrt((rA ** 2).mean())), rmsB=float(np.sqrt((rB ** 2).mean())),
               I_a=ia, I_n=iN, Tmax_g=Tmax, u_Tmax=u_tmax, vmax_echelons=vmax,
               echelons=[{k: v for k, v in e.items() if k not in ("tt", "yy")} for e in ech]),
          open(os.path.join(RES, "analyse_21-10.json"), "w"), indent=1, default=float)
print("Vmax pendant les échelons (RD, 2 Hz) :", vmax)
