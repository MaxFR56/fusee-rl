#!/usr/bin/env python3
"""Identification du couplage tête-bras (essais C + D, moteur coupé) — 14/11/2026.

Équation du bras (T = 0), α = θ − π (depuis le bas), φ mesuré par le servo :
  J(φ) α̈ = −G1 sin α − G2 sin(α + φ) − K(φ) φ̈ + h sin φ (2 α̇ φ̇ + φ̇²) − b α̇ − C tanh(α̇/ε) − c_a α̇|α̇|
  h = m_h a d,  J(φ) = J0 − 2h(1 − cos φ),  K(φ) = κ + h cos φ   (κ = I_h + m_h d²),  G2 = g h / a
Tout divisé par J0 ; w0² = (G1 + G2)/J0 et b/J0, C/J0, c_a/J0 viennent des lâchers (ident_lachers.py).
Inconnues : η = h/J0, κ' = κ/J0, φ0 (position brute du servo où la tête est dans l'axe du bras).
Chaque intervalle entre deux commandes est simulé depuis l'état mesuré (RK4 2 ms, φ, φ̇, φ̈ imposés).
Usage : python3 ident_tete.py essai.log
"""
import sys, json
import numpy as np
from scipy.signal import savgol_filter
from scipy.optimize import least_squares

A = 0.5434; G = 9.81; DT = 0.002; EPS = 0.005
L = json.load(open("/tmp/ident_lachers.json")) if len(sys.argv) < 3 else json.load(open(sys.argv[2]))
W02, BJ, CJ, KAJ = L["w02"], L["b_J"], L["C_J"], L["ca_J"]

f = sys.argv[1]
seq = json.loads(open(f).readline()[len("# sequence "):])
C_, S_ = [], []
for l in open(f):
    if " #C," in l: C_.append([float(x) for x in l.split()[1].split(",")[1:3]])
    elif " #S," in l: S_.append([float(x) for x in l.split()[1].split(",")[1:3]])
C_, S_ = np.array(C_), np.array(S_)
t0 = C_[0, 0]
tc = (C_[:, 0] - t0) / 1e6; alpha = C_[:, 1] * 2 * np.pi / 2400
alpha = (alpha + np.pi) % (2 * np.pi) - np.pi   # bras au bas, à un nombre entier de tours près
ts = (S_[:, 0] - t0) / 1e6; pos = S_[:, 1]
# grille régulière 2 ms
tg = np.arange(max(tc[0], ts[0]), min(tc[-1], ts[-1]), DT)
ag = np.interp(tg, tc, alpha)
pg = np.interp(tg, ts, pos)
vg = savgol_filter(ag, 31, 3, deriv=1, delta=DT)
# temps des commandes (heure Pi) ≈ temps ESP32 : on recale par le premier #A
TA = []
for l in open(f):
    if " #A," in l:
        tp, m = l.split()[0], l.split()[1].split(",")
        TA.append((float(tp), (float(m[1]) - t0) / 1e6))
dec = np.median([b - a for a, b in TA[:50]]) if TA else 0.0
bornes = sorted({e["t"] + dec for e in seq["etapes"] if "cmd" in e} | {e["t0"] + dec for e in seq["etapes"] if "t0" in e}
                | {e["t1"] + dec for e in seq["etapes"] if "t1" in e} | {seq["duree"] + dec})
inter = [(a, b) for a, b in zip(bornes[:-1], bornes[1:]) if b - a > 3 and a > tg[0] + 1 and b < tg[-1]]


def phi_de(p, phi0):
    ph = -(p - phi0) * 2 * np.pi / 4096
    return ph, savgol_filter(ph, 21, 3, deriv=1, delta=DT), savgol_filter(ph, 21, 3, deriv=2, delta=DT)


def simuler(par, i0, i1, ph, dph, ddph):
    eta, kap, _phi0, aeq = par
    g2 = G * eta / A; g1 = W02 - g2
    a, v = ag[i0], vg[i0]
    out = np.empty(i1 - i0)
    def acc(k, a, v):
        p, w, ww = ph[k], dph[k], ddph[k]
        J = 1 - 2 * eta * (1 - np.cos(p)); K = kap + eta * np.cos(p)
        num = (-g1 * np.sin(a - aeq) - g2 * np.sin(a - aeq + p) - K * ww + eta * np.sin(p) * (2 * v * w + w * w)
               - BJ * v - CJ * np.tanh(v / EPS) - KAJ * v * abs(v))
        return num / J
    for k in range(i0, i1):
        out[k - i0] = a
        k2 = min(k + 1, i1 - 1)
        a1, v1 = v, acc(k, a, v)
        a2, v2 = v + DT / 2 * v1, acc(k, a + DT / 2 * a1, v + DT / 2 * v1)     # entrée tenue sur le pas
        a3, v3 = v + DT / 2 * v2, acc(k, a + DT / 2 * a2, v + DT / 2 * v2)
        a4, v4 = v + DT * v3, acc(k2, a + DT * a3, v + DT * v3)
        a += DT / 6 * (a1 + 2 * a2 + 2 * a3 + a4); v += DT / 6 * (v1 + 2 * v2 + 2 * v3 + v4)
    return out


def residus(par):
    ph, dph, ddph = phi_de(pg, par[2])
    r = []
    for a0, b0 in inter:
        i0, i1 = np.searchsorted(tg, [a0 + 0.05, b0])
        s = simuler(par, i0, i1, ph, dph, ddph)
        r.append((s - ag[i0:i1]) / np.sqrt(i1 - i0))
    return np.concatenate(r)


print(f"{len(inter)} intervalles, décalage horloge {dec:+.3f} s")
p0 = [0.016, 0.002, 2088.0, 0.0]
sol = least_squares(residus, p0, bounds=([0, 0, 1900, -0.05], [0.2, 0.05, 2300, 0.05]), x_scale=[0.01, 0.001, 20, 0.01])
eta, kap, phi0, aeq = sol.x
J0 = 2.752 / W02
print(f"η = h/J0 = {eta:.5f}   κ/J0 = {kap:.5f}   φ0 = {phi0:.1f} (brut)   α_eq = {np.degrees(aeq):+.3f}°")
print(f"avec J0 = mgr/w0² = {J0:.4f} kg·m² : h = m_h·a·d = {eta * J0 * 1e3:.3f} g·m → m_h·d = {eta * J0 / A * 1e3:.3f} g·m"
      f" (d = 38 mm → m_h = {eta * J0 / A / 0.038 * 1e3:.0f} g) ; κ = I_h + m_h d² = {kap * J0 * 1e6:.0f} g·cm²·100 = {kap * J0:.2e} kg·m²")
ph, dph, ddph = phi_de(pg, phi0)
errs = []
for a0, b0 in inter:
    i0, i1 = np.searchsorted(tg, [a0 + 0.05, b0])
    e = simuler(sol.x, i0, i1, ph, dph, ddph) - ag[i0:i1]
    errs.append((a0, np.degrees(np.sqrt(np.mean(e**2))), np.degrees(np.ptp(ag[i0:i1]))))
for a0, er, pp in errs:
    print(f"  t={a0:6.1f} s  rms {er:.3f}°  (bras crête-à-crête {pp:.2f}°)")
json.dump({"eta": eta, "kappa": kap, "phi0": phi0, "alpha_eq": aeq, "J0": J0, "fichier": f}, open("/tmp/ident_tete.json", "w"), indent=1)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(2, 1, figsize=(16, 7), sharex=True)
ax[0].plot(tg, np.degrees(ph), lw=.8); ax[0].set_ylabel("φ (°)"); ax[0].grid()
ax[1].plot(tg, np.degrees(ag), lw=.8, label="mesure")
for a0, b0 in inter:
    i0, i1 = np.searchsorted(tg, [a0 + 0.05, b0])
    ax[1].plot(tg[i0:i1], np.degrees(simuler(sol.x, i0, i1, ph, dph, ddph)), "--", lw=.9, color="C1")
ax[1].set_ylabel("α bras (°)"); ax[1].grid(); ax[1].set_xlabel("t (s)")
plt.tight_layout(); plt.savefig("/tmp/ident_tete.png", dpi=65)
