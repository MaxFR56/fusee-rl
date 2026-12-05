#!/usr/bin/env python3
"""Poussée en place (essai E) : équilibre du bras sur chaque palier de gaz, tête à ±90° — 14/11/2026.

Équilibre (α = θ − π) :  a·T·sin φ = −G1 sin α − G2 sin(α + φ),  G1 + G2 = mgr, G2 = g·h/a.
On ne mesure que T/mgr. Comparé à la poussée du banc (jauge) F_stat(u, V) = 6,19 uV + 4,31 (uV)² g
(PWM, 21/10 ; DShot +3,5 % ; cage P2d −2 %), il donne mgr, donc J0 = mgr/w0².
Usage : python3 ident_poussee.py essai.log
"""
import sys, json
import numpy as np
import os
PENDULE_RL = os.environ.get("PENDULE_RL", "pendule_RL")   # racine du projet d'origine du banc (journaux bruts, paramètres)

A = 0.5434; G = 9.81; PAS = 2 * np.pi / 2400
f = sys.argv[1]
seq = json.loads(open(f).readline()[len("# sequence "):])
tete = json.load(open(PENDULE_RL + "/sim/params/tete_20261114.json"))
lach = json.load(open(PENDULE_RL + "/sim/params/lachers_20261114.json"))
phi0, eta, J0p = tete["phi0"], tete["eta"], tete["J0"]
C_, S_ = [], []
for l in open(f):
    if " #C," in l:
        tp = float(l.split()[0]); m = l.split()[1].split(","); C_.append([tp, float(m[2]), float(m[3]), float(m[4])])
    elif " #S," in l:
        tp = float(l.split()[0]); m = l.split()[1].split(","); S_.append([tp, float(m[2])])
C_, S_ = np.array(C_), np.array(S_)
t, pas, gs, vbus = C_[:, 0], C_[:, 1], C_[:, 2], C_[:, 3]
alpha = (pas * PAS + np.pi) % (2 * np.pi) - np.pi
res = []
for e in seq["etapes"]:
    if "gaz" not in e:
        continue
    m = (t > e["t1"] - 3.0) & (t < e["t1"] - 0.2)
    ms = (S_[:, 0] > e["t1"] - 3.0) & (S_[:, 0] < e["t1"] - 0.2)
    if not m.any():
        continue
    a = np.mean(alpha[m]); phi = -(np.mean(S_[ms, 1]) - phi0) * 2 * np.pi / 4096
    V = np.mean(vbus[m]); u = e["gaz"] / 1000; uo = np.mean(gs[m]) / 1000
    # T·a·sinφ / mgr = −(1−r2) sin α − r2 sin(α+φ), r2 = G2/mgr = g·h/(a·mgr) = η·J0·g/(a·mgr) = η·g/(a·w0²)
    r2 = eta * G / (A * lach["w02"])
    tsurmgr = (-(1 - r2) * np.sin(a) - r2 * np.sin(a + phi)) / (A * np.sin(phi)) if abs(np.sin(phi)) > 0.3 else np.nan
    Fbanc = (6.19 * u * V + 4.31 * (u * V) ** 2) * 1.035 * 0.98 / 1000 * G     # N
    res.append(dict(t=e["t0"], u=u, u_sortie=uo, V=V, alpha_deg=np.degrees(a), phi_deg=np.degrees(phi),
                    T_sur_mgr=tsurmgr, F_banc_N=Fbanc, mgr_si_banc=Fbanc / tsurmgr if tsurmgr and tsurmgr > 0 else np.nan))
print(" t(s)   gaz   bus    φ(°)    α(°)    T/mgr (1/m)   F banc (N)   mgr si banc (N·m)")
for r in res:
    print(f"{r['t']:5.0f}  {r['u']*100:4.0f}%  {r['V']:5.2f}  {r['phi_deg']:+6.1f}  {r['alpha_deg']:+7.2f}   {r['T_sur_mgr']:9.4f}   {r['F_banc_N']:8.3f}     {r['mgr_si_banc']:7.3f}")
ok = [r for r in res if np.isfinite(r["mgr_si_banc"]) and abs(r["alpha_deg"]) > 4]
if ok:
    w = np.array([abs(np.sin(np.radians(r["alpha_deg"]))) for r in ok])
    mgr = np.sum(w * np.array([r["mgr_si_banc"] for r in ok])) / np.sum(w)
    print(f"\nmgr (pondéré, paliers α > 4°) = {mgr:.3f} N·m  (pesée : 2,752 sans cage ; +cage 30 g à ~0,58 m ≈ 2,92)")
    print(f"→ J0 = mgr / w0² = {mgr / lach['w02']:.4f} kg·m²  (CAD sans cage : 0,1201 ; avec cage ≈ 0,130)")
    json.dump({"paliers": res, "mgr": mgr, "J0": mgr / lach["w02"], "fichier": f}, open("/tmp/ident_poussee.json", "w"), indent=1, default=float)
