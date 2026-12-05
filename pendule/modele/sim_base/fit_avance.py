#!/usr/bin/env python3
"""Ajustement commun de l'avance de l'hélice (k_p) et du facteur de poussée (s_T) — 14/11/2026.

Données : essai aléatoire G (fenêtres de 4 s, φ mesuré imposé) + pompages en boucle fermée (pics successifs).
Usage : python3 fit_avance.py G.log pompage1.log [pompage2.log …]
"""
import sys, json, os
import numpy as np
from scipy.signal import savgol_filter
from scipy.optimize import least_squares
import pendule as P
PENDULE_RL = os.environ.get("PENDULE_RL", "pendule_RL")   # racine du projet d'origine du banc (journaux bruts, paramètres)

fG, fP = sys.argv[1], sys.argv[2:]
p = P.Params()
DT = 0.002

# --- essai G
C_ = np.array([[float(x) for x in l.split()[1].split(",")[1:5]] for l in open(fG) if " #C," in l])
S_ = np.array([[float(x) for x in l.split()[1].split(",")[1:3]] for l in open(fG) if " #S," in l])
t0 = C_[0, 0]; tc = (C_[:, 0] - t0) / 1e6; tsv = (S_[:, 0] - t0) / 1e6
tg = np.arange(max(tc[0], tsv[0]) + 0.1, min(tc[-1], tsv[-1]) - 0.1, DT)
al = np.unwrap(np.interp(tg, tc, (C_[:, 1] * 2 * np.pi / 2400 + np.pi) % (2 * np.pi) - np.pi))
gz = np.interp(tg, tc, C_[:, 2] / 1000); Vb = savgol_filter(np.interp(tg, tc, C_[:, 3]), 101, 1)
ph = -(np.interp(tg, tsv, S_[:, 1]) - p.phi0) * 2 * np.pi / 4096
dph = savgol_filter(ph, 21, 3, deriv=1, delta=DT); ddph = savgol_filter(ph, 21, 3, deriv=2, delta=DT)
va = savgol_filter(al, 31, 3, deriv=1, delta=DT)
act = savgol_filter((gz > 0).astype(float), 501, 1) > 0.05
NF = int(4 / DT)
fen = [(i, i + NF) for i in range(0, len(tg) - NF, NF) if act[i:i + NF].any()]

# --- pompages
pomp = []
for f in fP:
    ent = open(f).readline().split()
    G, PHM, FRAC = int(ent[3]) / 1000, float(ent[5]), float(ent[7])
    C = np.array([[float(x) for x in l.split()[1].split(",")[1:5]] for l in open(f) if " #C," in l])
    t = (C[:, 0] - C[0, 0]) / 1e6
    a = np.unwrap((C[:, 1] * 2 * np.pi / 2400 + np.pi) % (2 * np.pi) - np.pi)
    i0 = np.argmax(C[:, 2] > 0); i_off = i0 + np.argmax(C[i0:, 2] == 0)
    v = savgol_filter(a, 51, 3, deriv=1)
    idx = np.where(np.diff(np.sign(v)) != 0)[0] + 1
    pk = np.array([[t[i] - t[i0], a[i]] for i in idx if abs(a[i]) > np.radians(8) and t[i] - t[i0] < 14])
    pomp.append((G, PHM, FRAC, float(np.mean(C[i0:i_off, 3])), pk, f))


def sim_pompage(G, PHM, FRAC, V, T=14.0):
    h = 0.0005; n = int(T / h); PH = np.radians(PHM)
    al_ = v_ = phi = w = tt = 0.0; phic = 0.0; pompe = True; hist = []; west = 0.0; out = np.empty(n)
    cmdb = [0.0] * (int(round(p.s_td / h)) + 1); gb = [0.0] * (int(round(p.t_d / h)) + 1)
    for k in range(n):
        if k % 20 == 0:
            hist = (hist + [al_])[-2:]
            if len(hist) == 2: west = (hist[1] - hist[0]) / 0.01
            E = (0.5 * west**2 + p.w02 * (1 - np.cos(al_))) / (2 * p.w02)
            if pompe and E >= FRAC: pompe = False
            phic = (-PH * np.sign(west) if abs(west) > 0.05 else (phic if phic else PH)) if pompe else 0.0
        cmdb.append(phic); c = cmdb.pop(0); gb.append(G if pompe else 0.0); gv = gb.pop(0)
        ww = P.acc_servo(p, phi, w, c); w += h * ww; phi += h * w
        tt += (p.t_ss(gv, V) - tt) * (1 - np.exp(-h / p.tau_m))
        v_ += h * P.acc_bras(p, al_, v_, phi, w, ww, tt); al_ += h * v_
        out[k] = al_
    ts = np.arange(n) * h; vs = np.gradient(out)
    ids = np.where(np.diff(np.sign(vs)) != 0)[0] + 1
    return np.array([[ts[i], out[i]] for i in ids if abs(out[i]) > np.radians(8)])


def res_pompage(pk_m, pk_s):
    """Pics appariés par signe et par ordre ; pénalité si le nombre diffère."""
    r = []
    sm = np.sign(pk_m[:, 1]); ss = np.sign(pk_s[:, 1]) if len(pk_s) else []
    j = 0
    for k in range(len(pk_m)):
        while j < len(pk_s) and ss[j] != sm[k]: j += 1
        if j < len(pk_s):
            r.append(np.degrees(pk_s[j, 1] - pk_m[k, 1]) / 5.0); j += 1
        else:
            r.append(10.0)
    return r


def residus(x, detail=False):
    p.kp, p.s_T = x[0] if x[0] > 1e-4 else None, x[1]
    rG = []
    for i0, i1 in fen:
        x0 = (al[i0], va[i0], ph[i0], dph[i0], p.t_ss(gz[i0], Vb[i0]))
        o = P.simuler(p, x0, tg[i0:i1], gz[i0:i1], Vb[i0:i1], phi_imp=(ph[i0:i1], dph[i0:i1], ddph[i0:i1]), h=DT)
        rG.append(np.degrees(o[:, 0] - al[i0:i1]) / np.sqrt(i1 - i0))
    rG = np.concatenate(rG)
    rP = []
    for G, PHM, FRAC, V, pk, f in pomp:
        rP += res_pompage(pk, sim_pompage(G, PHM, FRAC, V))
    if detail:
        eG = [np.degrees(np.sqrt(np.mean((P.simuler(p, (al[i0], va[i0], ph[i0], dph[i0], p.t_ss(gz[i0], Vb[i0])), tg[i0:i1], gz[i0:i1],
              Vb[i0:i1], phi_imp=(ph[i0:i1], dph[i0:i1], ddph[i0:i1]), h=DT)[:, 0] - al[i0:i1]) ** 2))) for i0, i1 in fen]
        print(f"  G : rms médiane {np.median(eG):.2f}°, 90 % {np.percentile(eG, 90):.2f}° | pompages : écart rms des pics {5 * np.sqrt(np.mean(np.square(rP))):.2f}°")
    return np.concatenate([rG, np.array(rP) / np.sqrt(len(rP)) * 2])


print("sans avance (k_p = 0, s_T = 0,925) :"); residus([0.0, 0.925], True)
sol = least_squares(residus, [0.02, 1.0], bounds=([0.003, 0.7], [0.2, 1.3]), x_scale=[0.01, 0.05], diff_step=2e-2)
print(f"\najusté : k_p = {sol.x[0]:.4f} m/rad (pas effectif {sol.x[0] * 2 * np.pi * 1000:.0f} mm/tour ; Gemfan 51466 : 118 mm nominal)   s_T = {sol.x[1]:.3f}")
residus(sol.x, True)
d = PENDULE_RL + "/sim/params/poussee_20261114.json"
J = json.load(open(d)); J.update({"k_p": float(sol.x[0]), "s_T_dynamique": float(sol.x[1]),
                                  "note_avance": "k_p, s_T ajustés le 14/11 sur G + pompages 25/35/45 % (fit_avance.py)"})
json.dump(J, open(d, "w"), indent=1, default=float)
