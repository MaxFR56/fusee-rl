"""Erreur de suivi d'une consigne (#K = δ_ref) dans un journal du banc : rms global, par palier, puissance — 15/11/2026.
Usage : suivi_consigne.py journal.log [...]"""
import sys, math, numpy as np
R_EFF, KT_M, KQ, Q0, KTH, MGR = 0.11, 5.0e-3, 1.62e-8, 0.010, 1.57e-6, 2.81
for f in sys.argv[1:]:
    K = {}; L = []
    for l in open(f):
        t, _, r = l.partition(" ")
        if r.startswith("#K,"): K[round(float(t), 2)] = float(r.split(",")[1])
        elif r.startswith("#L,"):
            c = r.split(","); L.append((float(t), c[1], float(c[2]), float(c[8]) / 1000))
    e, g, ref = [], [], []
    for t, m, a, gz in L:
        k = round(t, 2)
        if m == "lqr" and k in K:
            d = (a - math.pi + math.pi) % (2 * math.pi) - math.pi
            e.append(math.degrees(d - K[k])); g.append(gz); ref.append(math.degrees(K[k]))
    if not e: print(f, ": pas de suivi"); continue
    e, g = np.array(e), np.array(g)
    x = np.maximum(g * 11.0 - 0.845, 0); T = 1.0 * (0.01516 * x * x + 0.05746 * x) * MGR
    om = np.sqrt(T / KTH); I = np.where(g > 1e-3, (Q0 + KQ * om ** 2) / KT_M, 0); P = R_EFF * I ** 2 + KT_M * om * I
    print(f"{f.split('/')[-1]} : suivi {np.sqrt(np.mean(e**2)):.2f}° rms (médiane |e| {np.median(np.abs(e)):.2f}°, max {np.abs(e).max():.1f}°), consigne ±{np.abs(ref).max():.0f}°, gaz moyen {g.mean()*100:.0f} %, moteur ~{P.mean():.1f} W, {len(e)/100:.0f} s suivies")
