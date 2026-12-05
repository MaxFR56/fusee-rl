#!/usr/bin/env python3
"""Effet de la cage d'hélice P2d sur la poussée (24/10) : escaliers 0-75 % avec cage, contre les escaliers
à 12 V sans cage du 21/10 (paliers_21-10.csv). Figure moteur-exp-cage-v1.png."""
import csv, glob, os, statistics as st
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import analyse_moteur as AM
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resultats")
FIG = "sorties/figures/moteur-exp-cage-v1.png"
ref = {}
for p in csv.DictReader(open(os.path.join(RES, "paliers_21-10.csv"))):
    if p['essai'].startswith('12 V') and p['courant_A'] and p['tension_V']:
        u = round(float(p['gaz']), 3)
        ref.setdefault(u, []).append((float(p['poussee_g']), float(p['courant_A']), float(p['tension_V'])))
cag = {}
for f in sorted([f for f in glob.glob(os.path.join(RES, "*cage_P2d_escalier_*.csv")) if not f.endswith("_rd.csv")]):
    for p in AM.paliers(f[:-4]):
        if p['I'] == p['I']:
            cag.setdefault(round(p['u'], 3), []).append((p['T'], p['I'], p['V']))
rows = []
for u in sorted(set(ref) & set(cag)):
    if u < 0.10: continue
    tr = [x[0] for x in ref[u]]; tc = [x[0] for x in cag[u]]
    er = [x[0] / (x[1] * x[2]) for x in ref[u]]; ec = [x[0] / (x[1] * x[2]) for x in cag[u]]
    Tr, Tc = st.mean(tr), st.mean(tc)
    sr = st.pstdev(tr) if len(tr) > 1 else 0; sc = st.pstdev(tc) if len(tc) > 1 else 0
    rows.append((u, Tr, Tc, 100 * (Tc / Tr - 1), 100 * np.hypot(sr / Tr, sc / Tc), st.mean(er), st.mean(ec),
                 st.mean(x[1] for x in ref[u]), st.mean(x[1] for x in cag[u]), len(tr), len(tc)))
print(" gaz  T_sans  T_avec   écart%  ±%   g/W_sans g/W_avec  I_sans I_avec  n")
for r in rows:
    print(f"{r[0]*100:4.0f} {r[1]:7.1f} {r[2]:7.1f} {r[3]:+6.1f} {r[4]:4.1f} {r[5]:7.2f} {r[6]:7.2f} {r[7]:6.2f} {r[8]:6.2f} {r[9]}/{r[10]}")
hi = [r for r in rows if r[0] >= 0.30]
w = [r[1] for r in hi]
print("écart moyen pondéré (>= 30 %%) : %+.1f %%" % (sum(r[3] * r[1] for r in hi) / sum(w)))
print("rendement (>= 30 %%) : %+.1f %%" % (100 * (sum(r[6] for r in hi) / sum(r[5] for r in hi) - 1)))
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
u = np.array([r[0] for r in rows]) * 100
ax[0].plot(u, [r[1] for r in rows], 'o-', color='0.3', label='sans cage (21/10, 12 V)')
ax[0].plot(u, [r[2] for r in rows], 's-', color='tab:orange', label='cage P2d (24/10, 3 escaliers)')
ax[0].axvspan(78, 101, color='tab:red', alpha=0.08, label='limite 8,5 A (CC)')
ax[0].set_xlabel('commande de gaz (%)'); ax[0].set_ylabel('poussée (g)'); ax[0].grid(alpha=.3); ax[0].legend()
ax[0].set_title("Poussée avec et sans la cage d'hélice")
ax[1].errorbar(u, [r[3] for r in rows], yerr=[r[4] for r in rows], fmt='o', color='tab:orange', capsize=3)
ax[1].axhline(0, color='0.4', lw=1); ax[1].axvspan(78, 101, color='tab:red', alpha=0.08)
ax[1].set_xlabel('commande de gaz (%)'); ax[1].set_ylabel('écart de poussée avec cage (%)'); ax[1].grid(alpha=.3)
ax[1].set_title('Effet de la cage (barres : dispersion des répétitions)')
fig.tight_layout(); fig.savefig(FIG, dpi=120)
