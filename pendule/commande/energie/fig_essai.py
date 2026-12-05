"""Figure simple d'un essai du banc : α, tête, gaz (+ marques de poussées / bascules) — 15/11/2026.
Usage : fig_essai.py journal.log sortie.png titre"""
import sys, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
log, sortie, titre = sys.argv[1:4]
L, ev = [], []
for l in open(log):
    t, _, r = l.partition(" ")
    if r.startswith("#L,"):
        c = r.strip().split(","); L.append([float(t), float(c[2]), float(c[4]), float(c[8]) / 10])
    elif r.startswith(("#POUSSEE", "#BASCULE", "#SORTIE")): ev.append((float(t), r.split()[0][1:], r.strip()))
L = np.array(L); t0 = L[0, 0]
fig, ax = plt.subplots(3, 1, figsize=(15, 9), sharex=True)
ax[0].plot(L[:, 0], np.degrees(L[:, 1]) % 360 - 180, lw=.8); ax[0].set_ylabel("écart au sommet (°)"); ax[0].set_ylim(-60, 60)
ax[1].plot(L[:, 0], np.degrees(L[:, 2]), lw=.7); ax[1].set_ylabel("tête φ (°)")
ax[2].plot(L[:, 0], L[:, 3]); ax[2].set_ylabel("gaz (%)"); ax[2].set_xlabel("t (s)")
for t, k, txt in ev:
    c = {"POUSSEE": "r", "BASCULE": "g", "SORTIE": "k"}[k]
    for a in ax: a.axvline(t, c=c, lw=.6, ls="--")
    if k == "POUSSEE": ax[0].text(t, 52, txt.split()[1] + " ms " + txt.split()[-1], fontsize=7, rotation=90, va="top")
for a in ax: a.grid()
ax[0].set_title(titre + " (rouge : poussée, vert : bascule, noir : sortie → repompage)")
plt.tight_layout(); plt.savefig(sortie, dpi=70)
