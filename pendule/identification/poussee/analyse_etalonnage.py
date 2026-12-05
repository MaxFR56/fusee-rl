#!/usr/bin/env python3
"""Étalonnage de la jauge du banc de poussée (20/10/2026) : données, ajustement, figure.
Lectures en g avec k0 = 391,063 comptes/g (facteur du firmware test_jauge au moment des mesures).
Masse de référence = cumul des masses annoncées (balance de cuisine).
  montée   : somme des masses posées ;
  descente : somme des masses ENCORE posées (calculée depuis la fin, à vide = 0),
             parce que les masses annoncées à la pose et au retrait ne coïncident pas.
Sorties : CSV + PNG dans sorties/ (donnees, figures)."""
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SORTIES = "sorties"
K0 = 391.063

# (étape, masse ajoutée(+)/retirée(-) annoncée, lecture stabilisée g, écart-type g, stable)
montee = [("tare", 0, 0.0, 0.24, True),
          ("+952", 952, 952.3, 0.25, True),
          ("+479", 479, 1431.5, 1.04, True),
          ("+276", 276, 1707.7, 1.22, True),
          ("+274", 274, 1982.8, 0.48, True),
          ("+341", 341, 2324.2, 0.56, True),
          ("+304", 304, 2631.5, 1.03, True),
          ("+207", 207, 2838.5, 1.19, True),
          ("+161", 161, 2998.8, 1.22, True),
          ("+201", 201, 3201.9, 3.77, False),   # pile qui bouge : 3 206,9 puis 3 201,9
          ("+128", 128, 3337.5, 0.93, False),   # dérive : 3 344,3 -> 3 337,5
          ("+1230", 1230, 4674.0, 2.63, False)]  # 91 % PE, dérive 4 709,6 -> 4 674,0
descente = [("-1310", 1310, 3349.2, 4.47, False),  # juste après 4,5 kg (fluage)
            ("-202", 202, 3135.9, 0.61, True),
            ("-161", 161, 2972.9, 0.82, True),
            ("-207", 207, 2761.1, 0.75, True),
            ("-129", 129, 2631.7, 0.97, True),
            ("-342", 342, 2289.3, 0.81, True),
            ("-276", 276, 2014.6, 1.07, True),
            ("-277", 277, 1738.5, 0.42, True),
            ("-478", 478, 1259.8, 0.54, True),
            ("-305", 305, 953.8, 0.71, True),
            ("-953", 953, 0.6, 0.24, True)]

rows = []
m = 0
for e, dm, g, sd, ok in montee:
    m += dm
    rows.append(("montee", e, m, g, sd, ok))
restant = sum(x[1] for x in descente)
for e, dm, g, sd, ok in descente:
    restant -= dm
    rows.append(("descente", e, restant, g, sd, ok))

ref = np.array([r[2] for r in rows], float)
lu = np.array([r[3] for r in rows], float)
ok = np.array([r[5] for r in rows])
a, b = np.polyfit(ref[ok], lu[ok], 1)
c2 = np.polyfit(ref[ok], lu[ok], 2)
res = lu - (a * ref + b)
k = K0 * a
print(f"lin : lu = {a:.5f} m + {b:.2f}  -> k = {k:.2f} comptes/g ; résidus stables : max {abs(res[ok]).max():.2f} g, rms {np.sqrt((res[ok]**2).mean()):.2f} g")
print(f"quad: {c2}")

with open(f"{SORTIES}/donnees/jauge-etalonnage-2026-10-20.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["sens", "etape", "masse_ref_g", "lu_g", "ecart_type_g", "stable", "comptes", "residu_lin_g"])
    for r, rr in zip(rows, res):
        w.writerow([r[0], r[1], r[2], r[3], r[4], int(r[5]), round(r[3] * K0), round(rr, 2)])

fig, (ax, axr) = plt.subplots(2, 1, figsize=(8, 8.2), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1]))
xx = np.linspace(0, 4800, 200)
ax.plot(xx, a * xx + b, "-", color="0.4", lw=1, label=f"ajustement : lu = {a:.4f}·m {b:+.1f} g  (k = {k:.1f} comptes/g)")
for sens, lab, col, mk in (("montee", "charge", "tab:blue", "o"), ("descente", "décharge", "tab:orange", "s")):
    i = np.array([r[0] == sens for r in rows])
    ax.plot(ref[i], lu[i], "-", color=col, lw=0.8, alpha=0.6)
    ax.plot(ref[i & ok], lu[i & ok], mk, color=col, ms=6, label=f"{lab} (stable)")
    ax.plot(ref[i & ~ok], lu[i & ~ok], mk, mfc="none", color=col, ms=7, label=f"{lab} (instable / dérive)")
    axr.plot(ref[i & ok], res[i & ok], mk, color=col, ms=5)
    axr.plot(ref[i & ~ok], res[i & ~ok], mk, mfc="none", color=col, ms=6)
    axr.plot(ref[i], res[i], "-", color=col, lw=0.6, alpha=0.5)
ax.axvspan(0, 1000, color="tab:green", alpha=0.07, label="plage de poussée (≤ ~1 kgf)")
ax.set_ylabel("lecture de la jauge (g)")
ax.set_title("Jauge 5 kg + NAU7802 (gain 128, 80 SPS) — étalonnage du 20/10/2026")
ax.legend(fontsize=8, loc="upper left")
ax.grid(alpha=0.3)
axr.axhline(0, color="0.4", lw=1)
axr.set_ylim(-6, 8)
hors = [f"{r[2]} g : {y:+.0f}" for r, y in zip(rows, res) if y > 8]
axr.text(0.99, 0.95, "hors cadre (instables) :\n" + "\n".join(hors), transform=axr.transAxes,
         ha="right", va="top", fontsize=8, color="tab:red", bbox=dict(fc="white", ec="tab:red", alpha=0.9))
axr.set_ylabel("lecture − ajustement (g)")
axr.set_xlabel("masse de référence (g, balance de cuisine)")
axr.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(f"{SORTIES}/figures/jauge-etalonnage-2026-10-20.png", dpi=130)
