"""Essai réel d'une loi économe vs prédiction nominale : α, tête, gaz, puissance et énergie (modèle électrique de
energie.py appliqué au gaz réellement commandé ; servo : courant mesuré par le servo, #P) — 15/11/2026.
Usage : reel_vs_prediction.py journal.log prediction.npz sortie.png"""
import sys, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R_EFF, KT_M, KQ, Q0, KTH, J_R, MGR, TAU_M = 0.11, 5.0e-3, 1.62e-8, 0.010, 1.57e-6, 8.6e-6, 2.81, 0.039
log, pred, sortie = sys.argv[1:4]
L, P = [], []
t_dep = None
for l in open(log):
    t, _, r = l.partition(" ")
    if r.startswith("#L,"):
        c = r.strip().split(",")
        if c[1] != "attente" and t_dep is None: t_dep = float(t)
        L.append([float(t), float(c[2]), float(c[4]), float(c[8]) / 1000, c[1] == "lqr"])
    elif r.startswith("#P,"):
        c = r.strip().split(","); P.append([float(t), float(c[4]), float(c[10])])
L = np.array(L, float); P = np.array(P, float)
L = L[L[:, 0] >= t_dep]; L[:, 0] -= t_dep; P = P[P[:, 0] >= t_dep]; P[:, 0] -= t_dep
t, al, ph, gz, lq = L.T
V = np.interp(t, P[:, 0], P[:, 1])
x = np.maximum(gz * V - 0.845, 0); Tss = 1.0 * (0.01516 * x * x + 0.05746 * x)
Tt = np.zeros_like(Tss); dt = np.diff(t, prepend=t[0])
for k in range(1, len(t)): Tt[k] = Tt[k - 1] + (Tss[k - 1] - Tt[k - 1]) * min(1, dt[k] / TAU_M)
om = np.sqrt(Tt * MGR / KTH); I = np.where(gz > 1e-3, (Q0 + KQ * om ** 2) / KT_M, 0)
Pm = R_EFF * I ** 2 + KT_M * om * I
Ps = np.interp(t, P[:, 0], P[:, 1] * P[:, 2] / 1000)
Pw = Pm + Ps
E = np.cumsum(Pw * dt) + np.cumsum(np.maximum(np.diff(0.5 * J_R * om ** 2, prepend=0), 0))
pr = np.load(pred)
tb = t[np.argmax(lq > 0)] if lq.any() else np.nan
tbp = pr["t"][np.argmax(pr["lqr"])]
fin = t[-1] if not lq.any() else t[np.where(lq > 0)[0][-1]]
i30 = min(np.searchsorted(t, min(30, fin)), len(t) - 1); j30 = min(np.searchsorted(pr["t"], t[i30]), len(pr["t"]) - 1)
print(f"bascule : réel {tb:.2f} s, prédit {tbp:.2f} s ; énergie à la bascule : réel {E[np.searchsorted(t, tb)] if lq.any() else np.nan:.0f} J, prédit {pr['E'][np.searchsorted(pr['t'], tbp)]:.0f} J")
print(f"énergie jusqu'à t = {t[i30]:.1f} s : réel (modèle sur le gaz commandé) {E[i30]:.0f} J, prédit {pr['E'][j30]:.0f} J")
ht = lq > 0; ht[: np.searchsorted(t, tb + 3)] = False
if ht.any(): print(f"tenue (après 3 s) : puissance {Pw[ht].mean():.1f} W (moteur {Pm[ht].mean():.1f} W, servo mesuré {Ps[ht].mean():.2f} W), écart {np.degrees(np.std(al[ht] - np.pi)):.2f}° rms, moyen {np.degrees(np.mean(al[ht]) - np.pi):+.2f}°, tête {np.degrees(np.mean(ph[ht])):+.1f}° ± {np.degrees(np.std(ph[ht])):.1f}°")
fig, ax = plt.subplots(4, 1, figsize=(14, 11), sharex=True)
ax[0].plot(t, np.degrees(al), label="réel"); ax[0].plot(pr["t"], np.degrees(pr["alpha"]), "--", label="prédiction")
ax[1].plot(t, np.degrees(ph), lw=.7, label="réel"); ax[1].plot(pr["t"], np.degrees(pr["phi"]), "--", lw=.7, label="prédiction")
ax[2].plot(t, gz * 100, label="réel"); ax[2].plot(pr["t"], pr["gaz"] * 100, "--", label="prédiction")
ax[3].plot(t, E, label=f"réel (modèle électrique) : {E[i30]:.0f} J à {t[i30]:.0f} s"); ax[3].plot(pr["t"], pr["E"], "--", label=f"prédiction : {pr['E'][j30]:.0f} J")
for a, y in zip(ax, ("α (°)", "tête φ (°)", "gaz (%)", "énergie (J)")): a.set_ylabel(y); a.grid(); a.legend(fontsize=8)
ax[3].set_xlabel("t depuis le départ (s)"); ax[0].set_title(f"{sys.argv[4] if len(sys.argv) > 4 else 'Loi économe'} : réel vs prédiction — bascule réel {tb:.2f} s / prédit {tbp:.2f} s")
ax[0].set_xlim(0, max(t[-1], 1))
plt.tight_layout(); plt.savefig(sortie, dpi=70)
