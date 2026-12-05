#!/usr/bin/env python3
"""21/11/2026 : nmpc-kalman-recurrence-v1 : la récurrence de Kalman pas à pas, depuis une incertitude de départ, jusqu'à l'équilibre."""
import sys, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
T = 0.01; q = 2 * np.pi / 2400; s2 = (q / np.sqrt(12)) ** 2; W = np.diag([0, .05 ** 2, .1 ** 2])
A = np.array([[1, T, T * T / 2], [0, 1, T], [0, 0, 1]])
P = np.diag([s2, 1.0, 1.0]); R = []
for k in range(1, 401):
    Pm = A @ P @ A.T + W; S = Pm[0, 0] + s2; L = Pm[:, 0] / S; P = Pm - np.outer(Pm[:, 0], Pm[:, 0]) / S
    R.append((k, np.degrees(np.sqrt(Pm[0, 0])), np.degrees(np.sqrt(P[0, 0])), np.sqrt(P[1, 1]), np.sqrt(P[2, 2]), *L))
R = np.array(R)
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False})
B, O, G, Rr = "#2563eb", "#d97706", "#059669", "#dc2626"
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
ax[0].semilogx(R[:, 0], R[:, 1], "o-", color=B, ms=3, label="écart type de l'angle PRÉDIT √P⁻θθ")
ax[0].semilogx(R[:, 0], R[:, 2], "s-", color=G, ms=3, label="écart type de l'angle CORRIGÉ √Pθθ")
ax[0].axhline(np.degrees(np.sqrt(s2)), color=O, ls="--", label="écart type de la mesure σ = 0,043°")
ax[0].set_ylim(0, 0.2); ax[0].set_ylabel("°"); ax[0].legend(fontsize=8.5); ax[0].set_title("(a) angle : 0,066° prédit, 0,036° corrigé", loc="left")
ax[1].loglog(R[:, 0], R[:, 3], "s-", color=G, ms=3, label="vitesse √Pθ̇θ̇ (rad/s)")
ax[1].loglog(R[:, 0], R[:, 4], "^-", color=G, ms=3, alpha=0.6, label="d √Pdd (rad/s²)")
ax[1].legend(fontsize=8.5); ax[1].set_title("(b) incertitudes après correction", loc="left")
for i, (lab, m) in enumerate((("L₁ (angle)", 1), ("L₂ (vitesse) / 100", 100), ("L₃ (d) / 100", 100))):
    ax[2].semilogx(R[:, 0], R[:, 5 + i] / m, "o-", ms=3, color=Rr, alpha=1 - 0.3 * i, label=lab)
ax[2].legend(fontsize=8.5); ax[2].set_title("(c) gains → 0,699 ; 37,7 ; 72,6", loc="left")
for a in ax: a.set_xlabel("pas k (10 ms)"); a.grid(alpha=0.3, which="both")
fig.suptitle("Récurrence de Kalman depuis une incertitude de départ (vitesse 1 rad/s, d 1 rad/s²) : tout se stabilise ; les valeurs d'équilibre sont celles utilisées",
             x=0.01, ha="left", fontsize=10.5)
fig.tight_layout(); fig.savefig(sys.argv[1], dpi=130, bbox_inches="tight"); print("ok")
