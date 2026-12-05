#!/usr/bin/env python3
"""21/11/2026 : nmpc-kalman-gaussiennes-v1 (ce qui est combiné : deux distributions) et nmpc-kalman-bruits-v1
(d'où viennent les bruits : quantification du codeur ; bruits du modèle choisis par balayage en simulation)."""
import os, sys, copy
import numpy as np
from scipy.linalg import solve_discrete_are
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sim"))
import pendule as P
DOS = sys.argv[1]
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False})
T = 0.01; q = 2 * np.pi / 2400; sig = q / np.sqrt(12)
A = np.array([[1, T, T * T / 2], [0, 1, T], [0, 0, 1]]); C = np.array([[1.0, 0, 0]])
def gains(qv, qd):
    W = np.diag([0, qv ** 2, qd ** 2]) + 1e-12 * np.eye(3)
    Pp = solve_discrete_are(A.T, C.T, W, np.array([[sig ** 2]]))
    return (Pp @ C.T / (C @ Pp @ C.T + sig ** 2)).ravel(), Pp
L, Pp = gains(0.05, 0.1)
# ---------------- 1. gaussiennes
s_pred = np.sqrt(Pp[0, 0]); s_post = np.sqrt(Pp[0, 0] * sig ** 2 / (Pp[0, 0] + sig ** 2))
mu_pred, y = 0.0, 0.08 * np.pi / 180 * 1.0                         # prédiction en 0, mesure à +0,08°
k = Pp[0, 0] / (Pp[0, 0] + sig ** 2); mu_post = mu_pred + k * (y - mu_pred)
x = np.linspace(-0.25, 0.3, 600) * np.pi / 180
g = lambda m, s: np.exp(-0.5 * ((x - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))
fig, ax = plt.subplots(figsize=(12, 4.8))
X = np.degrees(x)
ax.fill_between(X, g(mu_pred, s_pred), color="#2a78d6", alpha=0.25); ax.plot(X, g(mu_pred, s_pred), color="#2a78d6", lw=2, label=f"prédiction du modèle : θ̂⁻, écart type {np.degrees(s_pred):.3f}°")
ax.fill_between(X, g(y, sig), color="#e67e22", alpha=0.25); ax.plot(X, g(y, sig), color="#e67e22", lw=2, label=f"mesure du codeur : θ_mes, écart type {np.degrees(sig):.3f}° (quantification)")
ax.fill_between(X, g(mu_post, s_post), color="#1baf7a", alpha=0.35); ax.plot(X, g(mu_post, s_post), color="#1baf7a", lw=2.6, label=f"combinaison : θ̂, écart type {np.degrees(s_post):.3f}° (plus étroite que les deux)")
for m, c in ((mu_pred, "#2a78d6"), (y, "#e67e22"), (mu_post, "#1baf7a")): ax.axvline(np.degrees(m), color=c, ls=":", lw=1.2)
ax.annotate("", xy=(np.degrees(mu_post), ax.get_ylim()[1] * 0.92), xytext=(np.degrees(mu_pred), ax.get_ylim()[1] * 0.92), arrowprops=dict(arrowstyle="->", lw=1.6))
ax.text(np.degrees(mu_pred) + 0.002, ax.get_ylim()[1] * 0.95, f"on avance de {k:.2f} × l'écart (gain de Kalman)", fontsize=9.5)
ax.set_xlabel("angle (°, autour de la prédiction)"); ax.set_yticks([]); ax.legend(fontsize=9.5, loc="upper left", bbox_to_anchor=(0, 0.85))
ax.set_title("Le filtre de Kalman combine deux distributions : moyenne pondérée par la confiance, poids = P⁻/(P⁻ + σ²) = 0,70", loc="left", fontsize=10.5)
fig.tight_layout(); fig.savefig(os.path.join(DOS, "nmpc-kalman-gaussiennes-v1.png"), dpi=130, bbox_inches="tight"); plt.close(fig)
print("s_pred", np.degrees(s_pred), "sig", np.degrees(sig), "s_post", np.degrees(s_post), "k", k)
# ---------------- 2. bruits
pn = P.Params(); pv = copy.copy(pn); pv.bJ *= 1.5; pv.CJ *= 1.5; pv.couple_par = 0.05 / 0.122
def pas(p, a, v, d=0.0):
    for _ in range(20):
        acc = P.acc_bras(p, a, v, 0, 0, 0, 0) + d; v += T / 20 * acc; a += T / 20 * v
    return a, v
def simuler(Lg, Tt=6.0):
    """balancement avec poussées de 2 N·m (100 ms toutes les 1,5 s) et bruit d'accélération 0,3 rad/s² (comme l'évaluation)"""
    a, v = np.radians(100.0), 0.0; ah = vh = None; dh = 0.0; E = []; rng = np.random.default_rng(1)
    for kk in range(int(Tt / T)):
        t = kk * T; pv.couple_par = 0.05 / 0.122 + (2.0 / 0.122 if (t % 1.5) < 0.1 else 0.0)
        for _ in range(20):
            acc = P.acc_bras(pv, a, v, 0, 0, 0, 0) + 0.3 * rng.standard_normal(); v += T / 20 * acc; a += T / 20 * v
        am = np.round(a / q) * q
        if ah is None: ah, vh = am, 0.0
        ap, vp = pas(pn, ah, vh, dh); e = am - ap
        ah, vh, dh = ap + Lg[0] * e, vp + Lg[1] * e, dh + Lg[2] * e
        if t > 1: E.append(vh - v)
    return np.sqrt(np.mean(np.square(E)))
fac = np.logspace(-1.5, 1.5, 13); ev = [simuler(gains(0.05 * f, 0.1)[0]) for f in fac]; ed = [simuler(gains(0.05, 0.1 * f)[0]) for f in fac]
fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
t = np.linspace(0, 0.02, 400); th = np.radians(1.0) + 0.6 * t          # angle qui avance lentement
thm = np.round(th / q) * q
a0 = ax[0]; a0.plot(t * 1e3, np.degrees(th), "k", lw=2, label="angle vrai"); a0.step(t * 1e3, np.degrees(thm), where="post", color="#e67e22", lw=2, label="mesure du codeur (pas de 0,15°)")
a0.set_xlabel("temps (ms)"); a0.set_ylabel("angle (°)"); a0.grid(alpha=0.3); a0.legend(fontsize=9.5, loc="upper left")
ins = a0.inset_axes([0.55, 0.08, 0.42, 0.42]); err = np.degrees(np.random.default_rng(0).uniform(-q / 2, q / 2, 20000))
ins.hist(err, bins=30, color="#e67e22", alpha=0.7, density=True); ins.set_title("erreur de mesure : uniforme sur ±0,075°", fontsize=8.5)
ins.set_yticks([]); ins.tick_params(labelsize=8)
a0.set_title("(a) Bruit de mesure v : le codeur arrondit au pas q = 0,15° ; erreur uniforme sur ±q/2\n→ variance q²/12, écart type σ = q/√12 = 0,043° (calculé, pas réglé)", loc="left", fontsize=10.5)
a1 = ax[1]
a1.loglog(0.05 * fac, ev, "o-", color="#2a78d6", label="on fait varier le bruit sur θ̇ (le bruit sur d reste 0,1)")
a1.loglog(0.1 * fac, ed, "s-", color="#c0392b", label="on fait varier le bruit sur d (le bruit sur θ̇ reste 0,05)")
a1.plot(0.05, simuler(L), "*", color="k", ms=16, label="valeurs retenues (0,05 ; 0,1)")
a1.set_xlabel("écart type supposé du bruit du modèle, par pas"); a1.set_ylabel("erreur rms de l'observateur sur θ̇ (rad/s)")
a1.grid(alpha=0.3, which="both"); a1.legend(fontsize=9, loc="upper center")
a1.set_title("(b) Bruits du modèle w : choisis à la main, vérifiés par balayage en simulation (balancement + poussées de 2 N·m) :\ntrop petit = l'observateur réagit trop lentement aux poussées ; trop grand = il suit le bruit. Creux près de 0,05 ; d peu sensible", loc="left", fontsize=10.5)
fig.tight_layout(); fig.savefig(os.path.join(DOS, "nmpc-kalman-bruits-v1.png"), dpi=130, bbox_inches="tight"); plt.close(fig)
print("balayage v", np.round(ev, 3)); print("balayage d", np.round(ed, 3))
