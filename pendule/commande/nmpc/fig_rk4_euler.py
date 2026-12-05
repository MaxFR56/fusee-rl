#!/usr/bin/env python3
"""Figure nmpc-rk4-euler-v1 (20/11/2026) : pourquoi RK4 plutôt qu'Euler pour simuler le modèle du NMPC.
Servo du modèle lissé : φ̈ = ω_s²(φ_cmd − φ) − (γ+β)φ̇ − F tanh(φ̇/0,5)  (pente du frottement en 0 : F/0,5 = 140 s⁻¹)."""
import sys, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
SORTIE = sys.argv[1]
W2, D, F, ES = 19480.0, 367.2, 70.0, 0.5
def f(x, c):
    phi, w = x
    return np.array([w, W2 * (c - phi) - D * w - F * np.tanh(w / ES)])
def euler(x, c, h): return x + h * f(x, c)
def rk4(x, c, h):
    k1 = f(x, c); k2 = f(x + h / 2 * k1, c); k3 = f(x + h / 2 * k2, c); k4 = f(x + h * k3, c)
    return x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
def simuler(meth, h, T=0.12, c=np.radians(30)):
    n = int(round(T / h)); x = np.zeros(2); X = [x]
    for _ in range(n): x = meth(x, c, h); X.append(x)
    return np.arange(n + 1) * h, np.array(X)
tr, Xr = simuler(rk4, 1e-5)                      # référence (pas minuscule)
def erreur(t, X):                                # écart max sur toute la trajectoire, aux instants du pas
    i = np.round(t / 1e-5).astype(int); i = i[i < len(Xr)]
    e = np.max(np.abs(X[:len(i), 0] - Xr[i, 0])); return np.degrees(e) if np.isfinite(e) and e < 1 else np.nan
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False})
fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.4))
a.plot(tr * 1e3, np.degrees(Xr[:, 0]), color="k", lw=2.5, label="référence (pas de 0,01 ms)")
t, X = simuler(rk4, 0.005); a.plot(t * 1e3, np.degrees(X[:, 0]), "o-", color="#2a78d6", ms=5, lw=1.6, label="RK4, 5 ms (le NMPC) : sur la référence")
t, X = simuler(euler, 0.005); a.plot(t * 1e3, np.degrees(X[:, 0]), "s-", color="#e67e22", ms=4, lw=1.4, label="Euler, 5 ms : en retard puis trop haut")
t, X = simuler(euler, 0.007); a.plot(t * 1e3, np.degrees(X[:, 0]), "x-", color="#c0392b", ms=6, lw=1.4, label="Euler, 7 ms : explose (limite 6,6 ms)")
a.set_ylim(-20, 60); a.set_xlabel("temps (ms)"); a.set_ylabel("angle de la tête φ (°)"); a.grid(alpha=0.3)
a.legend(fontsize=9, loc="lower right")
a.set_title("(a) Échelon de 30° sur le servo du modèle (mode le plus rapide : −303 s⁻¹)\nEuler n'est stable que si h < 2/303 = 6,6 ms ; RK4 jusqu'à 2,79/303 = 9,2 ms", loc="left", fontsize=10.5)
for meth, nev, coul, nom in ((euler, 1, "#c0392b", "Euler (1 évaluation de f par pas)"), (rk4, 4, "#2a78d6", "RK4 (4 évaluations de f par pas)")):
    E, N = [], []
    for m in (900, 800, 700, 600, 500, 400, 300, 200, 150, 100, 60, 40, 25, 15, 10):
        h = m * 1e-5; t, X = simuler(meth, h); E.append(erreur(t, X)); N.append(nev / h)
    b.loglog(N, E, "o-", color=coul, label=nom)
b.axvline(4 / 0.005, color="#2a78d6", ls=":", lw=1.2); b.text(4 / 0.005 * 1.08, 3e-4, "RK4 à 5 ms\n(le NMPC)", color="#2a78d6", fontsize=9)
b.set_xlabel("évaluations de f par seconde simulée (coût du calcul)"); b.set_ylabel("erreur max sur φ (°)")
b.grid(alpha=0.3, which="both"); b.legend(fontsize=9.5, loc="upper right")
b.set_title("(b) Précision contre coût : au même pas de 5 ms, RK4 est ~10× plus précis ;\nà coût égal ici (≈ 800 évaluations/s) ils se valent, puis RK4 gagne vite (erreur en h⁴ contre h)", loc="left", fontsize=10.5)
fig.tight_layout(); fig.savefig(SORTIE, dpi=130, bbox_inches="tight"); print(SORTIE)
