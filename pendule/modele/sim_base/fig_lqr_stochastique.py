#!/usr/bin/env python3
"""Figure : exécution du LQR stochastique sur le modèle linéaire augmenté — même gain K,
états tirés au hasard (bruit additif sur la vitesse du bras), commandes recalculées à chaque pas. Sortie riccati… lqr-execution-stochastique-v1.png."""
import numpy as np, pendule as P, commande as C
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
p = P.Params(); A, B, _ = C.lineariser(p, 0.55)
K, Az, Bz = C.lqr_retard(A, B, np.diag([100, 1, 0.1, 0.001]), np.array([[10]]))
N = 200; z0 = np.array([np.radians(3), 0, 0, 0, 0]); sig = 0.03     # bruit : écart-type 0,03 rad/s sur θ̇ à chaque pas
rng = np.random.default_rng(3)
fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True); t = np.arange(N + 1) * 0.01
for k in range(4):
    z = z0.copy(); Z = [z]; U = []
    for _ in range(N):
        u = float(-(K @ z)[0]); U.append(u)
        w = np.zeros(5) if k == 0 else np.array([0, rng.normal(0, sig), 0, 0, 0])
        z = Az @ z + Bz.ravel() * u + w; Z.append(z)
    Z = np.array(Z); lab = 'sans bruit (déterministe)' if k == 0 else f'avec bruit, tirage {k}'
    st = dict(color='k', lw=2) if k == 0 else dict(lw=1)
    ax[0].plot(t, np.degrees(Z[:, 0]), label=lab, **st); ax[1].step(t[:-1], np.degrees(U), where='post', **st)
ax[0].set_ylabel('écart au sommet θ (°)'); ax[1].set_ylabel('commande $u_t=-Kx_t$ (°)'); ax[1].set_xlabel('temps (s)')
for a in ax: a.grid(alpha=.3)
ax[0].legend(fontsize=8); ax[0].set_title('Même gain K pour tous ; le bruit change les états, donc les commandes calculées à partir d\'eux', fontsize=10)
fig.tight_layout(); fig.savefig("sorties/figures/lqr-execution-stochastique-v1.png", dpi=105)
