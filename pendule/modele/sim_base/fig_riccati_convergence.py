#!/usr/bin/env python3
"""Figure : récurrence de Riccati à rebours, P_t et K_t qui se stabilisent (horizon infini).
Sortie riccati-convergence-v1.png. 19/11/2026."""
import numpy as np, pendule as P, commande as C
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
p = P.Params(); A, B, _ = C.lineariser(p, 0.55)
K_inf, Az, Bz = C.lqr_retard(A, B, np.diag([100, 1, 0.1, 0.001]), np.array([[10]]))
Qz = np.zeros((5, 5)); Qz[:4, :4] = np.diag([100, 1, 0.1, 0.001]); R = 10.0
Pt = Qz.copy(); Ks, P11 = [], []
for n in range(300):
    M = R + (Bz.T @ Pt @ Bz)[0, 0]; N = Bz.T @ Pt @ Az
    K = N / M; Pt = Qz + Az.T @ Pt @ Az - N.T @ N / M
    Ks.append(K.ravel()); P11.append(Pt[0, 0])
Ks = np.array(Ks); n = np.arange(1, 301)
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(n, P11, color='tab:blue'); ax[0].axhline(P11[-1], color='k', ls=':', lw=1)
ax[0].set_xlabel('pas en arrière depuis la fin (T − t)'); ax[0].set_title('$P_t$ (coefficient de $\\theta^2$) : se stabilise', fontsize=10)
for j, (nom, c) in enumerate([('$\\theta$', 'tab:red'), ('$\\dot\\theta$', 'tab:orange')]):
    ax[1].plot(n, -Ks[:, j], color=c, label=f'$-K_t$ sur {nom}'); ax[1].axhline(-K_inf[0, j], color=c, ls=':', lw=1)
ax[1].set_xlabel('pas en arrière depuis la fin (T − t)'); ax[1].set_title('gains $K_t$ → gain constant $K$ (pointillés)', fontsize=10); ax[1].legend(fontsize=8)
for a in ax: a.grid(alpha=.3); a.axvline(176, color='0.5', lw=.8, ls='--')
ax[0].text(180, P11[-1] * 0.5, 'stable à 10⁻⁹ près : 176 pas (1,8 s)', fontsize=8, color='0.4')
fig.suptitle("Récurrence de Riccati à rebours ($P_T=Q$) : loin de la fin, $P_t$ et $K_t$ ne changent plus → horizon infini", fontsize=10)
fig.tight_layout(); fig.savefig("sorties/figures/riccati-convergence-v1.png", dpi=110)
print(-Ks[-1][:2], -K_inf[0, :2])
