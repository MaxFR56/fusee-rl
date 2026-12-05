#!/usr/bin/env python3
"""Figure : pourquoi l'exponentielle apparaît quand on discrétise (mode du servo, λ = −303 s⁻¹, pas 10 ms).
Sortie discretisation-exponentielle-v2.png. 19/11/2026."""
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
Ts = 0.01
fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
for k, (lam, tit) in enumerate([(-303.0, "mode rapide (servo), λ = −303 s⁻¹"), (4.78, "mode lent (pendule), λ = +4,78 s⁻¹")]):
    t = np.linspace(0, Ts, 300); a = ax[k]
    a.plot(t * 1e3, np.exp(lam * t), 'k-', lw=2, label=f"solution exacte $e^{{\\lambda t}}$ → $e^{{\\lambda \\Delta t}}$ = {np.exp(lam*Ts):.3f}".replace('.', ','))
    for N, c in [(1, 'tab:red'), (3, 'tab:orange'), (10, 'tab:green'), (50, 'tab:blue')]:
        h = Ts / N; x = [1.0]
        for _ in range(N): x.append(x[-1] * (1 + lam * h))
        a.plot(np.arange(N + 1) * h * 1e3, x, 'o-', color=c, ms=3, lw=1, label=f"Euler en {N} sous-pas : $(1+\\lambda \\Delta t/{N})^{{{N}}}$ = {x[-1]:.3f}".replace('.', ','))
    a.axhline(0, color='0.6', lw=.8); a.set_xlabel("temps dans le pas (ms)"); a.set_ylabel("x(t) / x(0)"); a.set_title(tit, fontsize=10)
    a.grid(alpha=.3); a.legend(fontsize=7)
ax[0].set_ylim(-2.2, 1.2)
fig.suptitle("Sur un pas de 10 ms, $\\dot x=\\lambda x$ : Euler en un pas ($1+\\lambda \\Delta t$) contre la solution exacte ; plus on coupe le pas, plus on tend vers l'exponentielle", fontsize=10)
fig.tight_layout(); fig.savefig("sorties/figures/discretisation-exponentielle-v2.png", dpi=110)
