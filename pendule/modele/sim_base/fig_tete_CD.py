#!/usr/bin/env python3
"""Figure : essais C + D (tête qui bouge, moteur coupé) — tête φ mesurée et bras δ mesuré / simulé
avec les paramètres identifiés (sim/params/tete_20261114.json). 18/11/2026. Sortie ident-tete-CD-v2.png."""
import sys, json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import os
PENDULE_RL = os.environ.get("PENDULE_RL", "pendule_RL")   # racine du projet d'origine du banc (journaux bruts, paramètres)
LOG = PENDULE_RL + "/banc/essais/donnees/20261114_142226_tete_CD.log"
sys.argv = ["ident_tete.py", LOG, PENDULE_RL + "/sim/params/lachers_20261114.json"]
src = open(PENDULE_RL + "/sim/ident_tete.py").read()
exec(src[:src.index('print(f"{len(inter)} intervalles')])
P = json.load(open(PENDULE_RL + "/sim/params/tete_20261114.json"))
par = [P["eta"], P["kappa"], P["phi0"], P["alpha_eq"]]
ph, dph, ddph = phi_de(pg, par[2])
sd = []
for a0, b0 in inter:
    i0, i1 = np.searchsorted(tg, [a0 + 1.0, b0]); sd.append(np.std(ph[i0:i1]))
osc = list(np.argsort(sd)[::-1][:2]); choix = [0, 3] + [int(x) for x in osc]
fig, ax = plt.subplots(2, len(choix), figsize=(15, 6.5), sharex='col')
for k, ii in enumerate(choix):
    a0, b0 = inter[ii]; i0, i1 = np.searchsorted(tg, [a0 + 0.05, b0])
    s = simuler(par, i0, i1, ph, dph, ddph); tt = tg[i0:i1] - tg[i0]
    ax[0, k].plot(tt, np.degrees(ph[i0:i1]), color='tab:purple', lw=1.2, label='tête φ mesurée (imposée au modèle)')
    ax[1, k].plot(tt, np.degrees(ag[i0:i1]), color='tab:blue', lw=1.4, label='bras δ mesuré (codeur)')
    ax[1, k].plot(tt, np.degrees(s), '--', color='tab:orange', lw=1.2, label='bras δ simulé (paramètres identifiés)')
    e = np.degrees(np.sqrt(np.mean((s - ag[i0:i1]) ** 2)))
    ax[0, k].set_title(f"intervalle {ii + 1}", fontsize=10); ax[1, k].set_title(f"écart rms {e:.2f}°".replace('.', ','), fontsize=9)
    ax[1, k].set_xlabel("temps (s)"); ax[0, k].grid(alpha=.3); ax[1, k].grid(alpha=.3)
ax[0, 0].set_ylabel("tête φ (°)"); ax[1, 0].set_ylabel("bras δ depuis le bas (°)")
ax[0, 0].legend(fontsize=7); ax[1, 0].legend(fontsize=7)
fig.suptitle("Essais C + D, moteur coupé : la tête bouge (en haut), le bras réagit (en bas)", fontsize=11)
fig.tight_layout(); fig.savefig("sorties/figures/ident-tete-CD-v2.png", dpi=100)
print(len(inter), "intervalles")
