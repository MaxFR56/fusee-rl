#!/usr/bin/env python3
"""Figure : pompages réels, modèle recalé (avance de l'hélice) et modèle du banc
(poussée statique de la jauge, sans avance) — 18/11/2026. Sortie pompages-mesure-modele-v3.png."""
import types
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import pendule as P
from fit_avance_lib import sim_pompage_traj
import os
PENDULE_RL = os.environ.get("PENDULE_RL", "pendule_RL")   # racine du projet d'origine du banc (journaux bruts, paramètres)
D = PENDULE_RL + "/banc/essais/donnees/"
fs = [D + "20261114_160739_pompage_G25.log", D + "20261114_160426_pompage_G35.log", D + "20261114_160959_pompage_G45.log"]
p_rec = P.Params()
p_banc = P.Params(); p_banc.kp = None; p_banc.s_T = 1.0
def t_ss_banc(self, gaz, V):                       # jauge du banc (21/10, + DShot 3,5 %, cage −2 %), ramenée à T/mgr
    uV = gaz * V; return (6.19 * uV + 4.31 * uV * uV) * 1.035 * 0.98 * 9.81e-3 / self.mgr
p_banc.t_ss = types.MethodType(t_ss_banc, p_banc)
fig, ax = plt.subplots(3, 1, figsize=(13, 9.5))
for k, f in enumerate(fs):
    ent = open(f).readline().split(); G, PHM, FRAC = int(ent[3]) / 1000, float(ent[5]), float(ent[7])
    C = np.array([[float(x) for x in l.split()[1].split(",")[1:5]] for l in open(f) if " #C," in l])
    t = (C[:, 0] - C[0, 0]) / 1e6; a = np.unwrap((C[:, 1] * 2 * np.pi / 2400 + np.pi) % (2 * np.pi) - np.pi)
    i0 = np.argmax(C[:, 2] > 0); i_off = i0 + np.argmax(C[i0:, 2] == 0); V = float(np.mean(C[i0:i_off, 3]))
    m = (t - t[i0] > -1) & (t - t[i0] < 16)
    ax[k].plot(t[m] - t[i0], np.degrees(a[m]), lw=1.6, color='tab:blue', label="mesure (codeur)")
    ts, al = sim_pompage_traj(p_rec, G, PHM, FRAC, V, 16.0); ax[k].plot(ts, np.degrees(al), "--", lw=1.2, color='tab:orange', label="modèle (poussée en place + avance, pas de la fiche)")
    ts, al = sim_pompage_traj(p_banc, G, PHM, FRAC, V, 16.0); ax[k].plot(ts, np.degrees(al), ":", lw=1.3, color='tab:red', label="modèle du banc (poussée de la jauge, sans avance)")
    ax[k].set_title(f"pompage : gaz {G*100:.0f} %, tête ±{PHM:.0f}° selon le sens du bras, arrêt quand E ≥ {FRAC:g} E_sommet".replace('.', ','), fontsize=10)
    ax[k].set_ylabel("angle depuis le bas δ (°)"); ax[k].grid(alpha=.3)
ax[0].legend(fontsize=8, loc='upper left'); ax[-1].set_xlabel("temps depuis le démarrage du moteur (s)")
plt.tight_layout(); plt.savefig("sorties/figures/pompages-mesure-modele-v3.png", dpi=90)
