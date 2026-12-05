#!/usr/bin/env python3
"""21/11/2026 : nmpc-observateur-v2 (libellés : le « vrai » pendule est simulé) et nmpc-observateur-convergence-v1
(comment deux écarts d'angle corrigent aussi la vitesse et d)."""
import os, sys, subprocess
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
DOS = sys.argv[1]; ICI = os.path.dirname(os.path.abspath(__file__))
# v2 de la figure de l'observateur : même calcul, libellés corrigés
s = open(os.path.join(ICI, "fig_observateur_v1.py")).read()
s = s.replace('"vraie vitesse (simulation)"', '"vitesse du pendule « réel » (simulé avec d\'autres paramètres ; l\'observateur ne la voit pas)"')
s = s.replace('"accélération que le modèle nominal n\'explique pas (vraie)"', '"accélération que le modèle nominal n\'explique pas (connue ici car le « réel » est simulé)"')
s = s.replace("nmpc-observateur-v1.png", "nmpc-observateur-v2.png")
s = s.split("# ---------------- 2. instabilité")[0]
exec(compile(s, "fig_obs", "exec"), {"__name__": "x", "__file__": os.path.join(ICI, "fig_observateur_v1.py")} | {"sys": type("S", (), {"argv": ["", DOS], "path": sys.path})})
# convergence : erreur d'estimation e = vrai − estimé, sans bruit ; après chaque pas : e⁺ = (I − L C) A e
T = 0.01; A = np.array([[1, T, T * T / 2], [0, 1, T], [0, 0, 1]]); C = np.array([[1.0, 0, 0]]); L = np.array([[0.699], [37.7], [72.6]])
M = (np.eye(3) - L @ C) @ A
vp = np.linalg.eigvals(M); print("valeurs propres", vp, "|vp|", abs(vp))
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
for j, (e0, titre) in enumerate((((0, 1.0, 0), "(a) l'estimation démarre avec 1 rad/s d'erreur de vitesse"),
                                  ((0, 0, 1.0), "(b) un couple inconnu apparaît : d est faux de 1 rad/s²"))):
    e = np.array(e0, float); E = [e.copy()]
    for _ in range(150): e = M @ e; E.append(e.copy())
    E = np.array(E); t = np.arange(len(E)) * 10
    a = ax[j]; a2 = a.twinx()
    a.plot(t, np.degrees(E[:, 0]) * 10, "o-", color="k", ms=3, label="erreur d'angle × 10 (°) : c'est la seule qu'on voit")
    a.plot(t, E[:, 1], "s-", color="#2a78d6", ms=3, label="erreur de vitesse (rad/s)")
    a2.plot(t, E[:, 2], "^-", color="#c0392b", ms=3, label="erreur sur d (rad/s², axe de droite)")
    a.axhline(0, color="0.6", lw=0.8); a.set_xlabel("temps (ms) = pas de 10 ms"); a.grid(alpha=0.3)
    a.set_title(titre, loc="left", fontsize=10.5); a2.spines["right"].set_visible(True)
    h1, l1 = a.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels(); a.legend(h1 + h2, l1 + l2, fontsize=9, loc="upper right")
fig.suptitle("Une erreur de vitesse ou d'accélération fait dériver l'angle prédit ; l'écart d'angle, seul mesuré, la révèle, et les gains (0,70 ; 37,7 ; 72,6) "
             "la corrigent :\nla vitesse en ≈ 50 ms ; d plus lentement (constante ≈ 0,5 s), ce qui est voulu : d représente une cause lente (couple parasite, poussée fausse)", x=0.01, ha="left", fontsize=10.5)
fig.tight_layout(); fig.savefig(os.path.join(DOS, "nmpc-observateur-convergence-v1.png"), dpi=130, bbox_inches="tight"); plt.close(fig)
print("ok")
