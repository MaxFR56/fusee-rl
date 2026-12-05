"""Évolution des performances au banc (réel vs prédit) — 15/11/2026."""
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, numpy as np
# loi, montée réelle (s), montée prédite (s), énergie montée réelle (J), prédite (J), tenue réelle (W), prédite (W)
D = [("loi du banc\n(14-15/11)", 4.38, 4.54, 132, 133, 42.0, 43.8),
     ("économe v5\n(CMA-ES)", 11.02, 11.08, 175, 178, 16.6, 16.1),
     ("RL éco\ngaz ≤ 40 %", 4.63, 4.71, 100, 104, 3.4, 3.0),
     ("RL éco\ngaz ≤ 50 %", 3.12, 3.15, 99, 99, 3.3, 2.8),
     ("rl-banc b50\n(bus modélisé)", 2.95, np.nan, 98, np.nan, 1.9, np.nan)]
n = [d[0] for d in D]; x = np.arange(len(D)); w = 0.38
fig, ax = plt.subplots(1, 4, figsize=(20, 5))
for k, (i, j, t) in enumerate(((1, 2, "temps de montée (s)"), (3, 4, "énergie de montée (J)"), (5, 6, "puissance de tenue (W)"))):
    ax[k].bar(x - w / 2, [d[i] for d in D], w, label="réel"); ax[k].bar(x + w / 2, [d[j] for d in D], w, label="prédit (simulation)")
    ax[k].set_xticks(x, n, fontsize=8); ax[k].set_title(t); ax[k].grid(axis="y"); ax[k].legend(fontsize=8)
e30 = [d[3] + (30 - d[1]) * d[5] for d in D]
ax[3].bar(x, e30, color="C2"); ax[3].set_xticks(x, n, fontsize=8); ax[3].set_title("énergie sur 30 s, réel (J)"); ax[3].grid(axis="y")
for xi, e in zip(x, e30): ax[3].text(xi, e + 15, f"{e:.0f} J", ha="center", fontsize=8)
plt.tight_layout(); plt.savefig("/tmp/evolution.png", dpi=70)
print([round(e) for e in e30])
