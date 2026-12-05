#!/usr/bin/env python3
"""Figure nmpc-retards-v2 (20/11/2026) : qui commande pendant les 20 ms du prédicteur, et retard pur vs transitoire."""
import sys, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
SORTIE = sys.argv[1]
plt.rcParams.update({"font.size": 10.5})
fig, (a, b) = plt.subplots(2, 1, figsize=(13, 9), gridspec_kw=dict(height_ratios=[1.25, 1]))
# ---------------- (a) frise
def barre(y, x0, x1, c, t, tc="white"):
    a.add_patch(FancyBboxPatch((x0 + 0.03, y - 0.28), x1 - x0 - 0.06, 0.56, boxstyle="round,pad=0.01", fc=c, ec="none"))
    a.text((x0 + x1) / 2, y, t, ha="center", va="center", color=tc, fontsize=9.5)
for k in range(-2, 5):
    a.axvline(k, color="0.85", lw=0.8, zorder=0)
    a.text(k, 3.75, "k" if k == 0 else f"k{k:+d}", ha="center", fontsize=11, fontweight="bold" if k == 0 else None)
a.plot(0, 3.3, "kv", ms=11); a.text(0.07, 3.3, "mesure θ, φ  →  observateur : x̂ₖ", va="center")
for j, c in zip(range(-2, 1), ["#95a5a6", "#95a5a6", "#2c3e50"]):
    barre(2.4, j, j + 1, c, {-2: "calcul de uₖ₋₂", -1: "calcul de uₖ₋₁", 0: "calcul de uₖ"}[j])
cols = {-3: "#f0b27a", -2: "#e67e22", -1: "#d35400", 0: "#2a78d6"}
for j in range(-3, 1):
    x0 = j + 2
    if x0 + 1 <= -2 or x0 >= 5: continue
    barre(1.3, max(x0, -2), min(x0 + 1, 4.6) if j else 4.6, cols[j], {-3: "uₖ₋₃ agit", -2: "uₖ₋₂ agit", -1: "uₖ₋₁ agit", 0: "uₖ agit (1re commande du nouveau plan)"}[j])
a.annotate("", xy=(2.0, 1.62), xytext=(1.0, 2.1), arrowprops=dict(arrowstyle="->", lw=1.6, color="#2c3e50"))
a.text(1.55, 1.95, "envoi, puis 10 ms\nde retard pur", fontsize=9.5, ha="left")
a.annotate("", xy=(2, 0.35), xytext=(0, 0.35), arrowprops=dict(arrowstyle="<->", lw=1.6, color="#8e44ad"))
a.text(1, 0.05, "prédicteur : modèle exact, commandes DÉJÀ envoyées\nx̂ₖ₊₁|ₖ = F(x̂ₖ, uₖ₋₂)   puis   x̂ₖ₊₂|ₖ = F(x̂ₖ₊₁|ₖ, uₖ₋₁)", ha="center", va="top", color="#6c3483", fontsize=9.5)
a.annotate("", xy=(4.6, 0.35), xytext=(2, 0.35), arrowprops=dict(arrowstyle="->", lw=1.6, color="#2a78d6"))
a.text(3.3, 0.05, "horizon du NMPC (1 s) : départ x₀ = x̂ₖ₊₂|ₖ,\n1re commande = uₖ", ha="center", va="top", color="#1f5fa8", fontsize=9.5)
a.text(-2.25, 2.4, "solveur", ha="right", va="center"); a.text(-2.25, 1.3, "sur le pendule", ha="right", va="center")
a.set_xlim(-2.6, 4.7); a.set_ylim(-0.75, 4.0); a.axis("off")
a.set_title("(a) Pendant les 20 ms entre la mesure et l'effet de uₖ, le pendule exécute uₖ₋₂ puis uₖ₋₁ : connues, car déjà envoyées",
            loc="left", fontsize=11)
# ---------------- (b) retard pur puis transitoire
t = np.linspace(-20, 160, 800); td, tau = 10.0, 32.1
y = np.where(t < td, 0.0, 1 - np.exp(-(t - td) / tau)); y[t < 0] = 0
u = (t >= 0).astype(float)
b.plot(t, u, color="0.35", lw=2, drawstyle="steps-post", label="gaz demandé (échelon envoyé à t = 0)")
b.plot(t, y, color="#2a78d6", lw=2.6, label="poussée T̃₀ (normalisée)")
b.axvspan(0, td, color="#e74c3c", alpha=0.15); b.axvspan(td, 160, color="#2ecc71", alpha=0.08)
b.text(td / 2, 0.55, "retard pur\n10 ms :\nrien ne\nbouge", ha="center", fontsize=9.5, color="#922b21")
b.text(80, 0.35, "transitoire : SIMULÉ dans le modèle f\n(état T̃₀ : τₘ · dT̃₀/dt = T̃₀,ss − T̃₀,  τₘ = 32 ms)", ha="center", color="#1e8449")
b.text(td / 2, 1.08, "→ décalage dans le temps\n(prédicteur)", ha="center", fontsize=9, color="#922b21")
b.set_xlabel("temps après l'envoi (ms)"); b.set_ylabel("niveau"); b.set_ylim(-0.08, 1.25); b.set_xlim(-20, 160)
b.legend(loc="lower right", fontsize=9.5); b.grid(alpha=0.3)
b.set_title("(b) Ce que fait l'actionneur : d'abord un retard pur (aucune dynamique à simuler), puis le transitoire, qui est dans f",
            loc="left", fontsize=11)
for s in ("top", "right"): b.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(SORTIE, dpi=130, bbox_inches="tight"); print(SORTIE)
