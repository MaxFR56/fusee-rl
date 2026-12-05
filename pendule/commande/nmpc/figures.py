#!/usr/bin/env python3
"""Figures du rapport (figures/*.png) à partir de traces/*.npz (tirage 0) et resultats/*.json."""
import os, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ICI = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(ICI, "figures"); os.makedirs(FIG, exist_ok=True)
COUL = {"nmpc": "#2a78d6", "main": "#eb6834", "rl": "#1baf7a"}       # palette catégorielle validée, ordre fixe
NOM = {"nmpc": "NMPC", "main": "loi à la main", "rl": "RL (PPO)"}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
                     "lines.linewidth": 1.6, "font.size": 9})


def trace(sc, qui):
    f = os.path.join(ICI, "traces", f"{sc}_{qui}.npz")
    if not os.path.exists(f): return None
    z = np.load(f); o = z["o"]
    d = np.degrees((o[:, 1] - np.pi + np.pi) % (2 * np.pi) - np.pi)
    return o[:, 0], d, np.degrees(o[:, 3]), o[:, 6] * 100, z["dref"]


def fig_comparaison(sc, titre, lois=("main", "nmpc", "rl"), tmax=None, ylim=None):
    tr = {q: trace(sc, q) for q in lois}; tr = {q: v for q, v in tr.items() if v is not None}
    if not tr: return
    fig, ax = plt.subplots(3, 1, figsize=(9, 6.5), sharex=True)
    for q, (t, d, phi, g, dref) in tr.items():
        ax[0].plot(t, d, color=COUL[q], label=NOM[q]); ax[1].plot(t, phi, color=COUL[q], lw=1); ax[2].plot(t, g, color=COUL[q], lw=1)
    t, d, phi, g, dref = next(iter(tr.values()))
    if np.any(dref != 0): ax[0].plot(t, dref, color="0.45", ls="--", lw=1, label="consigne")
    ax[0].set_ylabel("δ = écart au sommet (°)"); ax[1].set_ylabel("tête φ (°)"); ax[2].set_ylabel("gaz (%)")
    ax[2].set_xlabel("t (s)"); ax[0].legend(loc="upper right", fontsize=8, frameon=False)
    if ylim: ax[0].set_ylim(*ylim)
    if tmax: ax[0].set_xlim(0, tmax)
    ax[0].set_title(titre + " — tirage 0 (même « vrai » pendule pour toutes les lois)", fontsize=10, loc="left")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, f"{sc}.png"), dpi=110); plt.close(fig)


def fig_reussite():
    import tableau as T
    scs = [s for s in T.NOMS if os.path.exists(os.path.join(ICI, "resultats", f"{s}.json"))]
    lois = ["main", "nmpc", "rl"]
    fig, ax = plt.subplots(figsize=(9, 4.2)); w = 0.27
    for j, q in enumerate(lois):
        x, y = [], []
        for i, s in enumerate(scs):
            R = [r for r in json.load(open(os.path.join(ICI, "resultats", f"{s}.json"))) if r["qui"] == q]
            if R: x.append(i + (j - 1) * w); y.append(100 * np.mean([r["ok"] for r in R]))
        ax.bar(x, y, w - 0.03, color=COUL[q], label=NOM[q])
        for xi, yi in zip(x, y):
            if yi == 0: ax.text(xi, 1, "0", ha="center", va="bottom", fontsize=7, color="0.3")
    ax.set_xticks(range(len(scs))); ax.set_xticklabels([T.NOMS[s] for s in scs], rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("réussite (%), 20 tirages")
    ax.text(0.99, -0.02, "absent = non testé (RL : pas de politique « gaz seul » ; Wi-Fi : NMPC seul)", transform=ax.transAxes,
            ha="right", va="top", fontsize=7, color="0.4"); ax.set_ylim(0, 105); ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.12))
    ax.grid(axis="x", visible=False)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "reussite.png"), dpi=110); plt.close(fig)


def fig_temps():
    f = os.path.join(ICI, "resultats", "temps_reel.json")
    if not os.path.exists(f): return
    R = json.load(open(f))
    fig, ax = plt.subplots(figsize=(7, 3.2))
    lab, med, p99 = [], [], []
    for r in R:
        lab.append(f"{r['noeuds']} nœuds, {r['horizon_s']:.2f} s" + (" (RTI découpé : rétroaction)" if r["decoupe_rti"] else ""))
        k = "retroaction_ms" if r["decoupe_rti"] else "total_ms"
        med.append(r[k]["med"]); p99.append(r[k]["p99"])
    y = np.arange(len(lab))
    ax.barh(y + 0.18, med, 0.34, color=COUL["nmpc"], label="médiane")
    ax.barh(y - 0.18, p99, 0.34, color="#86b6ef", label="99e centile")
    ax.axvline(10, color="0.3", ls="--", lw=1); ax.text(10, len(lab) - 0.5, " pas de 10 ms", fontsize=8, va="center")
    ax.set_yticks(y); ax.set_yticklabels(lab, fontsize=8); ax.set_xlabel("temps par décision sur le Ryzen 5 7500F (ms)")
    ax.legend(frameon=False, fontsize=8); ax.grid(axis="y", visible=False)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "temps_calcul.png"), dpi=110); plt.close(fig)


if __name__ == "__main__":
    fig_comparaison("montee", "Montée depuis le bas", tmax=20)
    fig_comparaison("poussees", "Poussées logicielles (tête forcée ±80° de 50 à 1000 ms)", ylim=(-185, 185))
    fig_comparaison("couples", "Poussées de couple (100 ms, 0,5 à 5 N·m)", ylim=(-185, 185))
    fig_comparaison("consignes", "Angles de consigne", ylim=(-45, 45))
    fig_comparaison("retard100", "Retard ajouté de 100 ms")
    fig_comparaison("gaz_seul", "Gaz seul, tête fixée à 90° (tenue visée à δ = 20°)", lois=("main", "nmpc"))
    fig_comparaison("gaz35", "Gaz limité à 35 %")
    fig_comparaison("tete30", "Tête limitée à ±30°")
    fig_comparaison("wifi_couples", "NMPC déporté sur le PC de calcul, Pi en relais (Wi-Fi simulé)", lois=("nmpc",), ylim=(-185, 185))
    fig_reussite(); fig_temps()
    print("figures :", sorted(os.listdir(FIG)))
