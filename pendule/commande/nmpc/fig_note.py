#!/usr/bin/env python3
"""Figures de la modélisation (commande prédictive) (19/11/2026), en local : python fig_note.py DOSSIER_FIGURES
  nmpc-horizon-glissant-v1 : plans successifs du NMPC contre la trajectoire réalisée (resultats/donnees_note.npz)
  nmpc-iterations-rti-v1   : itérations SQP sur un problème figé, départ à chaud / à froid
  nmpc-simulation-montee-v1: montée, une colonne par loi (traces/montee_*.npz)
  nmpc-banc-montee-v2      : montée au banc (journal du 15/11), modes et âge des plans
  nmpc-reussite-v2         : réussite par scénario (resultats/*.json)
"""
import os, sys, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ICI = os.path.dirname(os.path.abspath(__file__))
SORTIE = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ICI, "figures")
COUL = {"nmpc": "#2a78d6", "main": "#eb6834", "rl": "#1baf7a"}
NOM = {"nmpc": "NMPC", "main": "LQR + pompage", "rl": "RL (PPO)"}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3,
                     "font.size": 10, "savefig.transparent": False})


def wrapd(a):
    return np.degrees((a + np.pi) % (2 * np.pi) - np.pi)


def coupe(t, y, saut=180):
    """NaN aux passages ±180° (pas de trait vertical)."""
    y = np.array(y, float); t = np.array(t, float)
    i = np.where(np.abs(np.diff(y)) > saut)[0]
    return np.insert(t, i + 1, np.nan), np.insert(y, i + 1, np.nan)


def sauver(fig, nom):
    fig.savefig(os.path.join(SORTIE, nom), dpi=130, bbox_inches="tight"); plt.close(fig); print(nom)


# ------------------------------------------------------------------------------------------------ 1. horizon
def fig_horizon():
    d = np.load(os.path.join(ICI, "resultats", "donnees_note.npz"))
    o, tn, tp, X, U, pas = d["o"], d["tn"], d["tp"], d["X"], d["U"], d["pas"]
    t = o[:, 0]
    choix = [1.0, 2.0, 3.0, 4.2]
    cp = ["#9b59b6", "#e67e22", "#16a085", "#c0392b"]
    fig, ax = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True, gridspec_kw=dict(height_ratios=[1.6, 1, 1]))
    pres = pas[:, 4] > 0.5
    for a in ax:
        tb = pas[pres, 0]
        if len(tb): a.axvspan(tb[0], t[-1], color="#2a78d6", alpha=0.07, lw=0)
    ax[0].text(2.3, -340, "poids « loin » (énergie)", fontsize=9, color="0.35", ha="center")
    ax[0].text(5.0, -200, "poids « près » (coût complet)", fontsize=9, color="#2a78d6", ha="center")
    thc = np.degrees(np.unwrap(o[:, 1])) - 180            # θ cumulé : bas = −180°, sommet = 0° (ou −360°)
    ax[0].plot(t, thc, color="k", lw=2.2, label="réalisé (simulateur)")
    ax[1].plot(pas[:, 0], np.degrees(pas[:, 1]), color="k", lw=1.6, drawstyle="steps-post", label="consigne appliquée")
    ax[1].plot(t, np.degrees(o[:, 3]), color="0.55", lw=1.2, label="tête réelle φ")
    ax[2].plot(pas[:, 0], 100 * pas[:, 2], color="k", lw=1.6, drawstyle="steps-post", label="gaz appliqué")
    for c, tc in zip(cp, choix):
        i = int(np.argmin(np.abs(tp - tc))); t0 = tp[i] + 0.02          # le plan part de l'état prédit en k+2
        tt = t0 + tn
        thp = np.degrees(X[i, :, 0]) - 180
        thp += 360 * np.round((np.interp(tt[0], t, thc) - thp[0]) / 360)
        ax[0].plot(tt, thp, "o-", color=c, ms=3.2, lw=1.4, label=f"plan calculé à t = {tp[i]:.2f} s")
        ax[0].plot(tt[0], thp[0], "s", color=c, ms=8, mec="k")
        ax[1].plot(tt[:-1], np.degrees(U[i, :, 0]), "o-", color=c, ms=2.8, lw=1.2, drawstyle="steps-post")
        ax[2].plot(tt, 100 * X[i, :, 5], "o-", color=c, ms=2.8, lw=1.2)
        for a in ax: a.axvline(tp[i], color=c, lw=0.8, ls=":")
    ax[0].axhline(0, color="0.5", lw=0.8)
    ax[0].set_ylabel("θ cumulé (°)\nbas = −180, sommet = 0 ou −360"); ax[0].set_ylim(-385, 25); ax[0].set_yticks(range(-360, 1, 45)); ax[0].axhline(-360, color="0.5", lw=0.8)
    ax[0].axhline(-180, color="0.7", lw=0.8, ls="--")
    ax[1].set_ylabel("tête (°)"); ax[1].set_ylim(-90, 90)
    ax[2].set_ylabel("gaz (%)"); ax[2].set_xlabel("t (s)"); ax[2].set_ylim(-3, 85)
    ax[0].legend(fontsize=8.5, loc="upper right", ncol=2, framealpha=0.95)
    ax[1].legend(fontsize=8.5, loc="lower left", ncol=2, framealpha=0.9); ax[2].legend(fontsize=8.5, loc="lower left", framealpha=0.9)
    ax[0].set_title("Horizon glissant : chaque plan couvre 1 s (10 nœuds de 10 ms puis 30 de 30 ms) ; seul son 1er pas est appliqué",
                    fontsize=10.5, loc="left")
    ax[0].set_xlim(0.5, 6.0)
    sauver(fig, "nmpc-horizon-glissant-v1.png")


# ------------------------------------------------------------------------------------------------ 2. itérations
def fig_iterations():
    d = np.load(os.path.join(ICI, "resultats", "donnees_note.npz"))
    fig, ax = plt.subplots(3, 2, figsize=(11, 8.5), sharex=True)
    for j, (cas, titre) in enumerate((("loin", f"loin du sommet (t = {d['t_exp'][0]:.2f} s, montée)"),
                                       ("pres", f"près du sommet (t = {d['t_exp'][1]:.2f} s, tenue)"))):
        for dep, c, lab in (("chaud", "#2a78d6", "départ à chaud (plan précédent décalé de 10 ms)"),
                            ("froid", "#eb6834", "départ à froid (état constant)")):
            v = d[f"{cas}_{dep}"]; it = np.arange(v.shape[1])
            ax[0, j].plot(it, v[0], "o-", color=c, label=lab)
            ax[1, j].plot(it, np.maximum(v[3], 1e-6), "o-", color=c)
            ax[2, j].plot(it, np.degrees(v[1]), "o-", color=c)
        ax[0, j].set_yscale("log"); ax[1, j].set_yscale("log"); ax[0, j].set_title(titre, fontsize=10.5, loc="left")
        for a in ax[:, j]: a.axvline(1, color="0.4", ls="--", lw=1)
        ax[2, j].set_xlabel("nombre d'itérations SQP sur le même problème")
    ax[0, 1].text(1.2, 1.2, "1 itération = ce que fait\nle temps réel à chaque pas", fontsize=8.5, color="0.3", va="top")
    ax[0, 0].set_ylabel("coût J du plan")
    ax[1, 0].set_ylabel("défaut de continuité\nmax |F(x_k,u_k) − x_{k+1}|")
    ax[2, 0].set_ylabel("1re consigne φ_cmd,0 (°)")
    ax[0, 0].legend(fontsize=8.5, loc="lower left", framealpha=0.95)
    fig.tight_layout(); sauver(fig, "nmpc-iterations-rti-v1.png")


# ------------------------------------------------------------------------------------------------ 3. simulation
def fig_simulation():
    lois = ("main", "nmpc", "rl")
    fig, ax = plt.subplots(3, 3, figsize=(13, 7.5), sharex=True, sharey="row")
    for j, q in enumerate(lois):
        z = np.load(os.path.join(ICI, "traces", f"montee_{q}.npz")); o = z["o"]; t = o[:, 0]
        th = wrapd(o[:, 1] - np.pi)
        ax[0, j].plot(*coupe(t, th), color=COUL[q], lw=1.5); ax[0, j].axhline(0, color="0.5", lw=0.8)
        ax[1, j].plot(t, np.degrees(o[:, 3]), color=COUL[q], lw=1.1)
        ax[2, j].plot(t, 100 * o[:, 6], color=COUL[q], lw=1.1)
        i = np.where(np.abs(th) > 10)[0]
        tm = t[i[-1] + 1] if len(i) and i[-1] + 1 < len(t) else None
        if tm is not None:
            for a in ax[:, j]: a.axvline(tm, color="0.3", ls="--", lw=1)
            ax[0, j].text(tm + 0.2, 150, f"posé à {tm:.1f} s", fontsize=9)
        ax[0, j].set_title(NOM[q], color=COUL[q], fontsize=11, fontweight="bold")
        ax[2, j].set_xlabel("t (s)")
    ax[0, 0].set_ylabel("écart au sommet θ (°)"); ax[0, 0].set_ylim(-185, 185); ax[0, 0].set_yticks(range(-180, 181, 90))
    ax[1, 0].set_ylabel("tête φ (°)"); ax[2, 0].set_ylabel("gaz (%)")
    ax[0, 0].set_xlim(0, 12)
    fig.suptitle("Montée depuis le bas, simulation, tirage 0 (même pendule faussé pour les trois lois)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(); sauver(fig, "nmpc-simulation-montee-v1.png")


# ------------------------------------------------------------------------------------------------ 4. banc
def fig_banc():
    f = os.path.join(ICI, "..", "banc", "essais", "donnees", "20261115_114752_nmpc_montee.log")
    L, N = [], []
    for l in open(f):
        t, _, r = l.partition(" ")
        if r.startswith("#L,"):
            c = r.strip().split(","); L.append([float(t), c[1], float(c[2]), float(c[4]), float(c[7]), float(c[8]) / 10])
        elif r.startswith("#N,"):
            c = r.strip().split(","); N.append([float(t), c[1] == "nmpc", int(c[2]), float(c[4])])
    t = np.array([x[0] for x in L]); mode = np.array([x[1] for x in L])
    a, phi, uc, g = (np.array([x[k] for x in L]) for k in (2, 3, 4, 5))
    Nn = np.array(N, dtype=float)
    th = wrapd(a - np.pi)
    t0, t1 = 19.5, 50.0
    fig, ax = plt.subplots(4, 1, figsize=(12, 10), sharex=True, gridspec_kw=dict(height_ratios=[1.5, 1, 0.8, 0.6]))
    pres = mode == "lqr"
    i = np.where(np.diff(pres.astype(int)) != 0)[0] + 1
    bords = np.r_[0, i, len(t)]
    for k in range(len(bords) - 1):
        if pres[bords[k]]:
            for x in ax: x.axvspan(t[bords[k]], t[min(bords[k + 1], len(t) - 1)], color="#2a78d6", alpha=0.10, lw=0)
    ax[0].plot(*coupe(t, th), color="k", lw=1.2)
    ax[0].axhline(0, color="0.5", lw=0.8); ax[0].axhspan(-20, 20, color="#1baf7a", alpha=0.12, lw=0)
    ax[0].set_ylabel("écart au sommet θ (°)"); ax[0].set_ylim(-185, 185); ax[0].set_yticks(range(-180, 181, 60))
    ax[0].text(t0 + 0.2, 25, "±20° : zone où le bras est dit « au sommet »", fontsize=8.5, color="#117a55")
    ax[1].plot(t, np.degrees(uc), color="#2a78d6", lw=1.0, label="consigne φ_cmd")
    ax[1].plot(t, np.degrees(phi), color="k", lw=0.9, label="tête réelle φ"); ax[1].set_ylabel("tête (°)")
    ax[1].legend(fontsize=8.5, loc="lower right", ncol=2, framealpha=0.9)
    ax[2].plot(t, g, color="#eb6834", lw=0.9); ax[2].set_ylabel("gaz (%)"); ax[2].axhline(65, color="0.4", ls="--", lw=0.8)
    ax[2].text(t0 + 0.2, 67, "plafond du banc 65 %", fontsize=8)
    m = Nn[:, 1] > 0.5
    ax[3].plot(Nn[m, 0], 10 * Nn[m, 2], ".", ms=2, color="#9b59b6", label="âge du plan appliqué (ms)")
    ax[3].plot(Nn[Nn[:, 3] > 0, 0], Nn[Nn[:, 3] > 0, 3], ".", ms=2, color="0.5", label="calcul d'un plan sur le Pi (ms)")
    ax[3].set_ylabel("ms"); ax[3].set_ylim(0, 90); ax[3].legend(fontsize=8.5, loc="upper right", ncol=2, markerscale=5, framealpha=0.9)
    ax[3].set_xlabel("t (s)")
    ax[0].set_xlim(t0, t1)
    ax[0].set_title("NMPC embarqué sur le Pi, montée + tenue (15/11). Fond bleu : bras au sommet (|θ| < 20°, |θ̇| < 4 rad/s) ;\n7 passages au sommet entre 24 et 38 s sans s'y arrêter, puis posé à 38,7 s et tenu 10 s",
                    fontsize=10.5, loc="left")
    fig.tight_layout(); sauver(fig, "nmpc-banc-montee-v2.png")


# ------------------------------------------------------------------------------------------------ 5. réussite
def fig_reussite():
    sys.path.insert(0, ICI); import tableau as T
    scs = [s for s in T.NOMS if os.path.exists(os.path.join(ICI, "resultats", f"{s}.json")) and not s.startswith("wifi")]
    lois = ["main", "nmpc", "rl"]
    fig, ax = plt.subplots(figsize=(10, 7)); h = 0.26
    for j, q in enumerate(lois):
        for i, s in enumerate(scs):
            R = [r for r in json.load(open(os.path.join(ICI, "resultats", f"{s}.json"))) if r["qui"] == q]
            y = i + (j - 1) * h
            if not R:
                ax.text(1, y, "non testé", va="center", fontsize=7.5, color="0.5"); continue
            n = sum(r["ok"] for r in R)
            ax.barh(y, 100 * n / len(R), h * 0.9, color=COUL[q], label=NOM[q] if i == 0 else None)
            ax.text(100 * n / len(R) + 1, y, f"{n}/{len(R)}", va="center", fontsize=8)
    ax.set_yticks(range(len(scs))); ax.set_yticklabels([T.NOMS[s] for s in scs]); ax.invert_yaxis()
    ax.set_xlim(0, 112); ax.set_xlabel("réussite (%)"); ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.08), ncol=3, fontsize=9, frameon=False)
    ax.set_title("Simulation, 20 pendules faussés tirés au hasard (les mêmes pour les trois lois)", fontsize=10.5, loc="left")
    fig.tight_layout(); sauver(fig, "nmpc-reussite-v2.png")


if __name__ == "__main__":
    for f in (fig_horizon, fig_iterations, fig_simulation, fig_banc, fig_reussite):
        f()
