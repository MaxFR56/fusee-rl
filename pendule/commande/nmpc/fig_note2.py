#!/usr/bin/env python3
"""Figures complémentaires de la modélisation (20/11/2026) : python fig_note2.py DOSSIER
  lqr-ecretage-v1           : commande du LQR au banc, avant / après écrêtage à ±80°
  nmpc-simulation-montee-v2 : montée des trois lois, θ cumulé, 20 s entières
  nmpc-banc-montee-v3       : montée NMPC au banc, θ cumulé
  nmpc-tir-multiple-v1      : schéma tir simple / tir multiple (trous c_k)
  nmpc-retards-v1           : frise : mesure, calcul, envoi, effet → pourquoi x̂_{k+2|k}
"""
import os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ICI = os.path.dirname(os.path.abspath(__file__))
SORTIE = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ICI, "figures")
COUL = {"nmpc": "#2a78d6", "main": "#eb6834", "rl": "#1baf7a"}
NOM = {"nmpc": "NMPC", "main": "LQR + pompage", "rl": "RL (PPO)"}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3,
                     "font.size": 10})


def sauver(fig, nom):
    fig.savefig(os.path.join(SORTIE, nom), dpi=130, bbox_inches="tight"); plt.close(fig); print(nom)


def lire_log(f):
    L = []
    for l in open(f):
        t, _, r = l.partition(" ")
        if r.startswith("#L,"):
            c = r.strip().split(","); L.append([float(t), c[1]] + [float(x) for x in c[2:]])
    t = np.array([x[0] for x in L]); m = np.array([x[1] for x in L]); A = np.array([x[2:] for x in L])
    return t, m, A


def zones(ax, t, sel, coul="#2a78d6", a=0.10):
    i = np.where(np.diff(sel.astype(int)) != 0)[0] + 1
    b = np.r_[0, i, len(t)]
    for k in range(len(b) - 1):
        if sel[b[k]]:
            for x in ax: x.axvspan(t[b[k]], t[min(b[k + 1], len(t) - 1)], color=coul, alpha=a, lw=0)


def thc(a):
    """θ cumulé (°) : bas = −180, sommet = 0 ou ±360."""
    return np.degrees(np.unwrap(a)) - 180


# ------------------------------------------------------------------------------------------- LQR écrêtage
def fig_lqr():
    t, m, A = lire_log(os.path.join(ICI, "..", "nmpc_pi", "journaux", "20261114_172254_swingup_E110.log"))
    a, v, phi, w, E, u, g = A.T
    th = np.degrees((a - np.pi + np.pi) % (2 * np.pi) - np.pi)
    up = np.r_[0, u[:-1]]
    brut = 5.817 * np.radians(th) + 1.108 * v - 0.057 * up
    lqr = m == "lqr"
    t0, t1 = 33.5, 41.0
    k = (t >= t0) & (t <= t1)
    fig, ax = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True, gridspec_kw=dict(height_ratios=[1, 1.3]))
    zones(ax, t, lqr)
    tt_, yy_ = t[k], th[k].copy(); j_ = np.where(np.abs(np.diff(yy_)) > 180)[0]
    ax[0].plot(np.insert(tt_, j_ + 1, np.nan), np.insert(yy_, j_ + 1, np.nan), "k", lw=1.4); ax[0].axhspan(-20, 20, color="#1baf7a", alpha=0.12, lw=0)
    ax[0].set_ylabel("écart au sommet θ (°)"); ax[0].set_ylim(-185, 185); ax[0].set_yticks(range(-180, 181, 60))
    ax[1].plot(t[k & lqr], np.degrees(brut[k & lqr]), ".", ms=3, color="#c0392b", label="calculée −K z (sans borne)")
    ax[1].plot(t[k], np.degrees(u[k]), color="#2a78d6", lw=1.4, drawstyle="steps-post", label="envoyée au servo (écrêtée)")
    for y in (80, -80): ax[1].axhline(y, color="0.3", ls="--", lw=1)
    ax[1].text(t0 + 0.05, 84, "borne +80°", fontsize=8.5); ax[1].text(t0 + 0.05, -95, "borne −80°", fontsize=8.5)
    ax[1].set_ylim(-200, 200); ax[1].set_ylabel("consigne de tête φ_cmd (°)"); ax[1].set_xlabel("t (s)")
    ax[1].legend(fontsize=9, loc="lower right", framealpha=0.95)
    ax[0].set_title("Banc, 14/11 : pompage puis LQR (fond bleu). À chaque capture, le LQR demande plus de 80° : la commande est coupée",
                    fontsize=10.5, loc="left")
    ax[0].set_xlim(t0, t1)
    sauver(fig, "lqr-ecretage-v1.png")


# ------------------------------------------------------------------------------------------- simulation
def fig_simulation():
    fig, ax = plt.subplots(3, 3, figsize=(14, 8), sharex=True, sharey="row")
    for j, q in enumerate(("main", "nmpc", "rl")):
        o = np.load(os.path.join(ICI, "traces", f"montee_{q}.npz"))["o"]; t = o[:, 0]
        c = thc(o[:, 1])
        for y, lab in ((0, "sommet"), (-360, "sommet"), (360, "sommet"), (-180, "bas"), (180, "bas")):
            ax[0, j].axhline(y, color="0.55" if lab == "sommet" else "0.8", lw=0.9, ls="-" if lab == "sommet" else "--")
        ax[0, j].plot(t, c, color=COUL[q], lw=1.6)
        ax[1, j].plot(t, np.degrees(o[:, 3]), color=COUL[q], lw=1.0)
        ax[2, j].plot(t, 100 * o[:, 6], color=COUL[q], lw=1.0)
        d = np.degrees((o[:, 1] - np.pi + np.pi) % (2 * np.pi) - np.pi)
        i = np.where(np.abs(d) > 10)[0]
        if len(i) and i[-1] + 1 < len(t):
            tm = t[i[-1] + 1]
            for a in ax[:, j]: a.axvline(tm, color="0.3", ls=":", lw=1)
            ax[0, j].text(tm + 0.3, c[i[-1] + 1] + 25, f"posé à {tm:.1f} s", fontsize=9)
        ax[0, j].set_title(NOM[q], color=COUL[q], fontsize=11, fontweight="bold"); ax[2, j].set_xlabel("t (s)")
    ax[0, 0].set_ylabel("θ cumulé (°)\nbas ±180, sommet 0 ou ±360"); ax[0, 0].set_yticks(range(-360, 361, 90))
    ax[1, 0].set_ylabel("tête φ (°)"); ax[2, 0].set_ylabel("gaz (%)"); ax[0, 0].set_xlim(0, 20)
    fig.suptitle("Montée depuis le bas, simulation, tirage 0 (même pendule faussé pour les trois lois), 20 s entières",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout(); sauver(fig, "nmpc-simulation-montee-v2.png")


# ------------------------------------------------------------------------------------------- banc
def fig_banc():
    t, m, A = lire_log(os.path.join(ICI, "..", "banc", "essais", "donnees", "20261115_114752_nmpc_montee.log"))
    a, v, phi, w, E, u, g = A.T
    k = (t >= 19.5) & (t <= 51)
    t, m, a, phi, u, g = t[k], m[k], a[k], phi[k], u[k], g[k]
    c = thc(a)
    fig, ax = plt.subplots(3, 1, figsize=(12, 8.5), sharex=True, gridspec_kw=dict(height_ratios=[1.6, 1, 0.8]))
    zones(ax, t, m == "lqr")
    for y in range(-1080, 1081, 360): ax[0].axhline(y, color="0.55", lw=0.9)
    for y in range(-900, 901, 360): ax[0].axhline(y, color="0.8", lw=0.9, ls="--")
    ax[0].plot(t, c, "k", lw=1.4)
    lo, hi = np.floor(c.min() / 90) * 90, np.ceil(c.max() / 90) * 90
    ax[0].set_ylim(lo - 20, hi + 20); ax[0].set_yticks(np.arange(lo, hi + 1, 180))
    ax[0].set_ylabel("θ cumulé (°)\ntraits pleins = sommet\ntirets = bas")
    ax[1].plot(t, np.degrees(u), color="#2a78d6", lw=1.0, label="consigne φ_cmd")
    ax[1].plot(t, np.degrees(phi), "k", lw=0.9, label="tête réelle φ"); ax[1].set_ylabel("tête (°)")
    ax[1].legend(fontsize=8.5, loc="lower right", ncol=2, framealpha=0.95)
    ax[2].plot(t, g / 10, color="#eb6834", lw=0.9); ax[2].set_ylabel("gaz (%)"); ax[2].set_xlabel("t (s)")
    ax[2].axhline(65, color="0.4", ls="--", lw=0.8)
    ax[0].set_title("NMPC sur le Pi, montée + tenue (15/11). Fond bleu : bras au sommet. Chaque traversée d'un trait plein\n"
                    "sans palier = le bras passe par-dessus le sommet ; posé à 38,7 s, tenu 10 s", fontsize=10.5, loc="left")
    ax[0].set_xlim(19.5, 51)
    sauver(fig, "nmpc-banc-montee-v3.png")


# ------------------------------------------------------------------------------------------- tir multiple
def fig_tir():
    rng = np.random.default_rng(2)
    t = np.linspace(0, 1, 401); ref = 20 * np.exp(-3 * t)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    # tir simple : une simulation de bout en bout ; une petite variation de u0 grandit comme e^{4,78 t}
    ax[0].plot(t, ref, color="#2a78d6", lw=2.2, label="trajectoire simulée avec les commandes du plan")
    ax[0].plot(t, ref + 1.0 * np.sinh(4.78 * t) / 4.78 * 4, color="#c0392b", lw=2,
               label="même plan, $u_0$ légèrement modifié")
    ax[0].plot(0, 20, "ks", ms=8); ax[0].text(0.02, 23, "$x_0=\\hat x$", fontsize=10)
    ax[0].set_title("Tir simple (iLQR) : inconnues = les commandes seules ;\nles états sont recalculés par UNE simulation depuis $x_0$",
                    fontsize=10, loc="left")
    ax[0].text(0.45, 38, "l'écart grandit comme $e^{4{,}78\\,t}$ :\n×120 en bout d'horizon", fontsize=9.5, color="#c0392b")
    ax[0].set_xlabel("t (s)"); ax[0].set_ylabel("θ (°)"); ax[0].legend(fontsize=9, loc="upper right"); ax[0].set_ylim(-8, 60)
    # tir multiple : nœuds x̄_k (inconnues) + un segment simulé depuis chaque nœud ; trous c_k
    tn = np.arange(0, 1.01, 0.1); xn = 20 * np.exp(-3 * tn) + np.r_[0, rng.normal(0, 3.5, len(tn) - 1)]
    for k in range(len(tn) - 1):
        ts = np.linspace(tn[k], tn[k + 1], 30); tau = ts - tn[k]
        pente = (20 * np.exp(-3 * tn[k + 1]) - 20 * np.exp(-3 * tn[k])) / 0.1
        seg = xn[k] + pente * tau + 120 * (xn[k] - 20 * np.exp(-3 * tn[k])) / 20 * tau ** 2 * 3
        ax[1].plot(ts, seg, color="#2a78d6", lw=2.2, label="$F_k(\\bar x_k,\\bar u_k)$ : un intervalle simulé (RK4)" if k == 0 else None)
        ax[1].annotate("", xy=(tn[k + 1], xn[k + 1]), xytext=(tn[k + 1], seg[-1]),
                       arrowprops=dict(arrowstyle="<->", color="#c0392b", lw=1.4, shrinkA=0, shrinkB=0))
        if k == 1: ax[1].text(tn[k + 1] + 0.012, (xn[k + 1] + seg[-1]) / 2, "trou $c_k$", color="#c0392b", fontsize=10)
    ax[1].plot(tn, xn, "ks", ms=7, label="$\\bar x_k$ : états du plan (inconnues)")
    ax[1].set_title("Tir multiple (NMPC) : inconnues = commandes ET états aux nœuds ;\nchaque intervalle est simulé depuis son propre nœud",
                    fontsize=10, loc="left")
    ax[1].set_xlabel("t (s)"); ax[1].legend(fontsize=9, loc="upper right")
    ax[1].text(0.35, 32, "$c_k=F_k(\\bar x_k,\\bar u_k)-\\bar x_{k+1}$\nNewton referme les trous au fil des itérations ;\nà la fin, la trajectoire est continue", fontsize=9.5)
    fig.tight_layout(); sauver(fig, "nmpc-tir-multiple-v1.png")


# ------------------------------------------------------------------------------------------- retards
def fig_retards():
    fig, ax = plt.subplots(figsize=(12, 3.6))
    for k in range(-2, 4):
        ax.axvline(k, color="0.75", lw=0.8)
        ax.text(k, 3.55, f"k{k:+d}" if k else "k", ha="center", fontsize=10, fontweight="bold" if k == 0 else None)
    def bar(y, a, b, c, txt):
        ax.add_patch(plt.Rectangle((a, y - 0.3), b - a, 0.6, color=c, alpha=0.85))
        ax.text((a + b) / 2, y, txt, ha="center", va="center", fontsize=8.5, color="white")
    ax.plot(0, 3, "kv", ms=10); ax.text(0.05, 3, " mesure θ, φ à l'instant k", va="center", fontsize=9)
    bar(2, 0, 1, "#7f8c8d", "calcul de u_k (≤ 10 ms)")
    ax.plot(1, 2, "k>", ms=8); ax.text(1.05, 2.0, " envoi de u_k", va="center", fontsize=9)
    bar(1, 1, 2, "#9b59b6", "≈ 10 ms servo/moteur")
    bar(0, 2, 3.4, "#2a78d6", "u_k agit")
    bar(0, 0, 1, "#e67e22", "u_{k−2} agit"); bar(0, 1, 2, "#d35400", "u_{k−1} agit")
    ax.annotate("", xy=(2, -0.75), xytext=(0, -0.75), arrowprops=dict(arrowstyle="->", lw=1.5))
    ax.text(1, -1.05, "le prédicteur simule ces 20 ms avec u_{k−2} puis u_{k−1} (déjà envoyées) → x̂_{k+2|k}",
            ha="center", fontsize=9)
    ax.set_xlim(-2.3, 3.6); ax.set_ylim(-1.4, 3.9); ax.set_yticks([]); ax.set_xticks([])
    for s in ax.spines.values(): s.set_visible(False)
    ax.grid(False)
    ax.set_title("Pourquoi le NMPC part de x̂_{k+2|k} : la commande décidée à k n'agit qu'à partir de k+2 (pas de 10 ms)",
                 fontsize=10.5, loc="left")
    sauver(fig, "nmpc-retards-v1.png")


if __name__ == "__main__":
    for f in (fig_lqr, fig_simulation, fig_banc, fig_tir, fig_retards):
        f()
