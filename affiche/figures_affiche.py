#!/usr/bin/env python3
"""Chiffres cités dans le texte de l'affiche et du site : `chiffres()` est importée par site/construire.py.

Lit uniquement les résultats déjà calculés (aucun calcul d'expérience) :
  experiences/resultats_f/tableau.json        (borne a posteriori, méthodes, décomposition)
  experiences/resultats_g/budget_calcul.json  (MPC embarqué à budget ESP32)
  experiences/resultats_e/temps_inference.json
`chiffres()` écrit aussi affiche/build/chiffres_auto.json (non versionné). Lancé seul, le script trace en plus trois
figures SVG d'étude dans affiche/fig/ (non versionnées).
"""
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ICI = Path(__file__).resolve().parent
DEPOT = ICI.parent
F = json.loads((DEPOT / "experiences/resultats_f/tableau.json").read_text())
G = json.loads((DEPOT / "experiences/resultats_g/budget_calcul.json").read_text())
TI = json.loads((DEPOT / "experiences/resultats_e/temps_inference.json").read_text())
SORTIE = ICI / "fig"
SORTIE.mkdir(exist_ok=True)
(ICI / "build").mkdir(exist_ok=True)

N_EP = 1000
ENCRE = "#1b1f27"
GRIS_TEXTE = "#5b6270"
C = {
    "cascade": "#a3abb6",
    "lqr": "#5b6472",
    "mpc": "#2563a6",
    "amortie": "#e8820c",
    "faisable": "#cfe8d4",
    "faisable_bord": "#2e9e47",
    "indetermine": "#e3e5e9",
    "impossible": "#d63b3b",
    "succes": "#2e9e47",
    "estimation": "#8a5cc6",
    "modele": "#e3b23c",
    "structure": "#1aa0a6",
}

plt.rcParams.update({
    "font.family": "Ubuntu Sans",
    "font.size": 15,
    "axes.titlesize": 15,
    "axes.labelsize": 15,
    "xtick.labelsize": 15,
    "ytick.labelsize": 14,
    "legend.fontsize": 13.5,
    "axes.edgecolor": ENCRE,
    "axes.labelcolor": ENCRE,
    "xtick.color": ENCRE,
    "ytick.color": ENCRE,
    "text.color": ENCRE,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "svg.fonttype": "path",
    "figure.dpi": 100,
    "svg.hashsalt": "fusee-rl",   # identifiants SVG stables : reconstruire ne change pas les fichiers
})


def wilson(p, n=N_EP, z=1.96):
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def pct(x):
    return 100.0 * x


BATT = ["N", "V", "U-etats", "U-vent", "U-modele", "U-capteurs", "U-tout"]
NOMS = {
    "N": "N\nnominal",
    "V": "V\nvu",
    "U-etats": "U-états\nnon vu",
    "U-vent": "U-vent\nnon vu",
    "U-modele": "U-modèle\nnon vu",
    "U-capteurs": "U-capteurs\nnon vu",
    "U-tout": "U-tout\nnon vu",
}

# ---------------------------------------------------------------- Fig. A
def fig_a():
    batt = ["V", "U-etats", "U-modele", "U-vent", "U-capteurs"]
    meth = [("cascade", "PID cascade"), ("lqr", "LQR"),
            ("mpc", "MPC (expert)"), ("amortie48", "politique amortie")]
    coul = [C["cascade"], C["lqr"], C["mpc"], C["amortie"]]
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    W = 0.86
    for i, b in enumerate(batt):
        bo = F["borne"][b]
        fa, im, ind = (pct(bo["faisables"] / N_EP), pct(bo["impossibles"] / N_EP),
                       pct(bo["indetermines"] / N_EP))
        ax.bar(i, fa, W, color=C["faisable"], edgecolor=C["faisable_bord"], linewidth=1.6, zorder=1)
        ax.bar(i, ind, W, bottom=fa, color=C["indetermine"], edgecolor="none", zorder=1)
        ax.bar(i, im, W, bottom=fa + ind, color=C["impossible"], edgecolor="none", zorder=1)
        ax.text(i, fa + 1.2, f"{fa:.0f}", ha="center", va="bottom", fontsize=14,
                color=C["faisable_bord"], zorder=4)
        w = 0.17
        for j, ((k, _), cc) in enumerate(zip(meth, coul)):
            x = i + (j - 1.5) * w
            p = F["methodes"][k][b]["brut"]
            lo, hi = wilson(p)
            ax.bar(x, pct(p), w * 0.92, color=cc, zorder=2)
            ax.errorbar(x, pct(p), yerr=[[pct(p - lo)], [pct(hi - p)]], fmt="none",
                        ecolor=ENCRE, elinewidth=1.1, capsize=2.2, zorder=3)
    ax.set_xticks(range(len(batt)))
    ax.set_xticklabels([NOMS[b] for b in batt])
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("succès (% des 1 000)")
    ax.grid(axis="y", color="#e6e8ec", zorder=0)
    ax.set_axisbelow(True)
    h = [Patch(color=cc, label=lab) for (_, lab), cc in zip(meth, coul)]
    h2 = [Patch(facecolor=C["faisable"], edgecolor=C["faisable_bord"], label="possible (prouvé)"),
          Patch(color=C["indetermine"], label="indéterminé"),
          Patch(color=C["impossible"], label="impossible (prouvé)")]
    l1 = ax.legend(handles=h, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.265), frameon=False,
                   columnspacing=1.0, handlelength=1.1)
    ax.add_artist(l1)
    ax.legend(handles=h2, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.375), frameon=False,
              columnspacing=1.0, handlelength=1.1)
    fig.tight_layout()
    fig.savefig(SORTIE / "fig_a_possible_atteint.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


# ---------------------------------------------------------------- Fig. B
def succ_g(cle):
    r = G["resultats"][cle]["succes"]
    return r[0], r[1], r[2]


def succ_f(meth, b):
    p = F["methodes"][meth][b]["brut"]
    lo, hi = wilson(p)
    return p, lo, hi


def fig_b():
    batt = ["V", "U-modele"]
    var = [
        ("MPC idéal\n(non embarq.)", lambda b: succ_f("mpc", b), "#b9cde6"),
        ("MPC complet\nretard 320 ms est.", lambda b: succ_g(f"{b}__mpc_lat320_c"), "#7f9fc9"),
        ("MPC 2 it.\nretard 120 ms est.", lambda b: succ_g(f"{b}__mpc_it2_lat120_c"), "#3f74b4"),
        ("MPC réduit\n40 ms estimées", lambda b: succ_g(f"{b}__mpc_reduit_lat40_c"), "#173f73"),
        ("politique\n0,17 ms est.", lambda b: succ_f("amortie48", b), C["amortie"]),
    ]
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    w = 0.165
    for i, b in enumerate(batt):
        for j, (lab, f, cc) in enumerate(var):
            p, lo, hi = f(b)
            x = i + (j - 2) * w
            ax.bar(x, pct(p), w * 0.92, color=cc, label=lab if i == 0 else None, zorder=2)
            ax.errorbar(x, pct(p), yerr=[[pct(p - lo)], [pct(hi - p)]], fmt="none", ecolor=ENCRE,
                        elinewidth=1.1, capsize=2.5, zorder=3)
            ax.text(x, pct(hi) + 1.2, f"{pct(p):.0f}", ha="center", va="bottom", fontsize=12.5)
    ax.set_xticks(range(len(batt)))
    ax.set_xticklabels(["V (vu)", "U-modèle (non vu)"])
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylabel("succès (%, IC 95 %)")
    ax.grid(axis="y", color="#e6e8ec", zorder=0)
    ax.set_axisbelow(True)
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.46, -0.16), frameon=False,
              columnspacing=0.6, handlelength=0.9, handletextpad=0.4, fontsize=12)
    fig.tight_layout()
    fig.savefig(SORTIE / "fig_b_budget.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


# ---------------------------------------------------------------- Fig. C
def fig_c():
    batt = ["V", "U-etats", "U-modele", "U-vent", "U-capteurs"]
    parts = [("succes", "succès", C["succes"]),
             ("estimation", "raté : état exact inconnu (capteurs)", C["estimation"]),
             ("modele", "raté : modèle, perturbation inconnus", C["modele"]),
             ("structure", "raté : rafales futures, structure", C["structure"]),
             ("indetermine", "indéterminé", C["indetermine"]),
             ("impossible", "impossible (physique)", C["impossible"])]
    fig, ax = plt.subplots(figsize=(7.6, 4.9))
    for i, b in enumerate(batt):
        d = F["decomposition"][f"{b}__mpc"]
        g = 0.0
        y = len(batt) - 1 - i
        for k, lab, cc in parts:
            v = pct(d[k])
            ax.barh(y, v, 0.72, left=g, color=cc, label=lab if i == 0 else None, edgecolor="white",
                    linewidth=0.8)
            if v >= 6:
                ax.text(g + v / 2, y, fr(v, 0), ha="center", va="center", fontsize=13.5,
                        color="white" if k not in ("indetermine", "modele") else ENCRE)
            g += v
    ax.set_yticks(range(len(batt)))
    ax.set_yticklabels([NOMS[b].replace("\n", " ") for b in reversed(batt)])
    ax.set_xlim(0, 100)
    ax.set_xlabel("% des 1 000 épisodes (MPC iLQR)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.42, -0.25), frameon=False,
              columnspacing=1.0, handlelength=1.2, fontsize=12.5)
    fig.tight_layout()
    fig.savefig(SORTIE / "fig_c_decomposition.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


# ---------------------------------------------------------------- chiffres
def fr(x, nd=1):
    """Arrondi commercial (44,5 -> 45) et virgule décimale."""
    from decimal import Decimal, ROUND_HALF_UP
    q = Decimal(1).scaleb(-nd)
    s = str(Decimal(repr(x)).quantize(q, rounding=ROUND_HALF_UP))
    return s.replace(".", ",")


def p_fr(p):
    """« 0,13 » ou « &lt; 10^-21 » (puissance de dix au-dessus)."""
    if p >= 0.001:
        return "= " + fr(p, 2 if p >= 0.01 else 3)
    e = math.floor(math.log10(p)) + 1
    return f"&lt; 10<sup>{e}</sup>".replace("-", "−")


def chiffres():
    m = F["methodes"]
    ch = {}
    ch["V_possible"] = fr(pct(F["borne"]["V"]["faisables"] / N_EP), 0)
    ch["V_meilleur"] = fr(pct(m["mpc_refcmaes"]["V"]["brut"]))
    ch["V_mpc"] = fr(pct(m["mpc"]["V"]["brut"]))
    ch["V_amortie"] = fr(pct(m["amortie48"]["V"]["brut"]))
    ch["V_amortie_court"] = fr(pct(m["amortie48"]["V"]["brut"]), 0)
    ch["V_cascade"] = fr(pct(m["cascade"]["V"]["brut"]))
    ch["V_lqr"] = fr(pct(m["lqr"]["V"]["brut"]))
    ch["V_pid_cmaes"] = fr(pct(m["cascade_cmaes_gains_ref"]["V"]["brut"]))
    ch["Ue_pid_cmaes"] = fr(pct(m["cascade_cmaes_gains_ref"]["U-etats"]["brut"]))
    ch["Ue_mpc"] = fr(pct(m["mpc"]["U-etats"]["brut"]))
    ch["Um_amortie"] = fr(pct(m["amortie48"]["U-modele"]["brut"]))
    ch["Um_mpc"] = fr(pct(m["mpc"]["U-modele"]["brut"]))
    ch["Um_lqr"] = fr(pct(m["lqr"]["U-modele"]["brut"]))
    ecarts = []
    for b in ["V", "U-etats", "U-modele"]:
        for base in ["cascade", "lqr"]:
            ecarts.append(pct(m["amortie48"][b]["brut"] - m[base][b]["brut"]))
    ch["ecart_min"] = fr(min(ecarts), 0)
    ch["ecart_max"] = fr(max(ecarts), 0)
    ch["Ue_impossible"] = fr(pct(F["borne"]["U-etats"]["impossibles"] / N_EP))
    ch["Uv_possible"] = fr(pct(F["borne"]["U-vent"]["faisables"] / N_EP), 0)
    ch["Uv_mpc"] = fr(pct(m["mpc"]["U-vent"]["brut"]), 0)
    d = F["decomposition"]
    ch["Uv_anticipation"] = fr(pct(d["U-vent__mpc"]["structure"]), 0)
    ch["Um_modele"] = fr(pct(d["U-modele__mpc"]["modele"]), 0)
    ch["Uc_estimation"] = fr(pct(d["U-capteurs__mpc"]["estimation"]), 0)
    ch["Uc_mpc"] = fr(pct(m["mpc"]["U-capteurs"]["brut"]), 0)
    # MPC avec état vrai sur U-capteurs = succès + part « estimation »
    ch["Uc_etat_vrai"] = fr(pct(d["U-capteurs__mpc"]["succes"] + d["U-capteurs__mpc"]["estimation"]), 0)
    # budget
    r40 = G["resultats"]["V__mpc_reduit_lat40_c"]["succes"][0]
    r320 = G["resultats"]["V__mpc_lat320_c"]["succes"][0]
    ch["V_mpc40"] = fr(pct(r40))
    ch["V_mpc320"] = fr(pct(r320))
    mc = G["mcnemar"]
    ch["p_40"] = p_fr(mc["V__amortie48_vs_mpc_reduit_lat40_c"]["p"])
    ch["p_320"] = p_fr(mc["V__amortie48_vs_mpc_lat320_c"]["p"])
    ch["V_mpc_N7"] = fr(pct(G["resultats"]["V__mpc_N7_it1_lat40_c"]["succes"][0]), 0)
    a48 = TI["politiques"]["amortie48"]
    ch["ms_politique"] = fr(a48["esp32_decision_ms"], 2)
    ch["ms_mpc"] = fr(G["budget"]["flop_par_resolution"]["N20_it6"]["esp32_ms"], 0)
    ch["n_param"] = f"{a48['n_parametres']:,}".replace(",", " ")
    ch["rapport_flop"] = fr(G["budget"]["flop_par_resolution"]["N20_it6"]["flop"] / a48["decision_100Hz_flop_xla"], 0)
    (ICI / "build" / "chiffres_auto.json").write_text(json.dumps(ch, ensure_ascii=False, indent=1))
    return ch


if __name__ == "__main__":
    fig_a()
    fig_b()
    fig_c()
    ch = chiffres()
    print(json.dumps(ch, ensure_ascii=False, indent=1))
