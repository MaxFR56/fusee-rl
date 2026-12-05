#!/usr/bin/env python3
"""Tableau comparatif (markdown) à partir de resultats/*.json — NMPC vs loi à la main (vs RL si présent)."""
import os, sys, json, glob
import numpy as np

ICI = os.path.dirname(os.path.abspath(__file__))
NOMS = {"montee": "montée depuis le bas", "tenue": "tenue (départ ±8°)", "poussees": "poussées tête forcée 50-1000 ms",
        "couples": "poussées de couple 0,5-8 N·m", "consignes": "consignes 0/±10/±20/±30°", "retard50": "retard +50 ms",
        "retard80": "retard +80 ms", "retard100": "retard +100 ms", "gaz_seul": "gaz seul (tête 90°, δ = 20°)",
        "gaz35": "gaz ≤ 35 %", "tete30": "tête ≤ ±30°", "wifi": "montée, NMPC déporté (Wi-Fi)", "wifi_couples": "couples, NMPC déporté (Wi-Fi)"}
LOIS = {"main": "à la main", "nmpc": "NMPC", "rl": "RL (PPO)"}


def med(x):
    x = [v for v in x if v is not None]
    return float(np.median(x)) if x else None


def f(x, fmt="{:.1f}"):
    return "—" if x is None else fmt.format(x)


def lignes(suffixe=""):
    out = []
    for sc in NOMS:
        fn = os.path.join(ICI, "resultats", f"{sc}{suffixe}.json")
        if not os.path.exists(fn):
            continue
        R = json.load(open(fn))
        for qui in LOIS:
            rs = [r for r in R if r["qui"] == qui]
            if not rs:
                continue
            ok = [r for r in rs if r["ok"]]
            tm = med([r["t_montee"] for r in ok]) if sc not in ("tenue", "poussees", "couples", "wifi_couples") else None
            ec = med([r["rms_fin"] for r in ok])
            if sc == "consignes":
                ec = med([float(np.mean(r["err_consignes"])) for r in ok if r.get("err_consignes")])
            pm = None
            if sc in ("poussees", "couples", "wifi_couples"):
                pm = med([r["poussee_max"] for r in rs]); pm2 = med([r.get("poussee_max_sans_repomper") for r in rs])
            gz = med([r["gaz_moy"] for r in rs])
            tc = med([r.get("t_calc_med") for r in rs]) if qui != "main" else None
            out.append((NOMS[sc], LOIS[qui], f"{len(ok)}/{len(rs)}", f(tm), f(ec, "{:.2f}"),
                        "—" if pm is None else ((f"{pm2:.0f} / {pm:.0f} ms" if sc == "poussees" else f"{pm2:.1f} / {pm:.1f} N·m") if pm2 is not None else f"{pm}"),
                        f(gz * 100 if gz is not None else None, "{:.0f}"), f(tc * 1e3 if tc else None, "{:.2f}")))
    return out


def markdown(suffixe=""):
    t = ["| scénario | loi | réussite | montée méd. (s) | écart de tenue méd. (° rms) | poussée maxi rattrapée, sans repomper / en tout (méd.) | gaz moyen (%) | calcul méd. (ms) |",
         "|---|---|---:|---:|---:|---:|---:|---:|"]
    for l in lignes(suffixe):
        t.append("| " + " | ".join(l) + " |")
    return "\n".join(t)


if __name__ == "__main__":
    print(markdown(sys.argv[1] if len(sys.argv) > 1 else ""))
