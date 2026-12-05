"""Tableau « prédit vs réel » (validation croisée) → resultats/tableau_validation.md"""
import json, numpy as np
M = {m: json.load(open("resultats/validation_%s.json" % m)) for m in ("ancien", "v0", "v1")}
O = json.load(open("resultats/obs_reelles.json"))
L = []
def f(x, n=2): return ("%." + str(n) + "f") % x
def iv(q): return "%s [%s-%s]" % (f(q[1]), f(q[0]), f(q[2]))
L.append("| grandeur (essais de VALIDATION sauf mention) | réel | ancien modèle : méd. [p10-p90] | v0 identifié | **v1 calibré** |")
L.append("|---|---|---|---|---|")
for proc, titre in (("garage2_pur", "LQR tête seule (garage2), pur : tenue (s)"), ("garage_pur", "ancienne loi (garage), pur : tenue (s)")):
    reel = O["val"][proc]
    cells = []
    for m in ("ancien", "v0", "v1"):
        r = M[m][proc]; q = r["sim_q"]
        cells.append("%s [%s-%s], ≥ 20 s %.0f %% ; ll %.1f" % (f(q[3]), f(q[1]), f(q[5]), 100 * r["p_ge20"], r["ll_val"]))
    L.append("| %s | %s (méd. %s) | %s |" % (titre, " ".join(f(x) for x in sorted(reel)), f(np.median(reel)), " | ".join(cells)))
    reel = O["app"][proc]
    cells = ["%s ; ll %.1f" % (f(M[m][proc]["sim_q"][3]), M[m][proc]["ll_app"]) for m in ("ancien", "v0", "v1")]
    L.append("| ↳ apprentissage | méd. %s | %s |" % (f(np.median(reel)), " | ".join(cells)))
for proc, titre in (("garage2_hyb", "LQR tête seule, hybride"), ("garage_hyb", "ancienne loi, hybride")):
    v = O["val"][proc]; a = O["app"][proc]
    for cle, nomc, ech in (("rate", "relances/min", 1), ("gaz", "part sous gaz", 100)):
        cells = []
        for m in ("ancien", "v0", "v1"):
            r = M[m][proc]; q = r[cle + "_q"]
            cells.append("%s [%s-%s]" % (f(q[1] * ech, 0), f(q[0] * ech, 0), f(q[2] * ech, 0)))
        rv = v["relances_min"] if cle == "rate" else 100 * v["gaz"]; ra = a["relances_min"] if cle == "rate" else 100 * a["gaz"]
        L.append("| %s : %s | val %s / app %s | %s |" % (titre, nomc, f(rv, 0), f(ra, 0), " | ".join(cells)))
    cells = []
    for m in ("ancien", "v0", "v1"):
        r = M[m][proc]; q = r["phases_q"]
        cells.append("%s [%s-%s], P(≥ 10 s) %.1f %%" % (f(q[2]), f(q[0]), f(q[4]), 100 * r["p_phase_ge10"]))
    ph = v["phases"] + a["phases"]
    L.append("| %s : phases coupées (s) | méd. %s [%s-%s], %d/%d ≥ 10 s | %s |" % (titre, f(np.median(ph)), f(np.percentile(ph, 10)), f(np.percentile(ph, 90)),
             sum(x >= 10 for x in ph), len(ph), " | ".join(cells)))
for nom, titre in (("politique_final", "politique_final (pf/pf2)"), ("politique_final_sure", "politique_final_sure (pf_sure ×2)"), ("gaz50", "politique_banc_gaz50 (banc50/b50 ×6)")):
    reel = M["v1"][nom]["reel"]
    for cle, nomc, ech, n in (("t_montee", "montée (s)", 1, 2), ("gaz", "gaz de tenue (%)", 100, 1), ("P_mot", "puissance moteur en tenue (W)", 1, 2), ("phi_sd", "écart-type de la tête en tenue (°)", 1, 1)):
        cells = []
        for m in ("ancien", "v0", "v1"):
            q = M[m][nom][cle + "_q"]
            cells.append("%s [%s-%s]" % (f(q[1] * ech, n), f(q[0] * ech, n), f(q[2] * ech, n)))
        L.append("| %s : %s | %s | %s |" % (titre, nomc, " ".join(f(r[cle] * ech, n) for r in reel), " | ".join(cells)))
    cells = ["%.0f %%" % (100 * M[m][nom]["p_gare"]) for m in ("ancien", "v0", "v1")]
    L.append("| %s : tête garée en butée (écart-type < 1°) | %d/%d | %s |" % (titre, sum(r["phi_sd"] < 1 for r in reel), len(reel), " | ".join(cells)))
open("resultats/tableau_validation.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
