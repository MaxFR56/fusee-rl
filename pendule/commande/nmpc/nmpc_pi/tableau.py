"""Tableau NMPC (C, 65 %) / RL banc gaz50 (65 %) / loi à la main → resultats/tableau.md"""
import json, glob, os, sys
import numpy as np
L = ["| scénario | loi | réussite | montée méd. (s) | tenue méd. (° rms) | poussée maxi rattrapée sans repomper / en tout (méd.) | gaz moy. | énergie montée méd. (J) | P tenue méd. (W) | bus prédit violé | échecs QP méd. |", "|" + "---|" * 11]
noms = dict(nmpc="NMPC Pi (c25)", rl="RL banc gaz50", main="à la main", deporte="NMPC déporté")
def md(x, f="%.2f"):
    x = [v for v in x if v is not None and v == v]
    return f % np.median(x) if x else "—"
for sc in sys.argv[1:]:
    fs = [f"resultats/{sc}.json"] + sorted(glob.glob(f"resultats/dep_*_{sc}.json"))
    for fch in fs:
        if not os.path.exists(fch): continue
        R = json.load(open(fch))
        quis = ["nmpc", "rl", "main"] if "dep_" not in fch else ["deporte"]
        for q in quis:
            r = [x for x in R if x["qui"] == q]
            if not r: continue
            ok = [x for x in r if x["ok"]]
            lab = noms[q] + (" (" + fch.split("dep_")[1].split("_")[0] + ")" if "dep_" in fch else "")
            pm = "—"
            if "poussee_max" in r[0]:
                unit = "N·m" if sc == "couples" else "ms"
                pm = f"{md([x.get('poussee_max_sans_repomper') for x in r], '%.4g')} / {md([x.get('poussee_max') for x in r], '%.4g')} {unit}"
            bl = sum(1 for x in r if x.get("bloque"))
            L.append(f"| {sc} | {lab} | {len(ok)}/{len(r)}{' (' + str(bl) + ' bloqués)' if bl else ''} | {md([x['t_montee'] for x in ok])} | {md([x['rms_fin'] for x in ok])} | {pm} | "
                     f"{md([x['gaz_moy'] for x in r])} | {md([x.get('E_montee') for x in ok], '%.0f')} | {md([x.get('P_tenue') for x in ok], '%.1f')} | "
                     f"{sum(1 for x in r if x.get('bus_viol'))}/{len(r)} | {md([x.get('echecs_qp') for x in r], '%.0f')} |")
open("resultats/tableau.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
