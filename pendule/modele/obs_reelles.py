"""Observations réelles pour la calibration (apprentissage) et la validation croisée → resultats/obs_reelles.json"""
import json, numpy as np, journaux as J, coupures as CP, politique_stats as PS

def hyb(nom, i0, i1):
    """Phases coupées [i0, i1) d'un essai hybride + relances/min et part sous gaz sur la même plage de temps."""
    S = CP.segments(nom); d = J.lire(nom); T, ph = d["T"], d["Tph"]
    S = S[i0:i1]
    t0 = S[0]["tc"]; t1 = S[-1]["tf"] if S[-1]["suite"] == "fin" else (S[i1 - i0 - 1]["tf"] if i1 - i0 > 0 else S[-1]["tf"])
    if S[-1]["suite"] == "relance":   # inclure la relance qui suit la dernière phase
        k = np.where((T[:, 0] > S[-1]["tf"]) & (ph != "relance"))[0]; t1 = T[k[0], 0] if len(k) else T[-1, 0]
    m = (T[:, 0] >= t0) & (T[:, 0] <= t1)
    n_rel = sum(1 for s in S if s["suite"] == "relance")
    dur = (t1 - t0)
    return dict(phases=[s["duree"] for s in S], relances_min=60.0 * n_rel / dur, gaz=float(np.mean(ph[m] == "relance")),
                duree=dur, n_long=int(sum(s["duree"] >= 10 for s in S)))

O = dict(
    app=dict(garage2_pur=[s["duree"] for s in CP.segments("tete2_pure")],
             garage_pur=[s["duree"] for s in CP.segments("tete_pure")],
             garage2_hyb=hyb("tete2_hyb", 0, 8), garage_hyb=hyb("tete_hyb", 0, 13),
             politique_final=[PS.reel("pf")], gaz50=[PS.reel("banc50_s2")]),
    val=dict(garage2_pur=[s["duree"] for s in CP.segments("tete2_pure2")],
             garage_pur=[s["duree"] for s in CP.segments("tete_pure2")],
             garage2_hyb=hyb("tete2_hyb", 8, 16), garage_hyb=hyb("tete_hyb", 13, 26),
             politique_final=[PS.reel("pf2")], politique_final_sure=[PS.reel("pf_sure"), PS.reel("pf_sure2")],
             gaz50=[PS.reel(n) for n in ("banc50b", "banc50_s3", "b50", "b50_s2", "b50_s3")]))
json.dump(O, open("resultats/obs_reelles.json", "w"), indent=1)
for g in O:
    for k, v in O[g].items():
        print(g, k, v if not isinstance(v, list) or not isinstance(v[0], dict) else [{kk: round(x, 3) for kk, x in vv.items()} for vv in v])
