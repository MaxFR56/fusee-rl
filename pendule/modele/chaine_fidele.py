"""Chaîne tête seule (procédures réellement jouées au banc) sur env_fidele, contrôleurs EXACTEMENT comme sur le Pi :
  - « garage2 » : LQR tête seule de tete_seule2 (params_garage2.json : modèle du contrôleur ε 0,03, C_J 0,156) ;
  - « garage »  : ancienne loi (params_garage.json, modèle du contrôleur ε 0,005, C_J 0,2085).
Sorties : durées de tenue (pur), relances/min, part sous gaz, durées des phases coupées (hybride) — à comparer aux journaux."""
import json, os, numpy as np
import chaine2 as C
D = os.path.dirname(os.path.abspath(__file__))
PG2 = json.load(open(os.path.join(D, "params_garage2.json"))); PG = json.load(open(os.path.join(D, "params_garage.json")))
S = (np.radians(0.15), np.radians(0.1))

def ctrl(P):
    """Modèle interne du contrôleur = celui du Pi : ε 0,005 si absent (controleur_tete.py), pas de collage."""
    pc = dict(P["p"]); pc.setdefault("eps", 0.005); pc.update(CS=0.0, vk=0.0, c_h=0.0, nd_m=0.0, p_perime=0.0)
    return pc

PROC = {
    "garage2": dict(loi="lqr", p_ctrl=ctrl(PG2), qd_seul=0.05, lqr_kw=dict(q=(1.0, 0.05, 0, 0), r=0.003, rdu=0.3), seuils=S, t_imp=0.3),
    "garage": dict(loi="garage", p_ctrl=ctrl(PG), garage_g=tuple(PG["garage"]), qd_seul=0.1, seuils=S, t_imp=1.0),
}

def jouer(proc, hyb, n=1024, graine=0, T_seul=None, **kw):
    a = dict(PROC[proc]); a.update(kw)
    a.setdefault("eps", None)
    T_seul = T_seul or (30.0 if hyb else 20.0)
    r, o, t = C.chaine(n=n, graine=graine, T_seul=T_seul, hyb=hyb, seuil_imp=np.radians(0.8), **a)
    if hyb:
        runs = o["runs"] * 0.01; ns = o["n_seg"]
        segs = np.concatenate([runs[i, :max(ns[i] - 1, 0)] for i in range(len(ns))])   # phases coupées terminées par une relance
        r.update(seg_q=np.percentile(segs, [10, 25, 50, 75, 90]).tolist() if len(segs) else [np.nan] * 5,
                 p_long10=float(np.mean(o["max_run"] * 0.01 >= 10.0)), seg_n=int(len(segs)))
    else:
        r.update(t_q=np.percentile(t, [10, 25, 50, 75, 90]).tolist(), p20=float(np.mean(t >= T_seul - 1e-6)))
    return r, o, t

def resume(nom, r, hyb):
    if hyb:
        return "%-26s hyb : %5.1f relances/min, %3.0f %% sous gaz, phases coupées q10/50/90 %.2f/%.2f/%.2f s, P(phase ≥ 10 s) %.2f, tient %.0f %%" % (
            nom, r["imp_par_min"], 100 * r["frac_gaz_apres"], r["seg_q"][0], r["seg_q"][2], r["seg_q"][4], r["p_long10"], 100 * r["tient_30s"])
    return "%-26s pur : tenue q10/25/50/75/90 = %s s, ≥ 20 s %.0f %%" % (nom, " ".join("%.2f" % x for x in r["t_q"]), 100 * r["p20"])

if __name__ == "__main__":
    import sys
    for proc in ("garage", "garage2"):
        for hyb in (False, True):
            r, o, t = jouer(proc, hyb)
            print(resume(proc, r, hyb), flush=True)
