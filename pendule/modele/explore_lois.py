"""Lois tête seule sur env_fidele v1 : contrôleur actuel (garage2) contre lois conçues avec le modèle fidèle → resultats/explore_lois.json"""
import json, numpy as np, chaine_fidele as CF, env_fidele as E
PN = {k: float(v) for k, v in E.params_nominaux().items()}
pc = dict(PN); pc.update(CS=0.0, vk=0.0, c_h=0.0, nd_m=0.0, p_perime=0.0)        # observateur sur le modèle fidèle (sans collage)
S = CF.S
LOIS = {
  "garage2 actuel (Pi)": dict(CF.PROC["garage2"]),
  "LQR reconçu (modèle fidèle)": dict(loi="lqr", p_ctrl=pc, qd_seul=0.05, lqr_kw=dict(q=(1.0, 0.05, 0, 0), r=0.003, rdu=0.3), seuils=S, t_imp=0.3),
  "LQR reconçu, plus doux (r 0,03)": dict(loi="lqr", p_ctrl=pc, qd_seul=0.05, lqr_kw=dict(q=(1.0, 0.05, 0, 0), r=0.03, rdu=1.0), seuils=S, t_imp=0.3),
  "garage (Kn 1, 0,5°/pas), obs. fidèle": dict(loi="garage", p_ctrl=pc, garage_g=(1.0, 0.0, np.radians(0.5)), qd_seul=0.05, seuils=S, t_imp=0.3),
}
for kg in (20, 50, 100):
    for dum in (0.5, 2.0):
        LOIS["gel après %d pas (Kn 1, %.1f°/pas)" % (kg, dum)] = dict(loi="gel", p_ctrl=pc, garage_g=(1.0, 0.0, np.radians(dum), kg), qd_seul=0.05, seuils=S, t_imp=0.3)
out = {}
for nom, kw in LOIS.items():
    CF.PROC["_x"] = kw
    r, o, t = CF.jouer("_x", False, n=4096, graine=21)
    rh, oh, th = CF.jouer("_x", True, n=2048, graine=22)
    out[nom] = dict(pur_q=r["t_q"], p20=r["p20"], p5=float(np.mean(t >= 5)), hyb_rel=rh["imp_par_min"], hyb_gaz=rh["frac_gaz_apres"],
                    hyb_tient=rh["tient_30s"], hyb_plong=rh["p_long10"])
    print("%-40s pur méd %.2f p90 %.2f ≥5 s %3.0f %% ≥20 s %3.0f %% | hyb %5.1f /min %3.0f %% gaz, tient %3.0f %%, phase ≥10 s %3.0f %%" % (
        nom, r["t_q"][2], r["t_q"][4], 100 * out[nom]["p5"], 100 * r["p20"], rh["imp_par_min"], 100 * rh["frac_gaz_apres"], 100 * rh["tient_30s"], 100 * rh["p_long10"]), flush=True)
json.dump(out, open("resultats/explore_lois.json", "w"), indent=1, ensure_ascii=False)
