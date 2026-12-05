"""Ablation : quelle correction du modèle explique l'échec réel du LQR tête seule ? (on remet une à une les valeurs de l'ancien modèle)"""
import json, numpy as np, chaine_fidele as CF, env_base as EB, env_fidele as E
PO = {k: float(v) for k, v in EB.params_nominaux().items()}; PN = {k: float(v) for k, v in E.params_nominaux().items()}
def m(*ks): return {k: PO[k] / PN[k] for k in ks}
SERVO = ("s_ws", "s_g", "s_b", "s_A", "s_Ai", "s_F")
CAS = {"env_fidele v0": {},
       "retard tête ancien (39)": m("s_td"),
       "servo ancien (dynamique + retard)": m("s_td", *SERVO),
       "η ancien": m("eta"),
       "κ ancien": m("kap"),
       "η et κ anciens": m("eta", "kap"),
       "frottement ancien recalé (C_J 0,156, ε 0,03)": {"CJ": 0.156 / PN["CJ"], "eps": 0.03 / PN["eps"]},
       "sans perturbations (OU, hystérésis, bruit)": {"ou_f_s": 0.0, "ou_l_s": 0.0, "c_h": 0.0, "bruit_acc": 0.0},
       "sans collage (C_S 0)": {"CS": 0.0},
       "modèle bras de tete_seule2 (η, κ, b_J, C_J 0,156, ε 0,03), servo neuf": dict(m("eta", "kap", "bJ"), CJ=0.156 / PN["CJ"], eps=0.03 / PN["eps"])}
out = {}
for nom, mult in CAS.items():
    r, o, t = CF.jouer("garage2", False, n=1024, mult=mult)
    rh, oh, th = CF.jouer("garage2", True, n=512, mult=mult)
    out[nom] = dict(pur=r["t_q"], p20=r["p20"], hyb_rel=rh["imp_par_min"], hyb_gaz=rh["frac_gaz_apres"], hyb_seg=rh["seg_q"])
    print("%-46s pur méd %.2f (p90 %.2f) ≥20 s %3.0f %% | hyb %5.1f /min %3.0f %% gaz, phase méd %.2f s" % (
        nom, r["t_q"][2], r["t_q"][4], 100 * r["p20"], rh["imp_par_min"], 100 * rh["frac_gaz_apres"], rh["seg_q"][2]), flush=True)
json.dump(out, open("resultats/ablation.json", "w"), indent=1, ensure_ascii=False)
