"""Ablation inverse : ancien environnement (tete_seule2 : ε 0,03, C_J × 0,75, randomisation rl_banc2) + une nouveauté à la fois."""
import os, sys, json
os.environ["ENV_FIDELE"] = "0"
import numpy as np, chaine_fidele as CF, env_fidele as E
PO = {k: float(v) for k, v in E.params_nominaux().items()}          # ancien nominal
PF = json.load(open("params_fideles.json"))["nominal"]
def nv(*ks): return {k: PF[k] / PO[k] for k in ks}
SERVO = ("s_ws", "s_g", "s_b", "s_A", "s_Ai", "s_F", "s_td")
base = {"CJ": 0.75}
CAS = {"ancien (tete_seule2)": {},
       "+ servo neuf (dynamique + retard 46)": nv(*SERVO),
       "+ mesure φ retardée 4,5 ms": {"+nd_m": 9.0},
       "+ servo neuf + mesure retardée": dict(nv(*SERVO), **{"+nd_m": 9.0}),
       "+ η, κ neufs": nv("eta", "kap"),
       "+ frottement neuf (C_J 0,20, ε 0,095, b_J)": dict(nv("bJ"), CJ=PF["CJ"] / PO["CJ"], **{"+eps": PF["eps"] - 0.03}),
       "+ couple parasite resserré (c_par × 0,25)": {"c_par": 0.25},
       "+ OU + hystérésis": {"+ou_f_s": 0.025, "+ou_l_s": 0.05, "+c_h": 0.085},
       "+ mesures périmées 1 %": {"+p_perime": 0.0095},
       "+ servo/mesure + η κ": dict(nv(*SERVO, "eta", "kap"), **{"+nd_m": 9.0}),
       }
out = {}
for nom, mult in CAS.items():
    mm = dict(base); mm.update({k: v * (0.75 if k == "CJ" else 1.0) if k == "CJ" else v for k, v in mult.items()})
    r, o, t = CF.jouer("garage2", False, n=1024, mult=mm, eps=None if "+eps" in mult else 0.03)
    out[nom] = dict(pur=r["t_q"], p20=r["p20"])
    print("%-44s pur q10/50/90 %.2f/%.2f/%.2f  ≥20 s %3.0f %%" % (nom, r["t_q"][0], r["t_q"][2], r["t_q"][4], 100 * r["p20"]), flush=True)
json.dump(out, open("resultats/ablation_inverse.json", "w"), indent=1, ensure_ascii=False)
