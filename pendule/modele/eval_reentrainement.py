"""politique_final (rl_banc2) contre politique_fidele_f65 (réentraînée 1,2 G pas dans env_fidele) : montée, tenue, dans env_fidele
et dans l'ancien environnement. Usage : python eval_reentrainement.py fidele|base"""
import os, sys, json
PENDULE_RL = os.environ.get("PENDULE_RL", "pendule_RL")   # racine du projet d'origine du banc (journaux bruts, paramètres)
if sys.argv[1] == "base": os.environ["ENV_FIDELE"] = "0"
import numpy as np, politique_stats as PS, env_fidele as E
P = {"politique_final": PENDULE_RL + "/rl_banc2/politique_final.npz", "politique_fidele_f65": os.path.abspath("rl/politique_fidele_f65.npz")}
out = {}
for nom, ch in P.items():
    S, _ = PS.simuler(E, ch, n=1024, graine=31, plafond=0.65, T=25.0)
    r = PS.resumer(S); r["P_mot_fb"] = np.percentile([s["P_mot_fb"] for s in S if "P_mot_fb" in s], [10, 50, 90]).tolist()
    out[nom] = r
    print("%-6s %-22s tenue %3.0f %% montée %.2f [%.2f-%.2f] s | gaz %.1f [%.1f-%.1f] %% | P (courbe F_banc) %.2f [%.2f-%.2f] W | tête garée %s" % (
        sys.argv[1], nom, 100 * r["tenue_ok"], *r["t_montee"], *(100 * np.array(r["gaz"])), *r["P_mot_fb"],
        "%.0f %%" % (100 * np.mean([s.get("phi_sd", 99) < 1 for s in S if "gaz" in s]))), flush=True)
json.dump(out, open("resultats/reentrainement_%s.json" % sys.argv[1], "w"), indent=1)
