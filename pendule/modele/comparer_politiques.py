import os, sys, json, importlib, numpy as np
PENDULE_RL = os.environ.get("PENDULE_RL", "pendule_RL")   # racine du projet d'origine du banc (journaux bruts, paramètres)
mode = sys.argv[1]           # "base" ou "fidele"
os.environ["ENV_FIDELE"] = "0" if mode == "base" else "1"
import politique_stats as PS
E = importlib.import_module("env_fidele")
B2 = PENDULE_RL + "/rl_banc2/"
mult = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
out = {}
for pol in (sys.argv[3].split(",") if len(sys.argv) > 3 else ["politique_final", "politique_final_sure", "politique_banc_gaz50"]):
    S, P = PS.simuler(E, B2 + pol + ".npz", n=512, mult=mult)
    out[pol] = PS.resumer(S)
    r = out[pol]
    print("%-7s %-24s montée méd %.2f s | tenue %3.0f %% : gaz %.3f (%.3f-%.3f) φ sd %.1f° P_mot %.2f W (p10-90 %.2f-%.2f) |δ| %.2f°" % (
        mode, pol, r["t_montee"][1], 100 * r["tenue_ok"], r["gaz"][1], r["gaz"][0], r["gaz"][2], r["phi_sd"][1], r["P_mot"][1], r["P_mot"][0], r["P_mot"][2], r["d_rms"][1]), flush=True)
json.dump(out, open("resultats/politiques_sim_%s%s.json" % (mode, os.environ.get("SUFFIXE", "")), "w"), indent=1)
