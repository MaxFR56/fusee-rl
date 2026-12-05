"""Robustesse hors de la plage d'entraînement : plages de randomisation × 1,5 et × 2 (montée, 4096 tirages, mêmes tirages
pour les deux lois). Sortie : resultats/hors_distribution.json"""
import json, pickle, sys
import evaluation as V, lignes_base as L
pa = pickle.load(open(sys.argv[1], "rb"))
ctrls = {"ligne de base": (L.init_loi, L.swingup_capture), "PPO": V.ctrl_politique({"acteur": pa["acteur"]})}
res = {}
for s in (1.0, 1.5, 2.0):
    for nom, c in ctrls.items():
        r, _ = V.scen_montee(c, n=4096, rando=s, bruit=s)
        res[f"{nom} x{s}"] = r
        print(f"plages ×{s}  {nom:14s} réussite {100*r['reussite']:5.1f} %  montée méd. {r['t_montee_med']}  tenue {r['ecart_tenue_rms_deg']}", flush=True)
json.dump(res, open("resultats/hors_distribution.json", "w"), indent=1, ensure_ascii=False)
