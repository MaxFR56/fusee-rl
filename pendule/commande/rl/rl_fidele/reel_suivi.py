"""[rl_fidele] Suivi réel (15/11) : erreur rms δ − δ_ref (#K) sur [t_b+8, t_b+33] (sinus) ou [t_b+3, fin] (paliers), gaz, puissance F_banc, #H sous gaz."""
import sys, json, numpy as np
import os
PENDULE_RL = os.environ.get("PENDULE_RL", "pendule_RL")   # racine du projet d'origine du banc (journaux bruts, paramètres)
sys.path.insert(0, PENDULE_RL + "/sim_fidele"); import politique_stats as PS
D = PENDULE_RL + "/sim_fidele/donnees/"
ESS = {"suivi_s02": "20261115_115921_suivi_s02", "suivi_s04": "20261115_120031_suivi_s04", "suivi_paliers": "20261115_120141_suivi_paliers",
       "suivi_rob_s04": "20261115_120316_suivi_rob_s04", "k65_s02": "20261115_102949_sinus_rl_02", "k65_s04": "20261115_103048_sinus_rl_04"}
out = {}
for nom, f in ESS.items():
    lignes = open(D + f + ".log").read().splitlines()
    L = [(float(l.split()[0]), l.split()[1].split(",")) for l in lignes if " #L," in l]
    K = {}
    for l in lignes:
        if " #K," in l: K[round(float(l.split()[0]), 2)] = float(l.split()[1].split(",")[1])
    tb = [float(l.split()[0]) for l in lignes if "#BASCULE" in l][0]
    t = np.array([x[0] for x in L]); d = np.array([(float(r[2]) - np.pi + np.pi) % (2 * np.pi) - np.pi for _, r in L])
    g = np.array([float(r[8]) / 1000 for _, r in L]); mode = np.array([r[1] for _, r in L])
    kk = np.array(sorted(K)); kv = np.array([K[k] for k in kk])
    dref = np.interp(t, kk, kv) if len(kk) else np.zeros_like(t)
    fin = t[mode == "fin"][0] if (mode == "fin").any() else t[-1]
    m = (t > tb + 8) & (t < min(tb + 33, fin)) if "paliers" not in nom else (t > tb + 3) & (t < fin)
    H = [float(l.split()[0]) for l in lignes if " #H," in l and l.split()[1].split(",")[1] == "1"]
    hg = sum(1 for h in H if g[np.searchsorted(t, h).clip(0, len(t) - 1)] > 0)
    out[nom] = dict(rms_deg=float(np.degrees(np.sqrt(np.mean((d[m] - dref[m]) ** 2)))), gaz=float(g[m].mean()), P_fb=float(PS.p_moteur_fb(g[m]).mean()),
                    sorties=sum(1 for l in lignes if "#SORTIE" in l and float(l.split()[0]) > tb + 3), duree=float(t[m][-1] - t[m][0]) if m.any() else 0, H_sous_gaz=hg)
    print(nom, {k: round(v, 3) for k, v in out[nom].items()})
json.dump(out, open("resultats_suivi_reel.json", "w"), indent=1)
