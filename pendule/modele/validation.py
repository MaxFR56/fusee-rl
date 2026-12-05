"""Validation croisée : prédiction (distribution simulée) contre réel, sur les journaux de VALIDATION (et rappel apprentissage),
pour trois modèles : « ancien » (env rl_banc2 / tete_seule2), « v0 » (identification seule), « v1 » (calibré, params_fideles.json).
Usage : python validation.py ancien|v0|v1  → resultats/validation_<modele>.json"""
import os, sys, json
PENDULE_RL = os.environ.get("PENDULE_RL", "pendule_RL")   # racine du projet d'origine du banc (journaux bruts, paramètres)
MOD = sys.argv[1]
D = os.path.dirname(os.path.abspath(__file__))
if MOD == "ancien": os.environ["ENV_FIDELE"] = "0"
elif MOD == "v0": os.environ["PARAMS_FIDELES"] = os.path.join(D, "params_fideles_v0.json")
else: os.environ["PARAMS_FIDELES"] = os.path.join(D, "params_fideles.json")
import numpy as np
import chaine_fidele as CF, politique_stats as PS, env_fidele as E
import abc_calib as A
N = int(os.environ.get("N", 2048))
O = json.load(open(os.path.join(D, "resultats/obs_reelles.json")))
B2 = PENDULE_RL + "/rl_banc2/"
# l'ancien modèle de tete_seule2 (ε 0,03, C_J × 0,75) pour les procédures tête seule ; rl_banc2 tel quel pour les politiques
KW = dict(eps=0.03, mult={"CJ": 0.75}) if MOD == "ancien" else {}

def q(v, qs=(10, 50, 90)):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return np.percentile(v, qs).tolist() if len(v) else [np.nan] * len(qs)

def rang(sim, x):
    """Rang (quantile) de la valeur réelle dans la distribution simulée (0,5 = au centre ; < 0,05 ou > 0,95 = hors intervalle 90 %)."""
    sim = np.asarray(sim, float); sim = sim[np.isfinite(sim)]
    return float((np.sum(sim < x) + 0.5 * np.sum(sim == x)) / max(len(sim), 1))

R = {}
for proc in ("garage2", "garage"):
    r, o, t = CF.jouer(proc, False, n=N, graine=7, **KW)
    R[proc + "_pur"] = dict(sim_q=q(t, (5, 10, 25, 50, 75, 90, 95)), p_ge20=float(np.mean(t >= 19.99)),
                            app=O["app"][proc + "_pur"], val=O["val"][proc + "_pur"],
                            rang_val=[rang(t, x) for x in O["val"][proc + "_pur"]], rang_app=[rang(t, x) for x in O["app"][proc + "_pur"]],
                            ll_val=float(A.kde_log(t, O["val"][proc + "_pur"]).sum()), ll_app=float(A.kde_log(t, O["app"][proc + "_pur"]).sum()))
    # hybride : statistiques par « essai » simulé de même durée que le réel (bootstrap sur les épisodes)
    rh, oh, th = CF.jouer(proc, True, n=N, graine=8, **KW)
    ph, rate, gaz, plong = A.stats_hyb(oh, th, np.arange(N))
    # distribution des relances/min et de la part sous gaz sur des groupes de 2 épisodes (≈ durée d'une moitié d'essai réel)
    G = [A.stats_hyb(oh, th, np.arange(i, i + 2)) for i in range(0, N, 2)]
    rates = np.array([g[1] for g in G]); gazs = np.array([g[2] for g in G])
    R[proc + "_hyb"] = dict(phases_q=q(ph, (10, 25, 50, 75, 90)), p_phase_ge10=float(np.mean(ph >= 10)), rate=rate, gaz=gaz,
                            rate_q=q(rates), gaz_q=q(gazs), app=O["app"][proc + "_hyb"], val=O["val"][proc + "_hyb"],
                            rang_rate_val=rang(rates, O["val"][proc + "_hyb"]["relances_min"]), rang_gaz_val=rang(gazs, O["val"][proc + "_hyb"]["gaz"]),
                            rang_rate_app=rang(rates, O["app"][proc + "_hyb"]["relances_min"]), rang_gaz_app=rang(gazs, O["app"][proc + "_hyb"]["gaz"]),
                            ll_phases_val=float(A.kde_log(ph[ph < 10], [x for x in O["val"][proc + "_hyb"]["phases"] if x < 10]).sum()))
    print(MOD, proc, "fait", flush=True)
for nom, pol, plaf in (("politique_final", "politique_final", 0.65), ("politique_final_sure", "politique_final_sure", 0.65), ("gaz50", "politique_banc_gaz50", 0.5)):
    S, P = PS.simuler(E, B2 + pol + ".npz", n=min(N, 1024), graine=9, plafond=plaf)
    tm = [s.get("t_montee", np.nan) for s in S]; g = [s.get("gaz", np.nan) for s in S]; pk = [s.get("phi_sd", np.nan) for s in S]
    pm = [s.get("P_mot", np.nan) for s in S]; ok = np.mean([("gaz" in s) for s in S])
    obs = O["val"].get(nom, []) + O["app"].get(nom, [])
    R[nom] = dict(t_montee_q=q(tm), gaz_q=q(g), phi_sd_q=q(pk), P_mot_q=q(pm), p_gare=float(np.nanmean(np.array(pk) < 1.0)), tenue=float(ok),
                  reel=[dict(r, rang_gaz=rang(g, r["gaz"]), rang_tm=rang(tm, r["t_montee"]), rang_P=rang(pm, r["P_mot"]), rang_phi=rang(pk, r["phi_sd"]))
                        for r in obs], n_app=len(O["app"].get(nom, [])))
    print(MOD, nom, "fait", flush=True)
json.dump(R, open(os.path.join(D, "resultats/validation_%s.json" % MOD), "w"), indent=1)
