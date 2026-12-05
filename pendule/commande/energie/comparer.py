"""Comparaison sur les mêmes tirages : loi du banc, v3 (impulsions), v4 (énergie totale), v5 (robuste ≥ 97 %),
v6 (robuste, couple parasite et biais calibrés) — 15/11/2026. Scénario « calibré » : c_par = biais = 0."""
import json, jax, jax.numpy as jnp, numpy as np
import env_jax as E, energie as EN
d = np.load("table_K.npz"); tabG, tabK = jnp.asarray(d["G"]), jnp.asarray(d["K"])
N = 1024
v3 = json.load(open("resultats/cmaes_T10.json"))["params"]; v3.update(t_desc=2.0, v_desc=0.05)
v4 = json.load(open("resultats/cmaes_total30s.json"))["params"]
v5 = json.load(open("resultats/cmaes_total30s_robuste.json"))["params"]
v6 = json.load(open("resultats/cmaes_total30s_calibre.json"))["params"]
banc = dict(G_p=0.45, win=180, phi_p=80, E_ref=1.10, G_idle=0.45, G_h=0.55, seuil=20, vmax=4, dE=0.0, G_eco=0.55, t_desc=2.0, v_desc=0.05)
def theta(pp):
    f = lambda v: jnp.full((N,), v, jnp.float32); r = np.radians
    return EN.Theta(G_p=f(pp["G_p"]), win=f(r(pp["win"])), phi_p=f(r(pp["phi_p"])), E_ref=f(pp["E_ref"]), G_idle=f(pp["G_idle"]), G_h=f(pp["G_h"]),
                    seuil=f(r(pp["seuil"])), vmax=f(pp["vmax"]), dE=f(pp["dE"]), G_eco=f(pp["G_eco"]), t_desc=f(pp["t_desc"]), v_desc=f(pp["v_desc"]))
res = {}
LOIS = (("banc", banc), ("v3 impulsions", v3), ("v4 énergie totale", v4), ("v5 robuste", v5), ("v6 calibré", v6))
for rando, nomc, calib in ((1.0, "randomisé ×1", False), (1.5, "randomisé ×1,5", False), (1.0, "calibré", True)):
    cfg = E.Config(rando=rando, bruit=1.0, init="bas", T_ep=30.0)
    p = E.tirer_params(jax.random.fold_in(jax.random.PRNGKey(2024), 99), N, cfg)
    if calib:
        p = dict(p); p["c_par"] = jnp.zeros(N); p["biais_a"] = jnp.zeros(N)
    ev = jax.jit(lambda th, k, p: EN.evaluer(th, k, cfg, T=30.0, tabG=tabG, tabK=tabK, p=p))
    for nom, pp in LOIS:
        r = {k: np.asarray(v) for k, v in ev(theta(pp), jax.random.PRNGKey(2024), p).items()}; ok = r["ok"]
        ligne = dict(reussite=float(ok.mean()), E_total=float(np.mean(r["Etot"][ok])), E_montee=float(np.median(r["E"][ok])),
                     P_tenue=float(np.median(r["P_tenue"][ok])), t_stab=float(np.nanmedian(r["t_stab"])))
        res[f"{nomc} | {nom}"] = ligne
        print(f"{nomc:15s} {nom:18s} : réussite {ligne['reussite']*100:5.1f} %, énergie 30 s {ligne['E_total']:5.0f} J, montée {ligne['E_montee']:4.0f} J, tenue {ligne['P_tenue']:4.1f} W, stabilisé à {ligne['t_stab']:4.1f} s", flush=True)
json.dump(res, open("resultats/comparaison.json", "w"), indent=1)
