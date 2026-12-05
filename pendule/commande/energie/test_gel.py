"""Auto-calibration : intégrale de biais active à gaz confortable puis gelée (BIAIS_GEL=1, K_BIAIS) — 15/11/2026."""
import json, sys, jax, numpy as np
import env_jax as E, energie as EN
from optimiser import tabG, tabK
from comparer_util import theta
N = 1024
cfg = E.Config(rando=1.0, bruit=1.0, init="bas", T_ep=30.0)
ev = jax.jit(lambda th, k, p: EN.evaluer(th, k, cfg, T=30.0, tabG=tabG, tabK=tabK, p=p))
p0 = E.tirer_params(jax.random.fold_in(jax.random.PRNGKey(2024), 99), N, cfg)
pp = json.load(open("resultats/cmaes_total30s_calibre.json"))["params"]
for td in (0.3, 2.0, 4.0):
    q = dict(pp, t_desc=td)
    r = {k: np.asarray(v) for k, v in ev(theta(q, N), jax.random.PRNGKey(2024), p0).items()}; ok = r["ok"]
    print(f"K_BIAIS {EN.K_BIAIS} gel {EN.BIAIS_GEL} t_desc {td} : réussite {ok.mean()*100:5.1f} %, énergie 30 s {np.mean(r['Etot'][ok]):5.0f} J, tenue {np.median(r['P_tenue'][ok]):4.1f} W", flush=True)
