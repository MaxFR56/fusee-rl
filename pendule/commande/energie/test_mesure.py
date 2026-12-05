"""Contrôle : loi v6 avec couple parasite/biais mesurés (anticipation) vs inconnus vs nuls (15/11/2026)."""
import json, os, jax, jax.numpy as jnp, numpy as np
import env_jax as E, energie as EN
from optimiser import mesurer, tabG, tabK
from comparer_util import theta
N = 1024
cfg = E.Config(rando=1.0, bruit=1.0, init="bas", T_ep=30.0)
ev = jax.jit(lambda th, k, p: EN.evaluer(th, k, cfg, T=30.0, tabG=tabG, tabK=tabK, p=p))
p0 = E.tirer_params(jax.random.fold_in(jax.random.PRNGKey(2024), 99), N, cfg)
for nomf in ("cmaes_total30s_robuste", "cmaes_total30s_calibre"):
    pp = json.load(open(f"resultats/{nomf}.json"))["params"]
    for nom, p in (("inconnus", p0), ("mesurés ±0,01 N·m", mesurer(p0, jax.random.PRNGKey(5)))):
        r = {k: np.asarray(v) for k, v in ev(theta(pp, N), jax.random.PRNGKey(2024), p).items()}; ok = r["ok"]
        print(f"{nomf:24s} {nom:18s} : réussite {ok.mean()*100:5.1f} %, énergie 30 s {np.mean(r['Etot'][ok]):5.0f} J, tenue {np.median(r['P_tenue'][ok]):4.1f} W", flush=True)
