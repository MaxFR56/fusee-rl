"""Énergie de la loi actuelle du banc (pompage 45 % ±80°, LQR 55 %) dans le même cadre — référence (15/11/2026)."""
import time
import jax, jax.numpy as jnp, numpy as np
import env_jax as E
import energie as EN

cfg = E.Config(rando=1.0, bruit=1.0, init="bas", T_ep=40.0)
tabG, tabK = EN.table_K(np.linspace(0.10, 0.80, 29))
np.savez("table_K.npz", G=tabG, K=tabK)
N = 512
f = lambda v: jnp.full((N,), v, jnp.float32)
# loi actuelle : pompage permanent (fenêtre = tout le tour), tête ±80°, E_ref 1,10, gaz 45 %, tenue 55 %, idle 45 % (gaz toujours là)
th = EN.Theta(G_p=f(0.45), win=f(np.pi), phi_p=f(np.radians(80)), E_ref=f(1.10), G_idle=f(0.45), G_h=f(0.55),
              seuil=f(np.radians(20)), vmax=f(4.0), dE=f(0.0), G_eco=f(0.55), t_desc=f(2.0), v_desc=f(0.05))
t0 = time.time()
r = jax.jit(lambda th, k: EN.evaluer(th, k, cfg, T=30.0, tabG=jnp.asarray(tabG), tabK=jnp.asarray(tabK)))(th, jax.random.PRNGKey(0))
r = {k: np.asarray(v) for k, v in r.items()}
print(f"({time.time() - t0:.1f} s pour {N} épisodes de 40 s)")
print(f"loi actuelle : réussite {r['ok'].mean() * 100:.1f} %, stabilisée (5 s tenues) à t = {np.nanmedian(r['t_stab']):.2f} s (médiane),"
      f" énergie de montée {np.median(r['E'][r['ok']]):.0f} J, puissance de tenue {np.median(r['P_tenue'][r['ok']]):.1f} W, énergie totale sur 30 s {np.mean(r['Etot'][r['ok']]):.0f} J")
