"""Variante : fluage tanh + collage statique (Karnopp, C_S, v_k) ; fenêtres de 4 s. Compare les deux modèles."""
import os, json, numpy as np
os.environ["NT"] = "400"
import jax, jax.numpy as jnp
import bras_id as B
APP = ["tete2_pure", "tete2_hyb", "tete_pure", "tete_hyb"]; VAL = ["tete2_pure2", "tete_pure2"]
SEG, info = B.construire(APP); SEGV, infov = B.construire(VAL)
SEG, SEGV = B.to_j(SEG), B.to_j(SEGV)
r1 = json.load(open("resultats/bras_id.json"))["recale"]
def tab(lst): return {k: jnp.array([d[k] for d in lst], jnp.float32) for k in lst[0]}
def bilan(TH, S):
    x, ss, n = B.evaluer(TH, S)
    return np.degrees(np.sqrt(np.asarray(ss.sum(1) / n.sum(1)))), x, ss, n
res = {}
for nom, centre, ech in (("fluage", dict(r1, CS=0.0, vk=0.0), dict(eta_m=0.1, kap_m=0.5, CJ=0.3, eps=0.4, bJ_m=0.3, nd_c=3.0, CS=0.0, vk=0.0)),
                         ("fluage+collage", dict(r1, CS=0.2, vk=0.003), dict(eta_m=0.1, kap_m=0.5, CJ=0.4, eps=0.6, bJ_m=0.3, nd_c=3.0, CS=0.7, vk=0.8))):
    key = jax.random.PRNGKey(3)
    e, *_ = bilan(tab([centre]), SEG); print(nom, "départ %.4f°" % e[0], flush=True)
    for itn in range(10):
        key, k = jax.random.split(key); ks = jax.random.split(k, len(centre)); lst = {}
        for i, (kk, v) in enumerate(centre.items()):
            if kk == "nd_c": lst[kk] = jnp.clip(v + ech[kk] * jax.random.normal(ks[i], (192,)), 20, 80)
            else: lst[kk] = v * jnp.exp(ech[kk] * jax.random.normal(ks[i], (192,)))
        lst = {kk: vv.at[0].set(centre[kk]) for kk, vv in lst.items()}
        e, *_ = bilan(lst, SEG); i = int(np.nanargmin(e))
        centre = {kk: float(vv[i]) for kk, vv in lst.items()}; ech = {kk: vv * 0.75 for kk, vv in ech.items()}
        print("  it %d : %.4f° %s" % (itn, e[i], {k: round(v, 4) for k, v in centre.items()}), flush=True)
    ea, xa, ssa, na = bilan(tab([centre]), SEG); ev, xv, ssv, nv = bilan(tab([centre]), SEGV)
    per = np.degrees(np.sqrt(np.asarray(ssa[0] / na[0])))
    res[nom] = dict(th=centre, app=float(ea[0]), val=float(ev[0]), long=float(per[20]), seg=per.tolist())
    print("%s : app %.4f° val %.4f° ; segment 31,7 s : %.3f°" % (nom, ea[0], ev[0], per[20]), flush=True)
json.dump(res, open("resultats/bras_id2.json", "w"), indent=1)
