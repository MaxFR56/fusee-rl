"""NMPC du Pi (code C, réglage s10 = celui du banc) en boucle fermée dans env_base (ancien modèle) ou env_fidele.
Mesure les « bascules » au sommet (|δ| < 20°, |α̇| < 4 rad/s, comme la loi du banc) et les « sorties » (|δ| > 30°), comme
les lignes #BASCULE / #SORTIE des journaux nmpc_montee*. Option A : retard de plan (ticks) façon NMPC asynchrone.
Usage : python nmpc_fidele.py base|fidele N [A]  (CPU, un processus par épisode)"""
import os, sys, json
PENDULE_RL = os.environ.get("PENDULE_RL", "pendule_RL")   # racine du projet d'origine du banc (journaux bruts, paramètres)
os.environ["JAX_PLATFORMS"] = "cpu"
import multiprocessing as mp
import numpy as np

def episode(args):
    mode, i, A, T = args
    os.environ["ENV_FIDELE"] = "0" if mode == "base" else "1"
    sys.path.insert(0, PENDULE_RL + "/nmpc_pi")
    import jax, jax.numpy as jnp
    import env_fidele as E, nmpc_c
    cfg = E.Config(rando=1.0, bruit=1.0, gaz_plafond=0.65, init="bas")
    s = E.reset(jax.random.PRNGKey(100 + i), 1, cfg)
    av = jax.jit(lambda s, c: E.avancer(s, c, cfg))
    loi = nmpc_c.NmpcC(PENDULE_RL + "/nmpc_pi/build/s10", retard=A)
    fu = [(0.0, 0.0)] * A
    vp, pp = 0.0, 0.0; kf = E.K_FILTRE
    u_prec = 0.0; n_bas = n_sor = 0; en_haut = False; t_haut = []; d_hist = []; dhat = []
    for k in range(int(T / E.TS)):
        am, va, pm = float(s.am[0]), float(s.va_obs[0]), float(s.pm[0])
        if k > 0: vp += kf * ((pm - pp) / E.TS - vp)
        pp = pm
        u, g = loi(k * E.TS, np.array([am, va, pm, vp]), u_prec)
        fu.append((u, g)); u, g = fu.pop(0)
        u_prec = u
        s, _ = av(s, jnp.array([[u, min(g, 0.65)]], jnp.float32))
        d = float(E.wrap(s.x[0] - np.pi)[0]); v = float(s.x[1][0])
        d_hist.append(d)
        if abs(d) < np.radians(20): dhat.append(float(loi.etat()[-1]))
        if not en_haut and abs(d) < np.radians(20) and abs(v) < 4.0:
            en_haut = True; n_bas += 1; t_b = k
        elif en_haut and abs(d) > np.radians(30):
            en_haut = False; n_sor += 1; t_haut.append((k - t_b) * E.TS)
    dh = np.abs(np.degrees(d_hist))
    ok = bool(dh[-300:].max() < 5)
    return dict(i=i, ok=ok, bascules=n_bas, sorties=n_sor, t_haut=t_haut, dhat_haut=float(np.median(dhat)) if dhat else None)

if __name__ == "__main__":
    mode, N = sys.argv[1], int(sys.argv[2]); A = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    with mp.get_context("spawn").Pool(int(os.environ.get("PROC", 6))) as pool:
        R = pool.map(episode, [(mode, i, A, 25.0) for i in range(N)])
    nb = sum(r["bascules"] for r in R); ns = sum(r["sorties"] for r in R)
    res = dict(mode=mode, A=A, N=N, reussite=float(np.mean([r["ok"] for r in R])), bascules=nb, sorties=ns,
               p_rattrapage=1 - ns / max(nb, 1), episodes=R)
    print("d estimé par le NMPC près du sommet (médianes par épisode) :", np.round([r["dhat_haut"] for r in R if r["dhat_haut"] is not None], 2))
    print("%s A=%d : tenue finale %d/%d, bascules %d, sorties %d → rattrapage réussi %.0f %% des bascules" % (
        mode, A, sum(r["ok"] for r in R), N, nb, ns, 100 * res["p_rattrapage"]))
    json.dump(res, open("resultats/nmpc_%s_A%d.json" % (mode, A), "w"), indent=1)
