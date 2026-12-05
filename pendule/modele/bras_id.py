"""Identification du bras moteur coupé sur les coupures tête seule (LQR tete2 : tête très excitée ; ancienne loi tete).
Pour chaque jeu global θ (η, κ, C_J, ε, b_J, retard commande→tête nd_c) et chaque segment : état initial (δ0, δ̇0) et
perturbation constante d ajustés par Levenberg-Marquardt (vmap segments × jeux). Critère : rms codeur (°)."""
import os, sys, json, numpy as np
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import jax, jax.numpy as jnp
import env_base as E, rejeu_lib as R, journaux as J, coupures as CP
H, NS = R.H, R.NS
SERVO = json.load(open("resultats/servo_id.json"))["recale"]
PN = {k: float(v) for k, v in E.params_nominaux().items()}
NT = int(os.environ.get('NT', 260))            # ticks max par segment (2,6 s)
AVANT = 0.3         # s avant la coupure

def construire(noms, lim_deg=12.0):
    segs, info = [], []
    for nom in noms:
        P = R.prep(nom)
        for s in CP.segments(nom):
            k0 = int(np.searchsorted(P["tL"], s["tc"] - AVANT))
            k1 = min(int(np.searchsorted(P["tL"], s["tf"])) + 1, k0 + NT, len(P["tL"]) - 1)
            sg = R.segment(P, k0, k1)
            m = np.abs(sg["dC"]) < np.radians(lim_deg)
            # couper après la première sortie
            if (~m).any():
                j = np.argmax(~m); sg["iC"], sg["dC"] = sg["iC"][:j], sg["dC"][:j]
            segs.append(sg); info.append(dict(nom=nom, tc=s["tc"], duree=s["duree"], d_hat=s["d_hat"]))
    return R.empiler(segs, NT), info

def simuler(th, seg, x0):
    """th : dict de paramètres globaux (scalaires) ; seg : U (NT,), G (NT·NS,), PH ; x0 = (δ0, v0, d). Retourne δ (NT·NS,)."""
    p = dict(PN); p.update(eta=PN["eta"] * th["eta_m"], kap=PN["kap"] * th["kap_m"], CJ=th["CJ"], eps=th["eps"], bJ=PN["bJ"] * th["bJ_m"])
    sv = dict(SERVO)
    us = jnp.repeat(seg["U"], NS)
    nd = jnp.round(th["nd_c"]).astype(jnp.int32)
    idx = jnp.clip(jnp.arange(NT * NS) - nd, 0, NT * NS - 1)
    us = jnp.where(jnp.arange(NT * NS) < nd, seg["PH"][0], us[idx])
    ndg = jnp.round(PN["t_d"] / H).astype(jnp.int32) + 1
    g = seg["G"][jnp.clip(jnp.arange(NT * NS) - ndg, 0, NT * NS - 1)]
    tt0 = E.t_ss(p, seg["G"][0], p["V0"])
    d0, v0, dd = x0
    def corps(c, inp):
        a, v, phi, w, tt = c
        cmd, gz = inp
        uu = jnp.clip(sv["ws"] ** 2 * (cmd - phi) - sv["g"] * w, -sv["A"], sv["A"])
        ww = jnp.clip(uu - sv["b"] * w, -sv["Ai"], sv["Ai"]) - sv["F"] * jnp.tanh(w / sv["eps"])
        w = w + H * ww; phi = phi + H * w
        tt = tt + (E.t_ss(p, gz, p["V0"]) - tt) * (1 - jnp.exp(-H / p["tau_m"]))
        acc = E.acc_bras(p, a, v, phi, w, ww, tt) + dd
        J_ = 1 - 2 * p["eta"] * (1 - jnp.cos(phi))
        acc_nf = acc + p["CJ"] * jnp.tanh(v / p["eps"]) / J_          # sans frottement sec
        colle = (jnp.abs(v) < th.get("vk", 0.0)) & (jnp.abs(acc_nf) < th.get("CS", 0.0))   # Karnopp : collage statique
        v = jnp.where(colle, 0.0, v + H * acc); a = a + H * v
        return (a, v, phi, w, tt), a - jnp.pi
    _, dl = jax.lax.scan(corps, (jnp.pi + d0, v0, seg["PH"][0], 0.0, tt0), (us, g))
    return dl

def residus(th, seg, x0):
    dl = simuler(th, seg, x0)
    return (dl[seg["IC"]] - seg["DC"]) * seg["MC"]

def ajuster(th, seg, n_it=12):
    x = jnp.array([seg["DC"][0], 0.0, -PN["w02"] * seg["DC"][0]])
    lam = 1e-3
    sc = jnp.array([1e-3, 1e-2, 1e-2])
    def it(c, _):
        x, lam = c
        r = residus(th, seg, x)
        Jm = jax.jacfwd(lambda y: residus(th, seg, y))(x) * sc[None, :]
        A = Jm.T @ Jm; b = Jm.T @ r
        dx = -jnp.linalg.solve(A + lam * (jnp.diag(jnp.diag(A)) + 1e-12 * jnp.eye(3)), b) * sc
        x2 = x + dx
        ok = jnp.sum(residus(th, seg, x2) ** 2) < jnp.sum(r ** 2)
        return (jnp.where(ok, x2, x), jnp.where(ok, lam * 0.3, lam * 10)), None
    (x, lam), _ = jax.lax.scan(it, (x, lam), None, length=n_it)
    r = residus(th, seg, x)
    return x, jnp.sum(r ** 2), jnp.sum(seg["MC"])

@jax.jit
def evaluer(TH, SEG):
    f = lambda th: jax.vmap(lambda s: ajuster(th, s))(SEG)
    return jax.vmap(f)(TH)

def to_j(dct): return {k: jnp.asarray(v, jnp.int32 if k == "IC" else jnp.float32) for k, v in dct.items()}

if __name__ == "__main__":
    APP = ["tete2_pure", "tete2_hyb", "tete_pure", "tete_hyb"]
    VAL = ["tete2_pure2", "tete_pure2"]
    SEG, info = construire(APP); SEGV, infov = construire(VAL)
    SEG, SEGV = to_j(SEG), to_j(SEGV)
    print("segments : app %d, val %d" % (SEG["U"].shape[0], SEGV["U"].shape[0]), flush=True)
    th0 = dict(eta_m=1.0, kap_m=1.0, CJ=0.156, eps=0.03, bJ_m=1.0, nd_c=39.0)
    def tab(lst): return {k: jnp.array([d[k] for d in lst], jnp.float32) for k in lst[0]}
    def bilan(TH, S):
        x, ss, n = evaluer(TH, S)
        return np.degrees(np.sqrt(np.asarray(ss.sum(1) / n.sum(1)))), x, ss, n
    # 1) nominal (modèle tete_seule2) et variantes de retard
    cand = [dict(th0)] + [dict(th0, nd_c=v) for v in (45.0, 50.0, 55.0)]
    e, *_ = bilan(tab(cand), SEG)
    for c, ee in zip(cand, e): print("  %s → %.4f°" % (c, ee))
    # 2) recherche aléatoire
    key = jax.random.PRNGKey(1)
    centre = dict(th0); ech = dict(eta_m=0.3, kap_m=0.8, CJ=0.5, eps=0.6, bJ_m=0.6, nd_c=8.0)
    hist = []
    for itn in range(10):
        key, k = jax.random.split(key)
        ks = jax.random.split(k, len(centre))
        lst = {}
        for i, (kk, v) in enumerate(centre.items()):
            if kk == "nd_c":
                lst[kk] = jnp.clip(v + ech[kk] * jax.random.normal(ks[i], (256,)), 20, 80)
            else:
                lst[kk] = v * jnp.exp(ech[kk] * jax.random.normal(ks[i], (256,)))
        lst = {kk: vv.at[0].set(centre[kk]) for kk, vv in lst.items()}
        e, *_ = bilan(lst, SEG)
        i = int(np.nanargmin(e))
        centre = {kk: float(vv[i]) for kk, vv in lst.items()}
        ech = {kk: vv * 0.75 for kk, vv in ech.items()}
        hist.append(dict(it=itn, err=float(e[i]), **centre))
        print("it %d : %.4f°  %s" % (itn, e[i], {k: round(v, 4) for k, v in centre.items()}), flush=True)
    res = dict(nominal=th0, recale=centre, hist=hist)
    for nomj, S, inf in (("app", SEG, info), ("val", SEGV, infov)):
        e0, x0, ss0, n0 = bilan(tab([th0]), S); e1, x1, ss1, n1 = bilan(tab([centre]), S)
        res["err_" + nomj] = dict(nominal=float(e0[0]), recale=float(e1[0]))
        per0 = np.degrees(np.sqrt(np.asarray(ss0[0] / n0[0]))); per1 = np.degrees(np.sqrt(np.asarray(ss1[0] / n1[0])))
        res["seg_" + nomj] = [dict(i, rms_nom=float(a), rms_rec=float(b), d_fit=float(xx[2]), v0=float(xx[1]))
                              for i, a, b, xx in zip(inf, per0, per1, np.asarray(x1[0]))]
        print("%s : nominal %.4f° → recalé %.4f°" % (nomj, e0[0], e1[0]))
    json.dump(res, open("resultats/bras_id.json", "w"), indent=1)
