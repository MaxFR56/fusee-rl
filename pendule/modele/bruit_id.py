"""Calibre le bruit blanc d'accélération du bras (par sous-pas) : fenêtres réelles de tenue rejouées en synthétique
(modèle recalé + bruit σ, quantification du codeur), ajustées comme les vraies → rms résiduelle comparée au réel."""
import os, json, numpy as np
import jax, jax.numpy as jnp
import bras_id as B, rejeu_lib as R, fenetres_id as F
B.NT = F.NT
noms = ["pf", "pf2", "pf_sure", "b50", "banc50b", "nmpc_tenue", "tete2_hyb", "tete_hyb", "garage2b", "suivi_s02", "pfc"]
segs, info = F.fenetres(noms)
segs = segs[::2]; info = info[::2]
S = B.to_j(R.empiler(segs, F.NT))
th = {k: jnp.float32(v) for k, v in F.TH.items()}
reel = np.array([i["rms"] for i in json.load(open("resultats/fenetres_id.json")) if i["nom"] in noms])
x_fit, _, _ = jax.jit(jax.vmap(lambda s: B.ajuster(th, s)))(S)

@jax.jit
def synth(sig, key):
    def un(seg, x0, k):
        th2 = dict(th)
        nb = jax.random.normal(k, (F.NT * R.NS,)) * sig
        # simulation avec bruit : on réutilise simuler en ajoutant le bruit via d variable → intégration directe
        dl = sim_bruit(th2, seg, x0, nb)
        dq = jnp.round(dl / R.QA) * R.QA
        seg2 = dict(seg); seg2["DC"] = dq[seg["IC"]] - jnp.round(seg["DC"][0] / R.QA) * R.QA * 0 
        x, ss, n = B.ajuster(th2, seg2)
        return jnp.degrees(jnp.sqrt(ss / jnp.maximum(n, 1)))
    ks = jax.random.split(key, S["U"].shape[0])
    return jax.vmap(un)(S, x_fit, ks)

def sim_bruit(th, seg, x0, nb):
    # copie de B.simuler avec un bruit d'accélération par sous-pas
    p = dict(B.PN); p.update(eta=B.PN["eta"] * th["eta_m"], kap=B.PN["kap"] * th["kap_m"], CJ=th["CJ"], eps=th["eps"], bJ=B.PN["bJ"] * th["bJ_m"])
    sv = B.SERVO; NT, NS, H = F.NT, R.NS, R.H
    us = jnp.repeat(seg["U"], NS); nd = jnp.round(th["nd_c"]).astype(jnp.int32)
    idx = jnp.clip(jnp.arange(NT * NS) - nd, 0, NT * NS - 1)
    us = jnp.where(jnp.arange(NT * NS) < nd, seg["PH"][0], us[idx])
    ndg = jnp.round(B.PN["t_d"] / H).astype(jnp.int32) + 1
    g = seg["G"][jnp.clip(jnp.arange(NT * NS) - ndg, 0, NT * NS - 1)]
    tt0 = B.E.t_ss(p, seg["G"][0], p["V0"]); d0, v0, dd = x0
    def corps(c, inp):
        a, v, phi, w, tt = c; cmd, gz, e = inp
        uu = jnp.clip(sv["ws"] ** 2 * (cmd - phi) - sv["g"] * w, -sv["A"], sv["A"])
        ww = jnp.clip(uu - sv["b"] * w, -sv["Ai"], sv["Ai"]) - sv["F"] * jnp.tanh(w / sv["eps"])
        w = w + H * ww; phi = phi + H * w
        tt = tt + (B.E.t_ss(p, gz, p["V0"]) - tt) * (1 - jnp.exp(-H / p["tau_m"]))
        acc = B.E.acc_bras(p, a, v, phi, w, ww, tt) + dd + e
        v = v + H * acc; a = a + H * v
        return (a, v, phi, w, tt), a - jnp.pi
    _, dl = jax.lax.scan(corps, (jnp.pi + d0, v0, seg["PH"][0], 0.0, tt0), (us, g, nb))
    return dl

out = {}
print("réel : rms médiane %.4f° p25 %.4f p75 %.4f p90 %.4f" % (np.median(reel), *np.percentile(reel, [25, 75, 90])))
for sig in (0.0, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2):
    r = np.asarray(synth(jnp.float32(sig), jax.random.PRNGKey(0)))
    out[sig] = [float(np.median(r)), *map(float, np.percentile(r, [25, 75, 90]))]
    print("σ %.2f rad/s² par sous-pas : rms médiane %.4f° p25 %.4f p75 %.4f p90 %.4f" % (sig, *out[sig]), flush=True)
json.dump(dict(reel=[float(np.median(reel)), *map(float, np.percentile(reel, [25, 75, 90]))], synth=out), open("resultats/bruit_id.json", "w"), indent=1)
