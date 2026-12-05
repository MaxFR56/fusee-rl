"""Prédiction nominale (modèle identifié, sans randomisation ni bruit) d'une politique RL npz, au format de fig_lois.py
(resultats/prediction_<nom>.npz) pour reel_vs_prediction.py — 15/11/2026.
Usage : pred_politique.py nom politique.npz gaz_max"""
import sys, json, jax, jax.numpy as jnp, numpy as np
import env_jax as E, energie as EN
nom, chem, gm = sys.argv[1], sys.argv[2], float(sys.argv[3])
z = np.load(chem); n = int(z["n_couches"]); W = [jnp.asarray(z[f"w{i}"]) for i in range(n)]; B = [jnp.asarray(z[f"b{i}"]) for i in range(n)]
def pol(o):
    x = o
    for w, b in zip(W[:-1], B[:-1]): x = jnp.tanh(x @ w + b)
    return x @ W[-1] + B[-1]
cfg = E.Config(rando=0.0, bruit=0.0, init="bas", T_ep=30.0)
s = E.reset(jax.random.PRNGKey(0), 1, cfg)
def corps(car, k):
    s, e = car
    cmd = E.action_vers_commande(pol(E.observer(s)))
    cmd = jnp.stack([cmd[:, 0], jnp.minimum(cmd[:, 1], gm)], -1)
    s2, _ = E.avancer(s, cmd, cfg)
    P_, _, _ = EN.puissance(s.p, s2.x, s2.gz, (s2.x[3] - s.x[3]) / E.TS)
    om1 = jnp.sqrt(jnp.maximum(s.x[4], 0) * s.p["mgr"] / EN.KTH); om2 = jnp.sqrt(jnp.maximum(s2.x[4], 0) * s.p["mgr"] / EN.KTH)
    e = e + P_ * E.TS + 0.5 * EN.J_R * jnp.maximum(om2 ** 2 - om1 ** 2, 0)
    d = jnp.abs(E.wrap(s2.x[0] - jnp.pi))
    return (s2, e), (s2.x[0][0], s2.x[2][0], s2.gz[0], P_[0], e[0], (d < np.radians(20))[0])
_, out = jax.jit(lambda s: jax.lax.scan(corps, (s, jnp.zeros(1)), jnp.arange(3000)))(s)
A, Ph, Gz, Pw, Ec, Lq = [np.asarray(o) for o in out]; T = np.arange(1, 3001) * E.TS
np.savez(f"resultats/prediction_{nom}.npz", t=T, alpha=A, phi=Ph, gaz=Gz, P=Pw, E=Ec, lqr=Lq, params=json.dumps(dict(politique=chem, gaz_max=gm)))
tb = T[np.argmax(Lq)]
print(f"{nom} : |δ| < 20° à {tb:.2f} s, énergie {Ec[np.argmax(Lq)]:.0f} J, puissance finale {Pw[-500:].mean():.1f} W, gaz final {Gz[-500:].mean()*100:.1f} %")
