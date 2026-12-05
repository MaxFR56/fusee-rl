"""Trajectoire nominale de la loi économe optimisée vs loi du banc (énergie, gaz, puissance) — 15/11/2026."""
import json, jax, jax.numpy as jnp, numpy as np
import env_jax as E, energie as EN
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d = np.load("table_K.npz"); tabG, tabK = jnp.asarray(d["G"]), jnp.asarray(d["K"])
cfg = E.Config(rando=0.0, bruit=0.0, init="bas", T_ep=30.0)
W02 = float(E.params_nominaux()["w02"])
best = json.load(open("resultats/cmaes_T10.json"))["params"]
def theta(pp):
    f = lambda v: jnp.full((1,), v, jnp.float32); r = np.radians
    return EN.Theta(G_p=f(pp["G_p"]), win=f(r(pp["win"])), phi_p=f(r(pp["phi_p"])), E_ref=f(pp["E_ref"]), G_idle=f(pp["G_idle"]),
                    G_h=f(pp["G_h"]), seuil=f(r(pp["seuil"])), vmax=f(pp["vmax"]), dE=f(pp["dE"]), G_eco=f(pp["G_eco"]))
banc = dict(G_p=0.45, win=180, phi_p=80, E_ref=1.10, G_idle=0.45, G_h=0.55, seuil=20, vmax=4, dE=0.0, G_eco=0.55)
fig, ax = plt.subplots(4, 1, figsize=(14, 11), sharex=True)
for nom, pp, st in (("loi du banc", banc, "--"), ("loi économe optimisée", best, "-")):
    th = theta(pp); s = E.reset(jax.random.PRNGKey(0), 1, cfg)
    c = EN.EtatLoi(k_lqr=jnp.zeros(1, jnp.int32), lqr=jnp.zeros(1, bool), phic=jnp.zeros(1), capt=-jnp.ones(1, jnp.int32), biais=jnp.zeros(1))
    def corps(car, k):
        s, c, e = car
        c, cmd = EN.loi(c, s, th, W02, tabG, tabK)
        s2, cmd = E.avancer(s, cmd, cfg)
        P_, _, _ = EN.puissance(s.p, s2.x, s2.gz, (s2.x[3] - s.x[3]) / E.TS)
        om1 = jnp.sqrt(jnp.maximum(s.x[4], 0) * s.p["mgr"] / EN.KTH); om2 = jnp.sqrt(jnp.maximum(s2.x[4], 0) * s.p["mgr"] / EN.KTH)
        e = e + P_ * E.TS + 0.5 * EN.J_R * jnp.maximum(om2 ** 2 - om1 ** 2, 0)
        return (s2, c, e), (s2.x[0][0], s2.gz[0], P_[0], e[0])
    _, (A, Gz, Pw, Ec) = jax.jit(lambda s, c: jax.lax.scan(corps, (s, c, jnp.zeros(1)), jnp.arange(3000)))(s, c)
    T = np.arange(3000) * E.TS; A = np.degrees(np.asarray(A)); Gz = np.asarray(Gz) * 100; Pw = np.asarray(Pw); Ec = np.asarray(Ec)
    print(nom, f"énergie à 30 s {Ec[-1]:.0f} J")
    ax[0].plot(T, A, st, label=nom); ax[1].plot(T, Gz, st, label=nom); ax[2].plot(T, Pw, st, lw=.8, label=nom); ax[3].plot(T, Ec, st, label=nom)
for k in range(-3, 4): ax[0].axhline(180 + 360 * k, ls=":", c="k", lw=.6)
ax[0].set_ylabel("α (°)"); ax[1].set_ylabel("gaz (%)"); ax[2].set_ylabel("puissance (W)"); ax[3].set_ylabel("énergie cumulée (J)")
for a in ax: a.grid(); a.legend(fontsize=8)
ax[0].set_ylim(-400, 400); ax[3].set_xlabel("t (s)")
plt.tight_layout(); plt.savefig("resultats/eco_vs_banc.png", dpi=70)
print("ok")
