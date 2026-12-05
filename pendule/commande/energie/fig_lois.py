"""Trajectoires nominales (prédiction pour le banc) de plusieurs lois : α, gaz, tête, puissance, énergie — 15/11/2026.
Usage : fig_lois.py sortie.png nom=fichier.json … (« banc » = loi actuelle). Sauve aussi resultats/prediction_<nom>.npz."""
import json, sys, jax, jax.numpy as jnp, numpy as np
import env_jax as E, energie as EN
from comparer_util import theta
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d = np.load("table_K.npz"); tabG, tabK = jnp.asarray(d["G"]), jnp.asarray(d["K"])
cfg = E.Config(rando=0.0, bruit=0.0, init="bas", T_ep=30.0)
W02 = float(E.params_nominaux()["w02"])
banc = dict(G_p=0.45, win=180, phi_p=80, E_ref=1.10, G_idle=0.45, G_h=0.55, seuil=20, vmax=4, dE=0.0, G_eco=0.55, t_desc=2.0, v_desc=0.05)
sortie = sys.argv[1]
lois = [(a.split("=")[0], banc if a.split("=")[1] == "banc" else json.load(open(a.split("=")[1]))["params"]) for a in sys.argv[2:]]
fig, ax = plt.subplots(5, 1, figsize=(14, 13), sharex=True)
for nom, pp in lois:
    th = theta(pp, 1); s = E.reset(jax.random.PRNGKey(0), 1, cfg)
    c = EN.EtatLoi(k_lqr=jnp.zeros(1, jnp.int32), lqr=jnp.zeros(1, bool), phic=jnp.zeros(1), capt=-jnp.ones(1, jnp.int32), biais=jnp.zeros(1))
    def corps(car, k):
        s, c, e = car
        c, cmd = EN.loi(c, s, th, W02, tabG, tabK)
        s2, cmd = E.avancer(s, cmd, cfg)
        P_, _, _ = EN.puissance(s.p, s2.x, s2.gz, (s2.x[3] - s.x[3]) / E.TS)
        om1 = jnp.sqrt(jnp.maximum(s.x[4], 0) * s.p["mgr"] / EN.KTH); om2 = jnp.sqrt(jnp.maximum(s2.x[4], 0) * s.p["mgr"] / EN.KTH)
        e = e + P_ * E.TS + 0.5 * EN.J_R * jnp.maximum(om2 ** 2 - om1 ** 2, 0)
        return (s2, c, e), (s2.x[0][0], s2.x[2][0], s2.gz[0], P_[0], e[0], c.lqr[0])
    _, out = jax.jit(lambda s, c: jax.lax.scan(corps, (s, c, jnp.zeros(1)), jnp.arange(3000)))(s, c)
    A, Ph, Gz, Pw, Ec, Lq = [np.asarray(o) for o in out]; T = np.arange(1, 3001) * E.TS
    np.savez(f"resultats/prediction_{nom}.npz", t=T, alpha=A, phi=Ph, gaz=Gz, P=Pw, E=Ec, lqr=Lq, params=json.dumps(pp))
    tb = T[np.argmax(Lq)] if Lq.any() else np.nan
    print(f"{nom:12s} : bascule à {tb:.2f} s, énergie à 30 s {Ec[-1]:.0f} J, puissance finale {Pw[-200:].mean():.1f} W", flush=True)
    l = ax[0].plot(T, np.degrees(A), label=nom)[0]
    ax[1].plot(T, np.degrees(Ph), lw=.7, c=l.get_color()); ax[2].plot(T, Gz * 100, c=l.get_color())
    ax[3].plot(T, Pw, lw=.6, c=l.get_color()); ax[4].plot(T, Ec, c=l.get_color(), label=f"{nom} : {Ec[-1]:.0f} J")
for k in range(-3, 4): ax[0].axhline(180 + 360 * k, ls=":", c="k", lw=.6)
for a, y in zip(ax, ("α (°)", "tête φ (°)", "gaz (%)", "puissance (W)", "énergie cumulée (J)")): a.set_ylabel(y); a.grid()
ax[0].legend(fontsize=8); ax[4].legend(fontsize=8); ax[0].set_ylim(-400, 400); ax[4].set_xlabel("t (s)")
ax[0].set_title("Prédiction nominale (modèle identifié, sans randomisation)")
plt.tight_layout(); plt.savefig(sortie, dpi=70)
