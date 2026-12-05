"""Gaz de tenue minimal : départ près du sommet, LQR au gaz G_h, avec ou sans intégrale de biais (15/11/2026)."""
import os, jax, jax.numpy as jnp, numpy as np
import env_jax as E, energie as EN
d = np.load("table_K.npz"); tabG, tabK = jnp.asarray(d["G"]), jnp.asarray(d["K"])
import sys
CAS = sys.argv[1] if len(sys.argv) > 1 else "rando"
AMP0 = np.radians(float(sys.argv[2])) if len(sys.argv) > 2 else 0.14
cfg = E.Config(rando=0.0 if CAS == "nominal" else 1.0, bruit=1.0, init="mix", T_ep=20.0)
N = 2048
for kb in (0.0,):
    EN.K_BIAIS = kb
    for G in (0.08, 0.10, 0.12, 0.15, 0.18, 0.22, 0.26):
        f = lambda v: jnp.full((N,), v, jnp.float32)
        th = EN.Theta(G_p=f(0.45), win=f(np.pi), phi_p=f(np.radians(80)), E_ref=f(1.10), G_idle=f(0.45), G_h=f(G),
                      seuil=f(np.radians(20)), vmax=f(4.0), dE=f(0.0), G_eco=f(G))
        # départ au sommet (±8°, vitesse faible) : on force l'état initial
        key = jax.random.PRNGKey(3)
        s = E.reset(key, N, cfg)
        if CAS == "calibre":   # couple parasite et biais du codeur supposés mesurés et compensés
            pp = dict(s.p); pp["c_par"] = jnp.zeros(N); pp["biais_a"] = jnp.zeros(N); s = s._replace(p=pp)
        a0 = jnp.pi + jax.random.uniform(key, (N,), minval=-AMP0, maxval=AMP0)
        x = (a0, jnp.zeros(N), jnp.zeros(N), jnp.zeros(N), E.t_ss(s.p, f(G), s.p["V0"] - s.p["kV"] * G * G))
        s = s._replace(x=x, am=jnp.round((a0 + s.p["biais_a"]) / E.QA) * E.QA, gz=f(G), hgaz=jnp.full((N, 4), G), u_prec=jnp.stack([f(0.0), f(G)], -1))
        c = EN.EtatLoi(k_lqr=jnp.zeros(N, jnp.int32), lqr=jnp.ones(N, bool), phic=f(0.0), capt=-jnp.ones(N, jnp.int32), biais=f(0.0))
        W02 = float(E.params_nominaux()["w02"])
        def corps(car, k):
            s, c, ok, Pm = car
            c, cmd = EN.loi(c, s, th, W02, tabG, tabK)
            s2, cmd = E.avancer(s, cmd, cfg)
            P_, _, _ = EN.puissance(s.p, s2.x, s2.gz, (s2.x[3] - s.x[3]) / E.TS)
            dd = jnp.abs(E.wrap(s2.x[0] - jnp.pi))
            return (s2, c, ok & (dd < np.radians(10)), Pm + P_ / 2000), None
        (s, c, ok, Pm), _ = jax.jit(lambda s, c: jax.lax.scan(corps, (s, c, jnp.ones(N, bool), jnp.zeros(N)), jnp.arange(2000)))(s, c)
        ok = np.asarray(ok); print(f"{CAS} gaz {G*100:3.0f} % : tenu 20 s (< 10°) {ok.mean()*100:5.1f} %, puissance {np.median(np.asarray(Pm)[ok]) if ok.any() else float('nan'):5.1f} W", flush=True)
