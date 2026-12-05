"""Ligne de base (loi lignes_base.swingup_capture) dans le cadre d'évaluation énergie — contrôle du cadre."""
import jax, jax.numpy as jnp, numpy as np
import env_jax as E, energie as EN, lignes_base as LB
for rando, bruit in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)]:
    cfg = E.Config(rando=rando, bruit=bruit, init="bas", T_ep=40.0)
    N = 512; s = E.reset(jax.random.PRNGKey(1), N, cfg); c = LB.init_loi(N)
    def corps(car, k):
        s, c, hk, ok = car
        c, cmd = LB.swingup_capture(c, s)
        s, cmd = E.avancer(s, cmd, cfg)
        d = jnp.abs(E.wrap(s.x[0] - jnp.pi)); h = (d < np.radians(5)) & c.lqr
        hk = jnp.where(h, hk + 1, 0); ok = ok | (hk >= 500)
        return (s, c, hk, ok), None
    (s, c, hk, ok), _ = jax.jit(lambda s, c: jax.lax.scan(corps, (s, c, jnp.zeros(N, jnp.int32), jnp.zeros(N, bool)), jnp.arange(4000)))(s, c)
    print(f"rando {rando} bruit {bruit} : réussite {float(ok.mean())*100:.1f} %, arrêts sécurité {float(s.arret.mean())*100:.1f} %")
