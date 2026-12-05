"""Boucles fermées vectorisées (scan JAX) : environnement + loi de commande sur l'état vrai."""
import jax
import jax.numpy as jnp

from . import env as E
from . import lqr


def boucle_lqr(e0, ctrl, cfg, n_pas, cible=(0.0, 0.0, None), arreter=True):
    """Simule n_pas de commande avec le LQR (état vrai). Renvoie l'état final et les traces (dict de (n_pas, ...))."""
    nd = ctrl['nd']

    def corps(c, _):
        e, attente, fini_avant = c
        u, attente = lqr.loi(ctrl, e.x, attente, cible)
        a = jnp.concatenate([u[0:2] / e.p['cardan_course_cmd'], u[2:4]])
        e2, obs, r, fini, info = E.step(e, a, cfg)
        if arreter:   # figer les épisodes finis
            e2 = jax.tree_util.tree_map(lambda n, o: jnp.where(fini_avant, o, n), e2, e)
        tr = dict(x=e2.x, a=a, r=jnp.where(fini_avant, 0.0, r), fini=fini | fini_avant, succes=info['succes'],
                  bascule=info['bascule'], ecrase=info['ecrase'], incl=info['inclinaison'], vent=info['vent'],
                  sat=jnp.any(jnp.abs(a[0:2]) >= 0.999), obs=obs)
        return (e2, attente, fini | fini_avant), tr

    att0 = jnp.tile(ctrl['eq']['u'][None, 0:2], (max(nd, 1), 1))[:nd] if nd > 0 else jnp.zeros((0, 2))
    (e, _, _), traces = jax.lax.scan(corps, (e0, att0, jnp.zeros((), bool)), None, length=n_pas)
    return e, traces
