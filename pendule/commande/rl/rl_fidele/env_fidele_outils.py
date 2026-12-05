

# ----------------------------------------------------------------------------------------------- [sim_fidele] outils
def appliquer_mult(s, mult, key=None):
    """Modifie les paramètres d'un état après reset : clé « k » → p[k]·v ; « +k » → p[k] + v ; « =k » → v (v scalaire ou (N,)).
    Les états OU sont retirés avec les nouveaux écarts-types (sinon ils garderaient ceux du tirage initial)."""
    p = dict(s.p)
    for k, v in mult.items():
        v = jnp.asarray(v, jnp.float32)
        if k.startswith("+"):
            p[k[1:]] = p[k[1:]] + v
        elif k.startswith("="):
            p[k[1:]] = jnp.broadcast_to(v, p[k[1:]].shape)
        else:
            p[k] = p[k] * v
    key = jax.random.PRNGKey(12345) if key is None else key
    k1, k2 = jax.random.split(key)
    n = s.ou_f.shape[0]
    return s._replace(p=p, ou_f=jax.random.normal(k1, (n,)) * p["ou_f_s"], ou_l=jax.random.normal(k2, (n,)) * p["ou_l_s"])
