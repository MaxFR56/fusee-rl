"""Réseaux de la politique (acteur MLP 2×64 tanh, déployable sur le Pi) et du critique (2×256, entraînement seulement)."""
import jax
import jax.numpy as jnp
import numpy as np


def _couche(key, n_in, n_out, gain):
    w = jax.nn.initializers.orthogonal(gain)(key, (n_in, n_out), jnp.float32)
    return {"w": w, "b": jnp.zeros(n_out)}


def init_reseau(key, obs_dim, act_dim, cache=(64, 64), cache_v=(256, 256), log_std0=-0.5):
    ka, kc = jax.random.split(key)
    tailles = (obs_dim,) + tuple(cache)
    ks = jax.random.split(ka, len(tailles))
    acteur = [_couche(ks[i], tailles[i], tailles[i + 1], np.sqrt(2)) for i in range(len(tailles) - 1)]
    acteur.append(_couche(ks[-1], tailles[-1], act_dim, 0.01))
    tv = (obs_dim,) + tuple(cache_v)
    ks = jax.random.split(kc, len(tv))
    critique = [_couche(ks[i], tv[i], tv[i + 1], np.sqrt(2)) for i in range(len(tv) - 1)]
    critique.append(_couche(ks[-1], tv[-1], 1, 1.0))
    return {"acteur": acteur, "critique": critique, "log_std": jnp.full(act_dim, log_std0)}


def _mlp(couches, x):
    for c in couches[:-1]:
        x = jnp.tanh(x @ c["w"] + c["b"])
    return x @ couches[-1]["w"] + couches[-1]["b"]


def acteur(params, obs):
    return _mlp(params["acteur"], obs)


def critique(params, obs):
    return _mlp(params["critique"], obs)[..., 0]
