"""MPC avec latence de calcul (fusee_rl/latence.py) : décalage du plan selon son âge."""
import jax.numpy as jnp

from fusee_rl.latence import MPCLatence


def test_decalage_du_plan():
    N = 5
    X = jnp.arange(N + 1, dtype=jnp.float32)[:, None] * jnp.ones((1, 16))
    U = jnp.arange(N, dtype=jnp.float32)[:, None] * jnp.ones((1, 4))
    K = jnp.arange(N, dtype=jnp.float32)[:, None, None] * jnp.ones((1, 4, 16))
    Xd, Ud, Kd = MPCLatence._decale(X, U, K, 2)
    assert Xd[:, 0].tolist() == [2, 3, 4, 5, 5, 5]
    assert Ud[:, 0].tolist() == [2, 3, 4, 4, 4]
    assert Kd[:, 0, 0].tolist() == [2, 3, 4, 4, 4]
    X0, U0, _ = MPCLatence._decale(X, U, K, 0)
    assert (X0 == X).all() and (U0 == U).all()
