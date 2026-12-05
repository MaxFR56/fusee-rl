import jax.numpy as jnp, numpy as np, energie as EN
def theta(pp, N):
    pp = dict(dict(t_desc=2.0, v_desc=0.05), **pp)
    f = lambda v: jnp.full((N,), v, jnp.float32); r = np.radians
    return EN.Theta(G_p=f(pp["G_p"]), win=f(r(pp["win"])), phi_p=f(r(pp["phi_p"])), E_ref=f(pp["E_ref"]), G_idle=f(pp["G_idle"]), G_h=f(pp["G_h"]),
                    seuil=f(r(pp["seuil"])), vmax=f(pp["vmax"]), dE=f(pp["dE"]), G_eco=f(pp["G_eco"]), t_desc=f(pp["t_desc"]), v_desc=f(pp["v_desc"]))
