"""Vérifie que politique_numpy.py (déploiement Pi) reproduit la politique JAX : même environnement (1 tirage randomisé,
départ en bas, 20 s), la loi numpy décide à chaque pas à partir des mesures, comme sur le banc.
Usage : python verifier_numpy.py politique.npz params.pkl"""
import sys, pickle
import numpy as np
import jax
import jax.numpy as jnp
import env_jax as E, reseau as R
from politique_numpy import Politique

pol = Politique(sys.argv[1])
pa = pickle.load(open(sys.argv[2], "rb"))
cfg = E.Config(init="bas", T_ep=1e9)
av = jax.jit(lambda s, c: E.avancer(s, c, cfg))
fj = jax.jit(lambda s: E.action_vers_commande(R.acteur(pa, E.observer(s))))
s0 = E.reset(jax.random.PRNGKey(42), 1, cfg)
traj = {}
for mode in ("numpy", "jax"):
    s = s0; pol.reinit(); a_ = []; ecart = 0.0
    for k in range(2000):
        cj = np.asarray(fj(s))[0]
        if mode == "numpy":
            c = pol.commande(float(s.am[0]), float(s.va_obs[0]), float(s.pm[0]), float(s.u_prec[0, 0]), float(s.u_prec[0, 1]),
                             float(s.dref[0]))
            ecart = max(ecart, abs(c[0] - cj[0]), abs(c[1] - cj[1]))
            # l'intégrale de la loi numpy doit suivre celle de l'environnement
            assert abs(pol.integ - float(s.integ[0])) < 1e-4 or k == 0, (k, pol.integ, float(s.integ[0]))
        else:
            c = cj
        s, _ = av(s, jnp.asarray([c], jnp.float32))
        a_.append(float(s.x[0][0]))
    traj[mode] = np.array(a_)
    if mode == "numpy":
        print(f"écart max de commande numpy / JAX sur les mêmes mesures : {ecart:.2e}")
d = np.degrees(np.abs(traj["numpy"] - traj["jax"]))
fin = np.degrees(np.abs(E.np.angle(np.exp(1j * (traj["numpy"][-300:] - np.pi))))).max()
print(f"trajectoires numpy / JAX en boucle fermée : écart max {d.max():.3f}° ; |δ| max sur les 3 dernières s (numpy) {fin:.2f}°")
