"""Ligne de base : la loi SwingUpCapture du banc (sim/commande.py, banc/essais/swingup.py) réimplémentée en JAX.

Pompage à énergie régulée (gaz 45 %) puis LQR au sommet (gaz 55 %), K = (−5,817 ; −1,108 ; 0 ; 0 ; 0,057) comme sur le
banc (sans φ ni φ̇). Bascule si |δ| < 20° et |α̇| < 4 rad/s ; retour au pompage si |δ| > 30°. E_ref = 1,10.
Mesures : celles de l'environnement (codeur biaisé/quantifié, α̇ filtrée bruitée), modèle nominal pour l'énergie.
"""
from typing import NamedTuple
import jax.numpy as jnp
import numpy as np
import env_jax as E

W02_NOM = float(E.params_nominaux()["w02"])


class EtatLoi(NamedTuple):
    lqr: jnp.ndarray     # mode (bool)
    phic: jnp.ndarray    # dernière commande de pompage


def init_loi(n):
    return EtatLoi(lqr=jnp.zeros(n, bool), phic=jnp.zeros(n))


def swingup_capture(c, s, K=(-5.817, -1.108, 0.0, 0.0, 0.057), E_ref=1.10, seuil=20.0, vmax=4.0, sortie=30.0,
                    G_p=0.45, G0=0.55, phimax=80.0):
    a, v, phi, u_prec = s.am, s.va_obs, s.pm, s.u_prec[:, 0]
    d = E.wrap(a - jnp.pi)
    En = (0.5 * v * v + W02_NOM * (1 - jnp.cos(a))) / (2 * W02_NOM)
    entre = (~c.lqr) & (jnp.abs(d) < np.radians(seuil)) & (jnp.abs(v) < vmax)
    sort = c.lqr & (jnp.abs(d) > np.radians(sortie))
    lqr = jnp.where(entre, True, jnp.where(sort, False, c.lqr))
    u_lqr = -(K[0] * d + K[1] * v + K[2] * phi + K[4] * u_prec)
    PH = np.radians(phimax)
    sg = jnp.where(jnp.abs(v) > 0.05, jnp.sign(v * (E_ref - En)), jnp.where(c.phic != 0, jnp.sign(c.phic), -1.0))
    phic = jnp.where(lqr, c.phic, -PH * sg)
    cmd = jnp.stack([jnp.where(lqr, u_lqr, phic), jnp.where(lqr, G0, G_p)], -1)
    return EtatLoi(lqr=lqr, phic=phic), cmd
