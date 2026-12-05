"""LQR de vol stationnaire sur le modèle linéarisé (état vrai) — outil de validation et d'analyse de stabilité
(la baseline « réelle » avec estimateur est l'affaire du volet commande optimale).

Discrétisation bloquée d'ordre 0 à dt de commande ; retard des servos ajouté comme états (commandes en attente).
"""
import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg as sla

from . import dynamique as dy
from . import linearisation as li


def discretiser(A, B, dt):
    n, m = B.shape
    M = np.zeros((n + m, n + m))
    M[:n, :n], M[:n, n:] = A, B
    E = sla.expm(M * dt)
    return E[:n, :n], E[:n, n:]


def concevoir(p, dt=0.01, retard_ticks=None, Qd=None, Rd=None, eq=None):
    """Renvoie dict(K, eq, nd) : u = u_eq - K [z - z_eq ; commandes de cardan en attente (nd x 2)]."""
    eq = eq or li.equilibre(p)
    A, B = li.lineariser(p, eq)
    Ad, Bd = discretiser(A, B, dt)
    nd = int(round(float(p['servo_retard']) / dt)) if retard_ticks is None else retard_ticks
    n, m = Bd.shape
    # augmentation : les commandes de cardan passent par nd registres avant d'atteindre le servo
    na = n + 2 * nd
    Aa = np.zeros((na, na)); Ba = np.zeros((na, m))
    Aa[:n, :n] = Ad
    Ba[:n, 2:] = Bd[:, 2:]
    if nd == 0:
        Ba[:n, :2] = Bd[:, :2]
    else:
        Aa[:n, n + 2 * (nd - 1):n + 2 * nd] = Bd[:, :2]      # le plus ancien registre agit sur le servo
        for k in range(nd - 1, 0, -1):
            Aa[n + 2 * k:n + 2 * k + 2, n + 2 * (k - 1):n + 2 * k] = np.eye(2)
        Ba[n:n + 2, :2] = np.eye(2)
    if Qd is None:
        q = np.r_[[1.0, 1.0, 2.0], [0.5, 0.5, 1.0], [20.0, 20.0, 2.0], [0.5, 0.5, 0.2], [0.1, 0.1], [0.001, 0.001], [1e-7, 1e-7]]
        Qd = np.diag(np.r_[q, np.full(2 * nd, 0.1)])
    if Rd is None:
        Rd = np.diag([20.0, 20.0, 5.0, 5.0])
    P = sla.solve_discrete_are(Aa, Ba, Qd, Rd)
    K = np.linalg.solve(Rd + Ba.T @ P @ Ba, Ba.T @ P @ Aa)
    pf = np.linalg.eigvals(Aa - Ba @ K)
    return dict(K=jnp.asarray(K, jnp.float32), eq=eq, nd=nd, n=n, poles_bf=pf, Aa=Aa, Ba=Ba)


def etat_reduit(x, eq, cible=(0.0, 0.0, None), lacet_cible=0.0, sat_lacet=0.3):
    """z (18) à partir de x, dans le repère de cap : le modèle est invariant en lacet, on régule donc autour d'un cap
    de référence psi_r = psi - sat(psi - psi_cible) (erreur de lacet saturée), positions/vitesses tournées de -psi_r.
    Erreur d'attitude = 2 vec(q_r^-1 q)."""
    q = x[dy.IQ]
    psi = jnp.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
    err = jnp.arctan2(jnp.sin(psi - lacet_cible), jnp.cos(psi - lacet_cible))
    psir = psi - jnp.clip(err, -sat_lacet, sat_lacet)
    qr = dy.quat_mul(dy.quat_axe_angle(jnp.array([0.0, 0.0, 1.0]), psir), eq['q0'])
    qri = qr * jnp.array([1.0, -1, -1, -1])
    dq = dy.quat_mul(qri, q)
    dq = dq * jnp.sign(dq[0] + 1e-9)
    c, s = jnp.cos(psir), jnp.sin(psir)
    Rt = jnp.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    cx, cy, cz = cible
    zc = eq['z']
    dp = x[0:3] - jnp.array([cx, cy, zc[2] if cz is None else cz])
    dv = x[3:6] - zc[3:6]
    return jnp.concatenate([Rt @ dp, Rt @ dv, 2 * dq[1:4], x[10:19] - zc[9:18]])


def loi(ctrl, x, attente, cible=(0.0, 0.0, None), sat_err=3.0):
    """Commande (rad, gaz) et nouveau registre d'attente. attente : (nd, 2) commandes de cardan émises non appliquées."""
    eq, K = ctrl['eq'], ctrl['K']
    dz = etat_reduit(x, eq, cible)
    dz = dz.at[0:3].set(jnp.clip(dz[0:3], -sat_err, sat_err))
    za = jnp.concatenate([dz, (attente - eq['u'][None, 0:2]).reshape(-1)]) if ctrl['nd'] > 0 else dz
    u = eq['u'] - K @ za
    if ctrl['nd'] > 0:
        attente = jnp.concatenate([u[None, 0:2], attente[:-1]], 0)
    return u, attente
