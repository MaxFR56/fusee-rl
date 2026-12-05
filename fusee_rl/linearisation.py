"""Équilibre (vol stationnaire, éventuellement dans un vent constant) et linéarisation autour de cet équilibre.

État réduit z (NZ = 18) : [p(3), v(3), eta(3) petite rotation du corps (B), om(3), d(2), dd(2), w(2)] (soc figé).
"""
import jax
import jax.numpy as jnp
import numpy as np

from . import dynamique as dy

NZ = 18


def _x_de(z, q0, soc):
    eta = z[6:9]
    dq = jnp.concatenate([jnp.ones(1), 0.5 * eta])
    q = dy.quat_mul(q0, dq)
    q = q / jnp.linalg.norm(q)
    return jnp.concatenate([z[0:6], q, z[9:18], jnp.array([soc])])


def f_reduit(z, u, vent, p, q0, soc=0.9):
    x = _x_de(z, q0, soc)
    xp = dy.derivee(x, u, vent, p)
    return jnp.concatenate([xp[dy.IP], xp[dy.IV], z[9:12], xp[dy.IOM], xp[dy.ID], xp[dy.IDD], xp[dy.IW]])


def _construire(y, hauteur):
    q0 = dy.quat_mul(dy.quat_axe_angle(jnp.array([1.0, 0, 0]), y[0]), dy.quat_axe_angle(jnp.array([0, 1.0, 0]), y[1]))
    z = jnp.concatenate([jnp.array([0.0, 0.0, 1.0]) * hauteur, jnp.zeros(6), jnp.zeros(3), y[2:4], jnp.zeros(2), y[4:6]])
    u = jnp.concatenate([y[2:4], y[6:8]])
    return z, u, q0


def _residu(y, vent, p, hauteur, soc):
    z, u, q0 = _construire(y, hauteur)
    f = f_reduit(z, u, vent, p, q0, soc)
    return jnp.concatenate([f[3:6], f[9:12] * 0.03, f[16:18] * 0.03])


@jax.jit
def _newton(y, vent, p, hauteur, soc):
    r = _residu(y, vent, p, hauteur, soc)
    J = jax.jacfwd(_residu)(y, vent, p, hauteur, soc)
    dy_ = jnp.linalg.solve(J + 1e-9 * jnp.eye(8), -r)
    return y + dy_, jnp.max(jnp.abs(r))


def equilibre(p, vent=(0.0, 0.0, 0.0), hauteur=10.0, soc=0.9, iters=40, y0=None):
    """Vol stationnaire : inconnues y = [phi, theta (inclinaisons autour de x et y du monde), dx, dy, w_h, w_b, g_h, g_b].
    Équations : accélération = 0, accélération angulaire = 0, régimes stationnaires (8). Newton (jit, une compilation)."""
    vent = jnp.asarray(vent, jnp.float32)
    from .env import gaz_stationnaire
    w0, g0 = gaz_stationnaire(p, soc)
    y = jnp.concatenate([jnp.zeros(4), w0, g0]) if y0 is None else jnp.asarray(y0)
    h, s = jnp.float32(hauteur), jnp.float32(soc)
    for _ in range(iters):
        y, rm = _newton(y, vent, p, h, s)
        if float(rm) < 1e-6:
            break
    res = float(jnp.max(jnp.abs(_residu(y, vent, p, h, s))))
    z, u, q0 = _construire(y, h)
    return dict(z=z, u=u, q0=q0, y=y, residu=res, x=_x_de(z, q0, soc), soc=soc)


def equilibres_vent(p, vitesses, direction=(1.0, 0.0, 0.0), **kw):
    """Équilibres en vent constant par continuation (chaque solution amorce la suivante, pas fins).
    S'arrête quand Newton ne converge plus ou que le cardan dépasse sa course (pas d'équilibre commandable)."""
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    res, y = [], None
    for V in vitesses:
        eq = equilibre(p, vent=tuple(V * d), y0=y, **kw)
        ok = eq['residu'] < 1e-3 and bool(jnp.all(jnp.isfinite(eq['y'])))
        dmax = float(jnp.max(jnp.abs(eq['y'][2:4]))) if ok else np.nan
        res.append(dict(V=V, eq=eq, ok=ok, cardan=dmax, commandable=ok and dmax <= float(p['cardan_course_cmd'])))
        if not ok:
            break
        y = eq['y']
    return res


def lineariser(p, eq, vent=(0.0, 0.0, 0.0)):
    vent = jnp.asarray(vent, jnp.float32)
    A = jax.jacfwd(lambda z: f_reduit(z, eq['u'], vent, p, eq['q0'], eq['soc']))(eq['z'])
    B = jax.jacfwd(lambda u: f_reduit(eq['z'], u, vent, p, eq['q0'], eq['soc']))(eq['u'])
    return np.asarray(A, np.float64), np.asarray(B, np.float64)


def commandabilite(A, B, echelle_x=None, echelle_u=None):
    """Rang (SVD, tolérance relative 1e-9) de la matrice de commandabilité, après mise à l'échelle des états/entrées."""
    n = A.shape[0]
    Sx = np.diag(echelle_x) if echelle_x is not None else np.eye(n)
    Su = np.diag(echelle_u) if echelle_u is not None else np.eye(B.shape[1])
    As = np.linalg.solve(Sx, A @ Sx)
    Bs = np.linalg.solve(Sx, B @ Su)
    blocs = [Bs]
    for _ in range(n - 1):
        blocs.append(As @ blocs[-1])
    C = np.concatenate(blocs, 1)
    s = np.linalg.svd(C, compute_uv=False)
    return int(np.sum(s > s[0] * 1e-9)), s


def rang_commandable(A, B, tol=1e-8):
    """Dimension du sous-espace commandable par la forme en escalier (Krylov orthonormalisé, robuste numériquement)."""
    n = A.shape[0]
    Q = np.zeros((n, 0))
    W = B.copy()
    for _ in range(n):
        W = W - Q @ (Q.T @ W)
        U, s, _ = np.linalg.svd(W, full_matrices=False)
        k = int(np.sum(s > tol * max(1.0, np.linalg.norm(A, 2))))
        if k == 0:
            break
        Q = np.concatenate([Q, U[:, :k]], 1)
        W = A @ U[:, :k]
    return Q.shape[1]


def pbh(A, B, tol=1e-6):
    """Test de Popov-Belevitch-Hautus : valeurs propres non commandables (rang [A - lambda I, B] < n)."""
    n = A.shape[0]
    mauvaises = []
    for lam in np.linalg.eigvals(A):
        M = np.concatenate([A - lam * np.eye(n), B], 1)
        s = np.linalg.svd(M, compute_uv=False)
        if s[-1] < tol * s[0]:
            mauvaises.append(lam)
    return mauvaises
