"""Variantes de contrôle optimal du volet borne a posteriori (mêmes observations, estimateur, contraintes et objectif que le MPC
de D ; paramètres NOMINAUX) :

1. `MPCTerminalLQR` : MPC iLQR de D dont le coût terminal est la fonction valeur d'un LQR à horizon infini
   (équation de Riccati discrète) du sous-système [v − v_ref, q_xyz, ω, δ, T] linéarisé au stationnaire, avec les
   pondérations du coût de D : coût terminal = ½ eᵀ P e. Permet de comparer les horizons à coût terminal cohérent.
2. `MPPI` : commande prédictive par échantillonnage (Williams et al. 2017) sur le modèle réduit de D, K séquences
   bruitées autour de la solution décalée (+ la politique initiale de D en candidat), même coût que le MPC, poids
   exp(−(J − J_min)/λ), 25 Hz.
"""
import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg as sla

from . import commun as C
from . import mpc as M
from .baselines import etat_commun, logique_toucher

IDX_E = np.r_[3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15]      # v, q_xyz, ω, δ, T dans s (16)


def _eq(p):
    m, g = float(p['masse']), float(p['gravite'])
    s = np.zeros(16)
    s[6] = 1.0
    s[15] = m * g
    c = np.array([0.0, 0.0, m * g, 0.0])
    return s, c


def riccati_terminal(mpc):
    """P (12 × 12) du LQR infini sur e = s[IDX_E] − e_eq, modèle de prédiction linéarisé au stationnaire, coûts =
    jacobiens des résidus de D (référence de vitesse tenue constante)."""
    p = mpc.p
    s_eq, c_eq = _eq(p)
    s_eq, c_eq = jnp.asarray(s_eq, jnp.float32), jnp.asarray(c_eq, jnp.float32)
    f = lambda s, c: M.pas_modele(s, c, jnp.zeros(6), p, mpc.dt)
    A = np.asarray(jax.jacfwd(f, 0)(s_eq, c_eq), float)[np.ix_(IDX_E, IDX_E)]
    B = np.asarray(jax.jacfwd(f, 1)(s_eq, c_eq), float)[IDX_E]
    Tmax = 0.95 * C.poussee_max(p, jnp.float32(22.0))
    w = mpc.w
    q = np.zeros(12)
    q[0:2], q[2] = w.vxy, w.vz
    q[3:5], q[5] = 4 * w.incl, 1e-3
    q[6:8], q[8] = w.om, w.om_z
    q[9:11] = w.d
    q[11] = 1e-4
    R = np.diag([w.dc + w.ddc, w.dc + w.ddc, w.T, w.Mz])
    S = np.zeros((12, 4))
    S[9, 0] = S[10, 1] = -w.ddc       # terme croisé de (c − δ)²
    Qm = np.diag(q)
    Qm[9, 9] += w.ddc
    Qm[10, 10] += w.ddc
    P = sla.solve_discrete_are(A, B, Qm, R, s=S)
    return 0.5 * (P + P.T)


class MPCTerminalLQR(M.MPC):
    nom = 'MPC iLQR + coût terminal LQR'

    def __init__(self, p, N=30, poids_terminal=1.0, **kw):
        super().__init__(p, N=N, **kw)
        P = riccati_terminal(self) * poids_terminal
        self.L = jnp.asarray(np.linalg.cholesky(P + 1e-9 * np.eye(12)).T, jnp.float32)    # P = Lᵀ L
        s_eq, _ = _eq(p)
        self.e_eq = jnp.asarray(s_eq[IDX_E], jnp.float32)

    def residus(self, s, c, mode, p_ref, Tmax, terminal=False):
        if not terminal:
            return super().residus(s, c, mode, p_ref, Tmax, False)
        vref_xy, vref_z, th = self.reference(s, mode, p_ref)
        e = s[IDX_E] - self.e_eq
        e = e.at[0:2].add(-vref_xy).at[2].add(-vref_z)
        r_base = super().residus(s, c, mode, p_ref, Tmax, True)        # garde position et contraintes molles (× poids terminal de D)
        return jnp.concatenate([self.L @ e, r_base[3:5], r_base[-2:]])


class MPPI(M.MPC):
    """MPPI sur le modèle réduit de D (même estimateur de perturbation, même coût, mêmes bornes)."""
    nom = 'MPPI (échantillonnage)'

    def __init__(self, p, N=25, K=256, lam=None, sigma=(0.06, 0.06, 1.5, 0.004), graine=0, **kw):
        super().__init__(p, N=N, n_iter=1, **kw)
        self.K = K
        self.sigma = jnp.array(sigma)
        self.lam = lam
        self.graine = graine

    def _optimiser(self, s0, U, dacc, mode, p_ref, Tmax, cle):
        lo, hi = self.bornes(Tmax)
        k1, k2 = jax.random.split(cle)
        eps = jax.random.normal(k1, (self.K, self.N, 4)) * self.sigma
        # bruit lissé (moyenne glissante sur 3 pas) : commandes réalisables par les actionneurs lents
        eps = (eps + jnp.roll(eps, 1, 1) + jnp.roll(eps, 2, 1)) / jnp.sqrt(3.0)
        eps = eps.at[0].set(0.0)
        Us = jnp.clip(U[None] + eps, lo, hi)
        U_pol = self.rollout_politique(s0, mode, p_ref, Tmax, dacc)
        Us = Us.at[1].set(U_pol)
        J = jax.vmap(lambda Uk: self.cout_traj(self.rollout(s0, Uk, dacc), Uk, mode, p_ref, Tmax))(Us)
        J = jnp.where(jnp.isfinite(J), J, 1e9)
        lam = jnp.maximum(0.1 * (jnp.median(J) - jnp.min(J)), 1e-3) if self.lam is None else self.lam
        w = jax.nn.softmax(-(J - jnp.min(J)) / lam)
        Un = jnp.clip(jnp.einsum('k,knc->nc', w, Us), lo, hi)
        # garde-fou : on garde la meilleure séquence si la moyenne pondérée est moins bonne
        Jn = self.cout_traj(self.rollout(s0, Un, dacc), Un, mode, p_ref, Tmax)
        i = jnp.argmin(J)
        U_out = jnp.where(Jn <= J[i], Un, Us[i])
        return U_out, jnp.minimum(Jn, J[i])

    def init(self, xh, Vb, mode=1, p_ref=None):
        e = etat_commun(xh, Vb, mode, p_ref)
        s0 = M.etat_modele(xh, self.p)
        Tmax = 0.95 * C.poussee_max(self.p, Vb)
        U = self.rollout_politique(s0, e['mode'], e['p_ref'], Tmax)
        cle = jax.random.PRNGKey(self.graine)
        for _ in range(3):
            cle, k = jax.random.split(cle)
            U, J = self._optimiser(s0, U, jnp.zeros(6), e['mode'], e['p_ref'], Tmax, k)
        X = self.rollout(s0, U, jnp.zeros(6))
        e.update(X=X, U=U, K=jnp.zeros((self.N, M.NC, M.NS)), mu=jnp.zeros(()), J=J, dacc=jnp.zeros(6), s_prec=s0,
                 c_somme=U[0] * self.n_lent, cle=cle)
        return e

    def lent(self, etat, xh, Vb, t):
        p = self.p
        s0 = M.etat_modele(xh, p)
        c_moy = etat['c_somme'] / self.n_lent
        s_pred = M.pas_modele(etat['s_prec'], c_moy, etat['dacc'], p, self.dt)
        beta = self.dt / self.tau_dist
        err = jnp.concatenate([s0[3:6] - s_pred[3:6], s0[10:13] - s_pred[10:13]]) / self.dt
        bornes = jnp.array([1.0, 1.0, 1.0, 4.0, 4.0, 0.0]) * self.dacc_max
        dacc = jnp.clip(etat['dacc'] + beta * err, -bornes, bornes)
        dacc = jnp.where(etat['coupe'] | (s0[2] - self.zs < 0.05), etat['dacc'], dacc)
        U = jnp.concatenate([etat['U'][1:], etat['U'][-1:]], 0)
        Tmax = 0.95 * C.poussee_max(p, Vb)
        cle, k = jax.random.split(etat['cle'])
        U, J = self._optimiser(s0, U, dacc, etat['mode'], etat['p_ref'], Tmax, k)
        X = self.rollout(s0, U, dacc)
        return dict(etat, X=X, U=U, J=J, dacc=dacc, s_prec=s0, Vb=Vb, c_somme=jnp.zeros(M.NC), cle=cle)

    def rapide(self, etat, xh, Vb, t, j=0):
        p = self.p
        Tmax = 0.95 * C.poussee_max(p, Vb)
        lo, hi = self.bornes(Tmax)
        c = jnp.clip(etat['U'][0], lo, hi)
        Mz, il = C.couple_lacet(p, xh, etat['int_lacet'], self.dt_ctrl)
        etat = dict(etat, int_lacet=il)
        gaz = C.mixeur(p, c[2], Mz, Vb)
        course = p['cardan_course_cmd']
        action = jnp.concatenate([c[0:2] / course, gaz])
        etat = dict(etat, Vb=Vb, c_somme=etat['c_somme'] + c)
        return logique_toucher(p, etat, xh, c[2], action, self.dt_ctrl)


class MPCReferences(M.MPC):
    """MPC iLQR de D avec d'autres références de la tâche (profil de descente, cône, vitesse horizontale max,
    inclinaisons max) : sert à séparer l'effet des RÉFÉRENCES de celui du contrôleur (références transférées de la
    cascade réglée par CMA-ES sur entraînement/validation, sans nouveau réglage)."""
    nom = 'MPC iLQR + références réglées'

    def __init__(self, p, tache, k_pos=0.9, **kw):
        super().__init__(p, k_pos=k_pos, **kw)
        self.tache = tache

    def reference(self, s, mode, p_ref):
        T = self.tache
        h = s[2] - self.zs
        pxy = s[0:2]
        dxy = jnp.sqrt(jnp.sum(pxy ** 2) + 1e-4)
        vmax = T.v_h_max
        e_xy = jnp.where(mode == 1, pxy, pxy - p_ref[0:2])
        nexy = jnp.sqrt(jnp.sum(e_xy ** 2) + 1e-4)
        vref_xy = -self.k_pos * e_xy / jnp.sqrt(1.0 + (self.k_pos * nexy / vmax) ** 2)
        vxy = jnp.sqrt(jnp.sum(s[3:5] ** 2) + 1e-4)
        vref_z = jnp.where(mode == 1, C.vz_reference(h, dxy, vxy, T), jnp.clip(-self.k_pos * (s[2] - p_ref[2]), -2.0, 2.0))
        th = jnp.where(mode == 1, C.incl_max_hauteur(h, T), T.incl_max)
        return vref_xy, vref_z, th
