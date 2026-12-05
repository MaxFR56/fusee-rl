"""MPC non linéaire d'atterrissage par iLQR (JAX, horizon glissant, vmappable sur des milliers d'épisodes).

Modèle de prédiction (réduit, paramètres NOMINAUX) — état s (16) = [p (3), v (3), q (4), w (3), d (2), T (1)],
commande c (4) = [dx_c, dy_c (rad), T_c (N), M_z (N.m)] :
  m v' = R(q) (T a(d) + F_ram) + m g + m d_hat ;  I w' = r_piv x T a(d) + r_ram x F_ram + M_z e_z - w x I w ;
  q' = q (x) (0, w) / 2 ; d' = sat_v((sat(d_c) - d) / tau_d) ; T' = (T_c - T) / tau_T.
tau_d = tau servo + retard bus, tau_T = tau moteur + retard ESC (actionneurs lents dans le modèle) ; F_ram : traînée de
quantité de mouvement des hélices (seul terme aérodynamique gardé : il crée le mode instable du stationnaire) ;
d_hat : perturbations d'accélération linéaire ET angulaire estimées en ligne (MPC sans décalage, comme EmboRockETH) :
elles absorbent vent, balourd, erreurs de poussée et moments aérodynamiques absents du modèle.

Coût (Gauss-Newton, résidus) : suivi de la même référence que les baselines (vitesse horizontale saturée vers la
cible, profil de descente vz_ref(h) conditionné par le cône), inclinaison, w, cardan, poussée ; contraintes molles
(pénalités quadratiques de dépassement) : inclinaison <= theta_max(h), altitude >= sol ; bornes dures sur la commande
(iLQR avec écrêtage). Retour d'état à 100 Hz entre deux résolutions par les gains de Riccati de l'iLQR.
"""
import jax
import jax.numpy as jnp

from .. import dynamique as dy
from . import commun as C
from .baselines import etat_commun, logique_toucher, _sat_vec

NS, NC = 16, 4


def modele(s, c, dacc, p):
    m, g = p['masse'], p['gravite']
    q = s[6:10] / jnp.linalg.norm(s[6:10])
    R = dy.quat_rot(q)
    v, om, d, T = s[3:6], s[10:13], s[13:15], s[15]
    a, _, _ = dy.direction_poussee(d)
    cdg = p['cdg']
    r_piv = -cdg
    r_ram = jnp.array([0.0, 0.0, p['z_ram']]) - cdg
    vr = R.T @ v + jnp.cross(om, r_ram)
    F_ram = -p['c_ram'] * jnp.sqrt(jnp.maximum(T, 0.0) * m * g + 1e-6) * (vr - jnp.dot(vr, a) * a)
    Fb = T * a + F_ram
    acc = R @ Fb / m + jnp.array([0.0, 0.0, -g]) + dacc[0:3]
    I = p['inertie_cdg']
    M = jnp.cross(r_piv, T * a) + jnp.cross(r_ram, F_ram) + jnp.array([0.0, 0.0, c[3]])
    omp = jnp.linalg.solve(I, M - jnp.cross(om, I @ om)) + dacc[3:6]
    qp = 0.5 * dy.quat_mul(q, jnp.concatenate([jnp.zeros(1), om]))
    course = p['cardan_course_cmd']
    tau_d = p['servo_tau'] + p['servo_retard']
    dp = jnp.clip((jnp.clip(c[0:2], -course, course) - d) / tau_d, -p['servo_vitesse_max'], p['servo_vitesse_max'])
    tau_T = p['tau_moteur'] + p['retard_moteur']
    Tp = (c[2] - T) / tau_T
    return jnp.concatenate([v, acc, qp, omp, dp, Tp[None]])


def pas_modele(s, c, dacc, p, dt):
    k1 = modele(s, c, dacc, p)
    k2 = modele(s + 0.5 * dt * k1, c, dacc, p)
    k3 = modele(s + 0.5 * dt * k2, c, dacc, p)
    k4 = modele(s + dt * k3, c, dacc, p)
    s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return s.at[6:10].set(s[6:10] / jnp.linalg.norm(s[6:10]))


def etat_modele(xh, p):
    """État du modèle de prédiction à partir de l'état estimé (poussée estimée par les régimes mesurés)."""
    return jnp.concatenate([xh[0:6], xh[6:10], xh[10:13], xh[13:15], C.poussee_mesuree(p, xh[dy.IW])[None]])


class Poids:
    vxy = 0.5
    vz = 1.0
    pxy = 0.1
    incl = 2.0        # sur 4 (q_x^2 + q_y^2) ~ theta^2
    om = 0.5
    d = 0.5
    T = 0.02          # (T_c - m g)^2, N^-2
    Mz = 50.0
    om_z = 0.5
    dc = 1.0          # consigne de cardan (rad^-2)
    ddc = 10.0        # (consigne - angle) de cardan ~ vitesse demandée au servo : évite le battement bang-bang
    c_incl = 300.0    # contrainte molle d'inclinaison
    c_sol = 3000.0
    terminal = 5.0


def politique_initiale(mpc, s, mode, p_ref, Tmax):
    """Loi en cascade sur l'état du modèle (même référence que le coût) : sert à construire une première trajectoire
    stable et réaliste pour l'iLQR (le stationnaire à commande constante diverge à cause du balourd et du mode instable)."""
    p = mpc.p
    h = s[2] - mpc.zs
    vref_xy, vref_z, th = mpc.reference(s, mode, p_ref)
    v_ref = jnp.concatenate([vref_xy, vref_z[None]])
    a = jnp.array([2.2, 2.2, 3.0]) * (v_ref - s[3:6])
    F = p['masse'] * (a + jnp.array([0.0, 0.0, p['gravite']]))
    x20 = jnp.concatenate([s[0:13], jnp.zeros(7)])
    dxc, dyc, T = C.boucle_attitude(p, x20, F, jnp.array([70.0, 14.0]), th, Tmax)
    Mz = -1.5 * p['inertie_cdg'][2, 2] * s[12]
    return jnp.array([dxc, dyc, T, Mz])


class MPC:
    nom = 'MPC (iLQR)'

    def __init__(self, p, dt_ctrl=0.01, dt=0.04, N=20, n_iter=6, n_iter_init=20, poids=Poids, k_pos=0.9,
                 tau_dist=1.0, dacc_max=2.5, retour_etat=True):
        self.p, self.dt_ctrl, self.dt, self.N = p, dt_ctrl, dt, N
        self.n_lent = int(round(dt / dt_ctrl))
        self.n_iter, self.n_iter_init = n_iter, n_iter_init
        self.w, self.k_pos, self.tau_dist, self.retour_etat = poids, k_pos, tau_dist, retour_etat
        self.dacc_max = dacc_max
        self.zs = C.hauteur_cdg_au_sol(p)
        self.T_eq = p['masse'] * p['gravite']
        self.alphas = jnp.array([1.0, 0.5, 0.25, 0.1, 0.03])

    # ---------------------------------------------------------------- coût
    def reference(self, s, mode, p_ref):
        """Référence commune aux baselines : vitesse horizontale saturée vers la cible, profil de descente, inclinaison max."""
        h = s[2] - self.zs
        pxy = s[0:2]
        dxy = jnp.sqrt(jnp.sum(pxy ** 2) + 1e-4)
        vmax = C.Tache.v_h_max
        e_xy = jnp.where(mode == 1, pxy, pxy - p_ref[0:2])
        nexy = jnp.sqrt(jnp.sum(e_xy ** 2) + 1e-4)
        vref_xy = -self.k_pos * e_xy / jnp.sqrt(1.0 + (self.k_pos * nexy / vmax) ** 2)
        vxy = jnp.sqrt(jnp.sum(s[3:5] ** 2) + 1e-4)
        vref_z = jnp.where(mode == 1, C.vz_reference(h, dxy, vxy), jnp.clip(-self.k_pos * (s[2] - p_ref[2]), -2.0, 2.0))
        th = jnp.where(mode == 1, C.incl_max_hauteur(h), C.Tache.incl_max)
        return vref_xy, vref_z, th

    def residus(self, s, c, mode, p_ref, Tmax, terminal=False):
        w, p = self.w, self.p
        vref_xy, vref_z, th = self.reference(s, mode, p_ref)
        e_xy = jnp.where(mode == 1, s[0:2], s[0:2] - p_ref[0:2])
        q = s[6:10]
        incl2 = q[1] ** 2 + q[2] ** 2                          # sin^2(theta / 2)
        viol_incl = jnp.maximum(incl2 - jnp.sin(th / 2) ** 2, 0.0)
        # sol : pénalisé seulement loin de la cible (près de la cible, le contact EST l'objectif ; le modèle n'a pas de sol)
        dxy = jnp.sqrt(jnp.sum(s[0:2] ** 2) + 1e-4)
        viol_sol = jnp.maximum(self.zs + 0.3 - s[2], 0.0) * jnp.clip(dxy - 0.7, 0.0, 1.0)
        course = p['cardan_course_cmd']
        r = jnp.concatenate([
            jnp.sqrt(w.vxy) * (s[3:5] - vref_xy),
            jnp.sqrt(w.vz) * (s[5:6] - vref_z),
            jnp.sqrt(w.pxy) * e_xy,
            jnp.sqrt(w.incl) * 2 * q[1:3],
            jnp.sqrt(w.om) * s[10:12],
            jnp.sqrt(w.om_z) * s[12:13],
            jnp.sqrt(w.d) * s[13:15],
            jnp.sqrt(w.c_incl) * viol_incl[None] * 10.0,   # 10 x (sin^2(theta/2) - sin^2(theta_max/2))
            jnp.sqrt(w.c_sol) * viol_sol[None],
        ])
        if terminal:
            return jnp.sqrt(w.terminal) * r
        ru = jnp.concatenate([
            jnp.sqrt(w.T) * (c[2:3] - self.T_eq),
            jnp.sqrt(w.Mz) * c[3:4],
            jnp.sqrt(w.dc) * c[0:2],
            jnp.sqrt(w.ddc) * (c[0:2] - s[13:15]),
        ])
        return jnp.concatenate([r, ru])

    def cout_traj(self, X, U, mode, p_ref, Tmax):
        rk = jax.vmap(lambda s, c: self.residus(s, c, mode, p_ref, Tmax))(X[:-1], U)
        rN = self.residus(X[-1], U[-1], mode, p_ref, Tmax, terminal=True)
        return 0.5 * jnp.sum(rk ** 2) + 0.5 * jnp.sum(rN ** 2)

    # ---------------------------------------------------------------- iLQR
    def bornes(self, Tmax):
        c = self.p['cardan_course_cmd']
        Tmin = 0.15 * self.T_eq
        lo = jnp.array([-c, -c, Tmin, -0.05])
        hi = jnp.array([c, c, Tmax, 0.05])
        return lo, hi

    def rollout_politique(self, s0, mode, p_ref, Tmax, dacc=jnp.zeros(6)):
        lo, hi = self.bornes(Tmax)

        def f(s, _):
            c = jnp.clip(politique_initiale(self, s, mode, p_ref, Tmax), lo, hi)
            return pas_modele(s, c, dacc, self.p, self.dt), c
        _, U = jax.lax.scan(f, s0, None, length=self.N)
        return U

    def rollout(self, s0, U, dacc):
        def f(s, c):
            s2 = pas_modele(s, c, dacc, self.p, self.dt)
            return s2, s2
        _, Xs = jax.lax.scan(f, s0, U)
        return jnp.concatenate([s0[None], Xs], 0)

    def iteration(self, s0, X, U, dacc, mode, p_ref, Tmax, mu):
        p, dt = self.p, self.dt
        lo, hi = self.bornes(Tmax)
        fs = lambda s, c: pas_modele(s, c, dacc, p, dt)
        A = jax.vmap(jax.jacfwd(fs, 0))(X[:-1], U)
        B = jax.vmap(jax.jacfwd(fs, 1))(X[:-1], U)
        res = lambda s, c: self.residus(s, c, mode, p_ref, Tmax)
        r = jax.vmap(res)(X[:-1], U)
        Js = jax.vmap(jax.jacfwd(res, 0))(X[:-1], U)
        Ju = jax.vmap(jax.jacfwd(res, 1))(X[:-1], U)
        resN = lambda s: self.residus(s, U[-1], mode, p_ref, Tmax, terminal=True)
        rN = resN(X[-1])
        JN = jax.jacfwd(resN)(X[-1])
        Vx = JN.T @ rN
        Vxx = JN.T @ JN

        def arriere(carry, k):
            Vx, Vxx = carry
            Ak, Bk, rk, Jsk, Juk = A[k], B[k], r[k], Js[k], Ju[k]
            Qx = Jsk.T @ rk + Ak.T @ Vx
            Qu = Juk.T @ rk + Bk.T @ Vx
            Qxx = Jsk.T @ Jsk + Ak.T @ Vxx @ Ak
            Quu = Juk.T @ Juk + Bk.T @ Vxx @ Bk + mu * jnp.eye(NC)
            Qux = Juk.T @ Jsk + Bk.T @ Vxx @ Ak
            kk = -jnp.linalg.solve(Quu, Qu)
            KK = -jnp.linalg.solve(Quu, Qux)
            # commandes en butée : pas de gain dans la direction qui sort des bornes
            libre = ~(((U[k] <= lo + 1e-6) & (kk < 0)) | ((U[k] >= hi - 1e-6) & (kk > 0)))
            kk = jnp.where(libre, kk, 0.0)
            KK = jnp.where(libre[:, None], KK, 0.0)
            Vx = Qx + KK.T @ Quu @ kk + KK.T @ Qu + Qux.T @ kk
            Vxx = Qxx + KK.T @ Quu @ KK + KK.T @ Qux + Qux.T @ KK
            Vxx = 0.5 * (Vxx + Vxx.T)
            return (Vx, Vxx), (kk, KK)

        _, (ks, Ks) = jax.lax.scan(arriere, (Vx, Vxx), jnp.arange(self.N - 1, -1, -1))
        ks, Ks = ks[::-1], Ks[::-1]

        def avant(alpha):
            def f(s, k):
                c = jnp.clip(U[k] + alpha * ks[k] + Ks[k] @ (s - X[k]), lo, hi)
                s2 = pas_modele(s, c, dacc, p, dt)
                return s2, (s2, c)
            _, (Xs, Us) = jax.lax.scan(f, s0, jnp.arange(self.N))
            Xn = jnp.concatenate([s0[None], Xs], 0)
            return Xn, Us, self.cout_traj(Xn, Us, mode, p_ref, Tmax)

        Xa, Ua, Ja = jax.vmap(avant)(self.alphas)
        J0 = self.cout_traj(X, U, mode, p_ref, Tmax)
        i = jnp.argmin(Ja)
        mieux = Ja[i] < J0
        X = jnp.where(mieux, Xa[i], X)
        U = jnp.where(mieux, Ua[i], U)
        mu = jnp.where(mieux, jnp.maximum(mu * 0.5, 1e-6), jnp.minimum(mu * 10.0, 1e3))
        return X, U, Ks, mu, jnp.where(mieux, Ja[i], J0)

    def resoudre(self, s0, U, dacc, mode, p_ref, Tmax, mu, n_iter):
        X = self.rollout(s0, U, dacc)

        def corps(c, _):
            X, U, K, mu, J = c
            X, U, K, mu, J = self.iteration(s0, X, U, dacc, mode, p_ref, Tmax, mu)
            return (X, U, K, mu, J), None
        K0 = jnp.zeros((self.N, NC, NS))
        (X, U, K, mu, J), _ = jax.lax.scan(corps, (X, U, K0, mu, jnp.zeros(())), None, length=n_iter)
        return X, U, K, mu, J

    # ---------------------------------------------------------------- interface contrôleur
    def init(self, xh, Vb, mode=1, p_ref=None):
        e = etat_commun(xh, Vb, mode, p_ref)
        s0 = etat_modele(xh, self.p)
        Tmax = 0.95 * C.poussee_max(self.p, Vb)
        U0 = self.rollout_politique(s0, e['mode'], e['p_ref'], Tmax)
        X, U, K, mu, J = self.resoudre(s0, U0, jnp.zeros(6), e['mode'], e['p_ref'], Tmax, jnp.full((), 1e-2), self.n_iter_init)
        e.update(X=X, U=U, K=K, mu=mu, J=J, dacc=jnp.zeros(6), s_prec=s0, c_somme=jnp.tile(U[0], (1,)) * self.n_lent)
        return e

    def lent(self, etat, xh, Vb, t):
        p = self.p
        s0 = etat_modele(xh, p)
        # perturbation d'accélération : (v mesurée - v prédite par le modèle sur la dernière période), filtrée
        c_moy = etat['c_somme'] / self.n_lent                 # commande moyenne réellement appliquée sur la période
        s_pred = pas_modele(etat['s_prec'], c_moy, etat['dacc'], p, self.dt)
        beta = self.dt / self.tau_dist
        err = jnp.concatenate([s0[3:6] - s_pred[3:6], s0[10:13] - s_pred[10:13]]) / self.dt
        bornes = jnp.array([1.0, 1.0, 1.0, 4.0, 4.0, 0.0]) * self.dacc_max     # (m/s^2, rad/s^2) ; roulis : PI séparé
        dacc = jnp.clip(etat['dacc'] + beta * err, -bornes, bornes)
        dacc = jnp.where(etat['coupe'] | (s0[2] - self.zs < 0.05), etat['dacc'], dacc)
        # décalage de la solution précédente (démarrage à chaud)
        U = jnp.concatenate([etat['U'][1:], etat['U'][-1:]], 0)
        Tmax = 0.95 * C.poussee_max(p, Vb)
        X, U, K, mu, J = self.resoudre(s0, U, dacc, etat['mode'], etat['p_ref'], Tmax, etat['mu'], self.n_iter)
        return dict(etat, X=X, U=U, K=K, mu=mu, J=J, dacc=dacc, s_prec=s0, Vb=Vb, c_somme=jnp.zeros(NC))

    def rapide(self, etat, xh, Vb, t, j=0):
        p = self.p
        s = etat_modele(xh, p)
        f = j / self.n_lent
        xb = (1 - f) * etat['X'][0] + f * etat['X'][1]
        qb = xb[6:10]
        s = s.at[6:10].set(s[6:10] * jnp.sign(jnp.dot(s[6:10], qb) + 1e-9))
        Tmax = 0.95 * C.poussee_max(p, Vb)
        lo, hi = self.bornes(Tmax)
        du = etat['K'][0] @ (s - xb) if self.retour_etat else jnp.zeros(NC)
        c = jnp.clip(etat['U'][0] + du, lo, hi)
        Mz, il = C.couple_lacet(p, xh, etat['int_lacet'], self.dt_ctrl)      # roulis : PI commun (découplé)
        etat = dict(etat, int_lacet=il)
        gaz = C.mixeur(p, c[2], Mz, Vb)
        course = p['cardan_course_cmd']
        action = jnp.concatenate([c[0:2] / course, gaz])
        etat = dict(etat, Vb=Vb, c_somme=etat['c_somme'] + c)
        return logique_toucher(p, etat, xh, c[2], action, self.dt_ctrl)
