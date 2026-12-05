"""MPC non linéaire de l'étage (iLQR JAX, vmappable) : hoverslam à durée de vol libre.

- Modèle de prédiction : `modele.derivee` aux paramètres NOMINAUX + perturbation d'accélération estimée en ligne
  (comme le MPC de D : vitesse mesurée − prédite, filtrée à 1 s) ; N nœuds sur [0, t_go], 4 sous-pas RK4 par nœud.
- Durée de vol libre : à chaque résolution, 3 durées candidates t_go × {0,92 ; 1 ; 1,08} sont optimisées en parallèle
  (vmap) et la moins coûteuse est gardée (recherche unidimensionnelle de t_f, comme Açıkmeşe & Ploen 2007).
- Coût : ergols (∫ T dt), vitesse demandée au cardan, inclinaison et ω (faibles), contraintes molles (sol avant la fin,
  inclinaison ≤ 20°), terminal fort (x, z, v_x, v_z → −0,5 m/s, θ, ω). Commande normalisée u_n = [δ_c / δ_max,
  (T_c − T_min) / (T_max − T_min)], bornée dans [−1, 1] × [0, 1] (iLQR avec écrêtage).
- Interface au format des contrôleurs de D : init / lent (résolution, tous les n_lent pas) / rapide (retour d'état
  de Riccati à la fréquence de commande).
"""
import jax
import jax.numpy as jnp

from . import modele as Mo

NU = 2


class Poids:
    fuel = 1.0          # par seconde à T_max
    ddc = 2.0           # ((δ_c − δ) / δ_max)^2 par seconde
    th = 0.5            # (θ / 10°)^2 par seconde
    om = 0.5            # (ω / (5 °/s))^2 par seconde
    sol = 100.0         # (z < 0 avant la fin, en m)^2
    incl = 50.0         # (|θ| − 20°)_+ en rad^2 x 100
    terminal = 200.0
    ech_term = (5.0, 1.0, 0.75, 1.0, 1.5, 1.5)    # x (m), z (m), vx (m/s), vz (m/s), θ (°), ω (°/s)


class MPCEtage:
    nom = 'MPC iLQR (étage)'

    def __init__(self, p, N=40, n_sub=4, n_iter=3, n_iter_init=25, dt_ctrl=0.05, n_lent=4, tau_dist=1.0,
                 facteurs=(0.92, 1.0, 1.08), w=Poids, tf_min=1.0, n_fin=12, dt_fin=0.2):
        self.p, self.N, self.n_sub, self.n_iter, self.n_iter_init = p, N, n_sub, n_iter, n_iter_init
        self.dt_ctrl, self.n_lent, self.tau_dist, self.w, self.tf_min = dt_ctrl, n_lent, tau_dist, w, tf_min
        self.facteurs = jnp.array(facteurs)
        self.n_fin, self.dt_fin = n_fin, dt_fin
        self.alphas = jnp.array([1.0, 0.5, 0.25, 0.1])

    # ------------------------------------------------------------ commande normalisée
    def vers_commande(self, un):
        p = self.p
        return jnp.array([un[0] * p['delta_max'], p['T_min'] + un[1] * (p['T_max'] - p['T_min'])])

    def depuis_commande(self, u):
        p = self.p
        return jnp.array([u[0] / p['delta_max'], (u[1] - p['T_min']) / (p['T_max'] - p['T_min'])])

    def pas_noeud(self, s, un, dt, dacc):
        h = dt / self.n_sub
        u = self.vers_commande(un)
        return jax.lax.fori_loop(0, self.n_sub, lambda i, s_: Mo.pas_plan(s_, u, self.p, h, dacc), s)

    def grille(self, tf):
        """Pas des nœuds : n_fin nœuds fins (dt_fin) au début (là où la commande est appliquée), le reste réparti sur t_f."""
        dtf = jnp.minimum(self.dt_fin, tf / self.N)
        reste = (tf - self.n_fin * dtf) / (self.N - self.n_fin)
        return jnp.concatenate([jnp.full(self.n_fin, dtf), jnp.full(self.N - self.n_fin, reste)])

    # ------------------------------------------------------------ coût
    def residus(self, s, un, s_prev_d, dt):
        w, p = self.w, self.p
        x, z, vx, vz, th, om, d, T, m = s
        r = jnp.concatenate([
            jnp.sqrt(w.fuel * dt * jnp.maximum(T, 1.0) / p['T_max'])[None],
            jnp.sqrt(w.ddc * dt) * (un[0:1] - d / p['delta_max']),
            jnp.sqrt(w.th * dt) * jnp.array([th / jnp.radians(10.0)]),
            jnp.sqrt(w.om * dt) * jnp.array([om / jnp.radians(5.0)]),
            jnp.sqrt(w.sol) * jnp.minimum(z, 0.0)[None],
            jnp.sqrt(w.incl) * 10.0 * jnp.maximum(jnp.abs(th) - jnp.radians(20.0), 0.0)[None],
        ])
        return r

    def residus_term(self, s):
        e = self.w.ech_term
        x, z, vx, vz, th, om = s[0], s[1], s[2], s[3], s[4], s[5]
        return jnp.sqrt(self.w.terminal) * jnp.array([x / e[0], z / e[1], vx / e[2], (vz + 0.5) / e[3],
                                                      th / jnp.radians(e[4]), om / jnp.radians(e[5])])

    def cout(self, X, U, dt):
        rk = jax.vmap(lambda s, u, h: self.residus(s, u, None, h))(X[:-1], U, dt)
        return 0.5 * jnp.sum(rk ** 2) + 0.5 * jnp.sum(self.residus_term(X[-1]) ** 2)

    # ------------------------------------------------------------ iLQR à durée fixée
    def rollout(self, s0, U, dt, dacc):
        def f(s, uh):
            s2 = self.pas_noeud(s, uh[0], uh[1], dacc)
            return s2, s2
        _, Xs = jax.lax.scan(f, s0, (U, dt))
        return jnp.concatenate([s0[None], Xs], 0)

    def iteration(self, s0, X, U, dt, dacc, mu):
        lo, hi = jnp.array([-1.0, 0.0]), jnp.array([1.0, 1.0])
        fs = lambda s, u, h: self.pas_noeud(s, u, h, dacc)
        A = jax.vmap(jax.jacfwd(fs, 0))(X[:-1], U, dt)
        B = jax.vmap(jax.jacfwd(fs, 1))(X[:-1], U, dt)
        res = lambda s, u, h: self.residus(s, u, None, h)
        r = jax.vmap(res)(X[:-1], U, dt)
        Js = jax.vmap(jax.jacfwd(res, 0))(X[:-1], U, dt)
        Ju = jax.vmap(jax.jacfwd(res, 1))(X[:-1], U, dt)
        rN = self.residus_term(X[-1])
        JN = jax.jacfwd(self.residus_term)(X[-1])
        Vx, Vxx = JN.T @ rN, JN.T @ JN

        def arriere(c, k):
            Vx, Vxx = c
            Qx = Js[k].T @ r[k] + A[k].T @ Vx
            Qu = Ju[k].T @ r[k] + B[k].T @ Vx
            Qxx = Js[k].T @ Js[k] + A[k].T @ Vxx @ A[k]
            Quu = Ju[k].T @ Ju[k] + B[k].T @ Vxx @ B[k] + mu * jnp.eye(NU)
            Qux = Ju[k].T @ Js[k] + B[k].T @ Vxx @ A[k]
            kk = -jnp.linalg.solve(Quu, Qu)
            KK = -jnp.linalg.solve(Quu, Qux)
            libre = ~(((U[k] <= lo + 1e-6) & (kk < 0)) | ((U[k] >= hi - 1e-6) & (kk > 0)))
            kk = jnp.where(libre, kk, 0.0)
            KK = jnp.where(libre[:, None], KK, 0.0)
            Vx = Qx + KK.T @ Quu @ kk + KK.T @ Qu + Qux.T @ kk
            Vxx = Qxx + KK.T @ Quu @ KK + KK.T @ Qux + Qux.T @ KK
            return (Vx, 0.5 * (Vxx + Vxx.T)), (kk, KK)

        _, (ks, Ks) = jax.lax.scan(arriere, (Vx, Vxx), jnp.arange(self.N - 1, -1, -1))
        ks, Ks = ks[::-1], Ks[::-1]

        def avant(alpha):
            def f(s, k):
                un = jnp.clip(U[k] + alpha * ks[k] + Ks[k] @ (s - X[k]), lo, hi)
                s2 = self.pas_noeud(s, un, dt[k], dacc)
                return s2, (s2, un)
            _, (Xs, Us) = jax.lax.scan(f, s0, jnp.arange(self.N))
            Xn = jnp.concatenate([s0[None], Xs], 0)
            return Xn, Us, self.cout(Xn, Us, dt)

        Xa, Ua, Ja = jax.vmap(avant)(self.alphas)
        J0 = self.cout(X, U, dt)
        i = jnp.argmin(Ja)
        mieux = Ja[i] < J0
        X = jnp.where(mieux, Xa[i], X)
        U = jnp.where(mieux, Ua[i], U)
        mu = jnp.where(mieux, jnp.maximum(mu * 0.5, 1e-6), jnp.minimum(mu * 10.0, 1e3))
        return X, U, Ks, mu, jnp.where(mieux, Ja[i], J0)

    def resoudre(self, s0, U, tf, dacc, mu, n_iter):
        dt = self.grille(tf)
        X = self.rollout(s0, U, dt, dacc)

        def corps(c, _):
            X, U, K, mu, J = c
            return self.iteration(s0, X, U, dt, dacc, mu), None
        (X, U, K, mu, J), _ = jax.lax.scan(corps, (X, U, jnp.zeros((self.N, NU, Mo.NS)), mu, self.cout(X, U, dt)),
                                           None, length=n_iter)
        return X, U, K, mu, J

    def reechantillonner(self, U, tf_ancien, tf_nouveau, ecoule):
        """Commande constante par nœud : valeur de l'ancien plan aux instants de début des nouveaux nœuds."""
        t_anc = jnp.concatenate([jnp.zeros(1), jnp.cumsum(self.grille(tf_ancien))])
        t = ecoule + jnp.concatenate([jnp.zeros(1), jnp.cumsum(self.grille(tf_nouveau))])[:-1]
        i = jnp.clip(jnp.searchsorted(t_anc, t, side='right') - 1, 0, self.N - 1)
        return U[i]

    def choisir(self, s0, U, tf_ancien, ecoule, tf_centre, dacc, mu, n_iter, facteurs):
        def un(fct):
            tf = jnp.maximum(tf_centre * fct, self.tf_min)
            Ui = self.reechantillonner(U, tf_ancien, tf, ecoule)
            X, Uo, K, mu2, J = self.resoudre(s0, Ui, tf, dacc, mu, n_iter)
            return X, Uo, K, mu2, J, tf
        X, Uo, K, mu2, J, tf = jax.vmap(un)(facteurs)
        i = jnp.argmin(jnp.where(jnp.isfinite(J), J, jnp.inf))
        return X[i], Uo[i], K[i], mu2[i], J[i], tf[i]

    # ------------------------------------------------------------ interface contrôleur
    def tf_initial(self, s):
        return jnp.clip(2.0 * jnp.maximum(s[1], 1.0) / jnp.maximum(-s[3], 5.0), 3.0, 80.0)

    def init(self, s):
        tf0 = self.tf_initial(s)
        U0 = jnp.tile(jnp.array([0.0, 0.5]), (self.N, 1))
        fct = jnp.array([0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.4])
        X, U, K, mu, J, tf = self.choisir(s, U0, tf0, 0.0, tf0, jnp.zeros(3), jnp.full((), 1e-2), self.n_iter_init, fct)
        return dict(X=X, U=U, K=K, mu=mu, J=J, tf=tf, t_plan=jnp.zeros(()), dacc=jnp.zeros(3), s_prec=s,
                    u_somme=jnp.zeros(NU), premier=jnp.ones((), bool), k=jnp.zeros((), jnp.int32))

    def lent(self, e, s):
        p = self.p
        dt_l = self.dt_ctrl * self.n_lent
        u_moy = self.vers_commande(e['u_somme'] / self.n_lent)
        s_pred = jax.lax.fori_loop(0, self.n_lent, lambda i, s_: Mo.pas_plan(s_, u_moy, p, self.dt_ctrl, e['dacc']), e['s_prec'])
        err = jnp.array([s[2] - s_pred[2], s[3] - s_pred[3], s[5] - s_pred[5]]) / dt_l
        dacc = jnp.clip(e['dacc'] + dt_l / self.tau_dist * err, jnp.array([-3.0, -3.0, -0.2]), jnp.array([3.0, 3.0, 0.2]))
        dacc = jnp.where(e['premier'], e['dacc'], dacc)
        ecoule = e['t_plan']
        tf_c = jnp.maximum(e['tf'] - ecoule, self.tf_min)
        X, U, K, mu, J, tf = self.choisir(s, e['U'], e['tf'], ecoule, tf_c, dacc, e['mu'], self.n_iter, self.facteurs)
        return dict(e, X=X, U=U, K=K, mu=mu, J=J, tf=tf, t_plan=jnp.zeros(()), dacc=dacc, s_prec=s,
                    u_somme=jnp.zeros(NU), premier=jnp.zeros((), bool))

    def rapide(self, e, s):
        """Commande normalisée (2) : nœud courant du plan + retour d'état de Riccati (état de référence interpolé)."""
        dts = self.grille(e['tf'])
        tn = jnp.concatenate([jnp.zeros(1), jnp.cumsum(dts)])
        k = jnp.clip(jnp.searchsorted(tn, e['t_plan'], side='right') - 1, 0, self.N - 1)
        f = jnp.clip((e['t_plan'] - tn[k]) / dts[k], 0.0, 1.0)
        xb = (1 - f) * e['X'][k] + f * e['X'][k + 1]
        un = jnp.clip(e['U'][k] + e['K'][k] @ (s - xb), jnp.array([-1.0, 0.0]), jnp.array([1.0, 1.0]))
        return un, dict(e, t_plan=e['t_plan'] + self.dt_ctrl, u_somme=e['u_somme'] + un)
