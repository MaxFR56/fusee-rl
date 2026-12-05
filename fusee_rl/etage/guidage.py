"""Expert hiérarchique de l'étage (architecture de Lee & Lee 2023 / Carradori 2024 : guidage + suivi d'attitude).

1. Guidage (MPC iLQR JAX, 5 Hz) sur un modèle POINT MATÉRIEL à masse variable : g = [x, z, v_x, v_z, m, φ_prec],
   commande v = [φ / φ_max, (T − T_min) / (T_max − T_min)] (direction et module de la poussée), T_min ≤ T ≤ T_max,
   |φ| ≤ 25° ; coût = ergols + vitesse de rotation de la poussée (le corps et le cardan sont lents) + contraintes
   molles (sol) + terminal fort ; durée de vol libre : 3 durées candidates optimisées en parallèle, la meilleure gardée
   (recherche unidimensionnelle de t_f) ; perturbation d'accélération estimée en ligne (comme le MPC de D).
2. Suivi (20 Hz) : retour d'état de Riccati du guidage -> (φ_d, T_c) ; attitude PD θ -> θ_d = φ_d, moment demandé
   converti en angle de cardan par inversion de J ω' = −l T sin δ (paramètres nominaux).
Interface : init(s) / lent(e, s) / rapide(e, s) -> (u normalisée [δ_c / δ_max, (T_c − T_min) / (T_max − T_min)], e).
"""
import jax
import jax.numpy as jnp

from . import modele as Mo

NG, NV = 7, 2


class Poids:
    fuel = 1.0          # par seconde à T_max
    dphi = 0.5          # ((φ_c − φ_a) / 5°)^2 par seconde : consigne proche de la direction actuelle (rotation lente)
    phi = 0.02          # (φ / 10°)^2 par seconde
    sol = 100.0
    terminal = 200.0
    ech_term = (3.0, 0.5, 0.5, 0.5, 1.0)       # x (m), z (m), vx, vz + 0,5 (m/s), φ (°)


class GuidageEtage:
    nom = 'guidage iLQR + attitude (étage)'

    def __init__(self, p, N=40, n_sub=2, n_iter=3, n_iter_init=30, dt_ctrl=0.05, n_lent=2, tau_dist=1.0,
                 facteurs=(0.9, 0.96, 1.0, 1.04, 1.1), w=Poids, tf_min=1.5, phi_max_deg=25.0, att=(1.0, 1.6),
                 tau_phi=1.2, marge_T=0.85, a_frein=5.0, h_term=40.0, k_term=(0.1, 0.5), phi_haut=6.0, phi_bas=2.5,
                 h_vert=3.0, h_courbe=None):
        self.p, self.N, self.n_sub, self.n_iter, self.n_iter_init = p, N, n_sub, n_iter, n_iter_init
        self.dt_ctrl, self.n_lent, self.tau_dist, self.w, self.tf_min = dt_ctrl, n_lent, tau_dist, w, tf_min
        self.facteurs = jnp.array(facteurs)
        self.phi_max = jnp.radians(phi_max_deg)
        self.kp, self.kd = att
        self.alphas = jnp.array([1.0, 0.5, 0.25, 0.1])
        self.tau_phi, self.a_frein, self.h_term = tau_phi, a_frein, h_term
        self.k_term, self.phi_haut, self.phi_bas, self.h_vert = k_term, phi_haut, phi_bas, h_vert
        # h_courbe (v2, ajouté APRÈS l'évaluation non vue de la v1 : voir docs/apprentissage.md §6) : la courbe de freinage
        # ne déclenche la phase terminale que sous h_courbe (v1 : partout, ce qui la déclenche dès 1 500-2 500 m quand
        # la descente initiale dépasse 122-158 m/s)
        self.h_courbe = float('inf') if h_courbe is None else h_courbe
        self.lo, self.hi = jnp.array([-1.0, 0.0]), jnp.array([1.0, marge_T])

    # ------------------------------------------------------------ modèle point matériel
    def poussee(self, v):
        p = self.p
        return v[0] * self.phi_max, p['T_min'] + v[1] * (p['T_max'] - p['T_min'])

    def deriv_pm(self, y, phi, T, dacc):
        """Translation (x, z, vx, vz, m) sous une poussée T dans la direction φ."""
        p = self.p
        vx, vz, m = y[2], y[3], y[4]
        b = jnp.array([jnp.sin(phi), jnp.cos(phi)])
        vr = jnp.array([vx, vz])
        va = jnp.dot(vr, b)
        vl = vr - va * b
        Fd = -0.5 * p['rho'] * (p['CdA_ax'] * jnp.abs(va) * va * b + p['CdA_lat'] * jnp.linalg.norm(vl) * vl)
        acc = (T * b + Fd) / m + jnp.array([0.0, -p['g']]) + dacc
        return jnp.array([vx, vz, acc[0], acc[1], -T / (p['isp'] * p['g0'])])

    def pas_noeud(self, g, v, dt, dacc):
        """g = [x, z, vx, vz, m, φ_a, T_a] : direction et module RÉELS de la poussée suivent la commande avec les retards
        de la boucle d'attitude (τ_φ) et du moteur (τ_T), intégrés exactement ; translation par RK4 (actionneurs tenus
        à leur valeur moyenne sur le sous-pas)."""
        p = self.p
        phic, Tc = self.poussee(v)
        h = dt / self.n_sub

        def sous(i, g):
            ef, eT = jnp.exp(-h / self.tau_phi), jnp.exp(-h / p['tau_T'])
            phi2 = phic + (g[5] - phic) * ef
            T2 = Tc + (g[6] - Tc) * eT
            phim, Tm = 0.5 * (g[5] + phi2), 0.5 * (g[6] + T2)
            y = g[0:5]
            k1 = self.deriv_pm(y, phim, Tm, dacc)
            k2 = self.deriv_pm(y + 0.5 * h * k1, phim, Tm, dacc)
            k3 = self.deriv_pm(y + 0.5 * h * k2, phim, Tm, dacc)
            k4 = self.deriv_pm(y + h * k3, phim, Tm, dacc)
            y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            return jnp.concatenate([y, jnp.array([phi2, T2])])
        return jax.lax.fori_loop(0, self.n_sub, sous, g)

    # ------------------------------------------------------------ coût
    def residus(self, g, v, dt):
        w, p = self.w, self.p
        phi, T = self.poussee(v)
        return jnp.array([jnp.sqrt(w.fuel * dt * T / p['T_max']),
                          jnp.sqrt(w.dphi * dt) * (phi - g[5]) / jnp.radians(5.0),
                          jnp.sqrt(w.phi * dt) * phi / jnp.radians(10.0),
                          jnp.sqrt(w.sol) * jnp.minimum(g[1], 0.0)])

    def residus_term(self, g):
        e = self.w.ech_term
        return jnp.sqrt(self.w.terminal) * jnp.array([g[0] / e[0], g[1] / e[1], g[2] / e[2], (g[3] + 0.5) / e[3],
                                                      g[5] / jnp.radians(e[4])])

    def cout(self, G, V, dt):
        rk = jax.vmap(lambda g, v: self.residus(g, v, dt))(G[:-1], V)
        return 0.5 * jnp.sum(rk ** 2) + 0.5 * jnp.sum(self.residus_term(G[-1]) ** 2)

    def rollout(self, g0, V, dt, dacc):
        def f(g, v):
            g2 = self.pas_noeud(g, v, dt, dacc)
            return g2, g2
        _, Gs = jax.lax.scan(f, g0, V)
        return jnp.concatenate([g0[None], Gs], 0)

    def iteration(self, g0, G, V, dt, dacc, mu):
        lo, hi = self.lo, self.hi
        fs = lambda g, v: self.pas_noeud(g, v, dt, dacc)
        A = jax.vmap(jax.jacfwd(fs, 0))(G[:-1], V)
        B = jax.vmap(jax.jacfwd(fs, 1))(G[:-1], V)
        res = lambda g, v: self.residus(g, v, dt)
        r = jax.vmap(res)(G[:-1], V)
        Js = jax.vmap(jax.jacfwd(res, 0))(G[:-1], V)
        Ju = jax.vmap(jax.jacfwd(res, 1))(G[:-1], V)
        rN = self.residus_term(G[-1])
        JN = jax.jacfwd(self.residus_term)(G[-1])
        Vx, Vxx = JN.T @ rN, JN.T @ JN

        def arriere(c, k):
            Vx, Vxx = c
            Qx = Js[k].T @ r[k] + A[k].T @ Vx
            Qu = Ju[k].T @ r[k] + B[k].T @ Vx
            Qxx = Js[k].T @ Js[k] + A[k].T @ Vxx @ A[k]
            Quu = Ju[k].T @ Ju[k] + B[k].T @ Vxx @ B[k] + mu * jnp.eye(NV)
            Qux = Ju[k].T @ Js[k] + B[k].T @ Vxx @ A[k]
            kk = -jnp.linalg.solve(Quu, Qu)
            KK = -jnp.linalg.solve(Quu, Qux)
            libre = ~(((V[k] <= lo + 1e-6) & (kk < 0)) | ((V[k] >= hi - 1e-6) & (kk > 0)))
            kk = jnp.where(libre, kk, 0.0)
            KK = jnp.where(libre[:, None], KK, 0.0)
            Vx = Qx + KK.T @ Quu @ kk + KK.T @ Qu + Qux.T @ kk
            Vxx = Qxx + KK.T @ Quu @ KK + KK.T @ Qux + Qux.T @ KK
            return (Vx, 0.5 * (Vxx + Vxx.T)), (kk, KK)

        _, (ks, Ks) = jax.lax.scan(arriere, (Vx, Vxx), jnp.arange(self.N - 1, -1, -1))
        ks, Ks = ks[::-1], Ks[::-1]

        def avant(alpha):
            def f(g, k):
                v = jnp.clip(V[k] + alpha * ks[k] + Ks[k] @ (g - G[k]), lo, hi)
                g2 = self.pas_noeud(g, v, dt, dacc)
                return g2, (g2, v)
            _, (Gs, Vs) = jax.lax.scan(f, g0, jnp.arange(self.N))
            Gn = jnp.concatenate([g0[None], Gs], 0)
            return Gn, Vs, self.cout(Gn, Vs, dt)

        Ga, Va, Ja = jax.vmap(avant)(self.alphas)
        J0 = self.cout(G, V, dt)
        i = jnp.argmin(jnp.where(jnp.isfinite(Ja), Ja, jnp.inf))
        mieux = Ja[i] < J0
        G = jnp.where(mieux, Ga[i], G)
        V = jnp.where(mieux, Va[i], V)
        mu = jnp.where(mieux, jnp.maximum(mu * 0.5, 1e-6), jnp.minimum(mu * 10.0, 1e3))
        return G, V, Ks, mu, jnp.where(mieux, Ja[i], J0)

    def resoudre(self, g0, V, tf, dacc, mu, n_iter):
        dt = tf / self.N
        G = self.rollout(g0, V, dt, dacc)

        def corps(c, _):
            G, V, K, mu, J = c
            return self.iteration(g0, G, V, dt, dacc, mu), None
        (G, V, K, mu, J), _ = jax.lax.scan(corps, (G, V, jnp.zeros((self.N, NV, NG)), mu, self.cout(G, V, dt)),
                                           None, length=n_iter)
        return G, V, K, mu, J

    def reechantillonner(self, V, tf_anc, tf_nouv, ecoule):
        t = ecoule + jnp.arange(self.N) * tf_nouv / self.N
        i = jnp.clip(jnp.floor(t / (tf_anc / self.N)).astype(jnp.int32), 0, self.N - 1)
        return V[i]

    def choisir(self, g0, V, tf_anc, ecoule, tf_c, dacc, mu, n_iter, facteurs):
        def un(f):
            tf = jnp.maximum(tf_c * f, self.tf_min)
            G, Vo, K, mu2, J = self.resoudre(g0, self.reechantillonner(V, tf_anc, tf, ecoule), tf, dacc, mu, n_iter)
            return G, Vo, K, mu2, J, tf
        G, Vo, K, mu2, J, tf = jax.vmap(un)(facteurs)
        i = jnp.argmin(jnp.where(jnp.isfinite(J), J, jnp.inf))
        return G[i], Vo[i], K[i], mu2[i], J[i], tf[i]

    # ------------------------------------------------------------ interface contrôleur
    def etat_g(self, s, phi_prec=None):
        return jnp.array([s[0], s[1], s[2], s[3], s[8], s[4] + s[6], s[7]])

    def init(self, s):
        tf0 = jnp.clip(2.0 * jnp.maximum(s[1], 1.0) / jnp.maximum(-s[3], 5.0), 3.0, 80.0)
        V0 = jnp.tile(jnp.array([0.0, 0.3]), (self.N, 1))
        phi0 = s[4] + s[6]
        fct = jnp.array([0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.15, 1.3])
        G, V, K, mu, J, tf = self.choisir(self.etat_g(s, phi0), V0, tf0, 0.0, tf0, jnp.zeros(2), jnp.full((), 1e-2),
                                          self.n_iter_init, fct)
        return dict(G=G, V=V, K=K, mu=mu, J=J, tf=tf, t_plan=jnp.zeros(()), dacc=jnp.zeros(2), s_prec=s,
                    u_somme=jnp.zeros(NV), premier=jnp.ones((), bool), phi_c=phi0, terminal=jnp.zeros((), bool))

    def lent(self, e, s):
        p = self.p
        dt_l = self.dt_ctrl * self.n_lent
        # perturbation : vitesse mesurée − prédite (point matériel, poussée moyenne réellement commandée)
        vv = e['u_somme'] / self.n_lent                      # commande de guidage moyenne (φ_c, T_c normalisées)
        g_pred = self.pas_noeud(self.etat_g(e['s_prec']), vv, dt_l, e['dacc'])
        err = jnp.array([s[2] - g_pred[2], s[3] - g_pred[3]]) / dt_l
        dacc = jnp.clip(e['dacc'] + dt_l / self.tau_dist * err, -3.0, 3.0)
        dacc = jnp.where(e['premier'], e['dacc'], dacc)
        ec = e['t_plan']
        tf_c = jnp.maximum(e['tf'] - ec, self.tf_min)
        G, V, K, mu, J, tf = self.choisir(self.etat_g(s, e['phi_c']), e['V'], e['tf'], ec, tf_c, dacc, e['mu'],
                                          self.n_iter, self.facteurs)
        return dict(e, G=G, V=V, K=K, mu=mu, J=J, tf=tf, t_plan=jnp.zeros(()), dacc=dacc, s_prec=s,
                    u_somme=jnp.zeros(NV), premier=jnp.zeros((), bool))

    def rapide(self, e, s):
        p = self.p
        dt_n = e['tf'] / self.N
        kf = e['t_plan'] / dt_n
        k = jnp.clip(jnp.floor(kf).astype(jnp.int32), 0, self.N - 1)
        f = jnp.clip(kf - k, 0.0, 1.0)
        gb = (1 - f) * e['G'][k] + f * e['G'][k + 1]
        g = self.etat_g(s, e['phi_c'])
        v = jnp.clip(e['V'][k] + e['K'][k] @ (g - gb), self.lo, jnp.array([1.0, 1.0]))
        phi_d, T = self.poussee(v)
        # phase terminale (verrouillée) : profil de freinage à décélération constante v_z = −sqrt(2 a h), poussée asservie,
        # petite correction horizontale bornée, attitude ramenée vers la verticale (exigence θ ≤ 3° au toucher)
        h = jnp.maximum(s[1], 0.0)
        term = e['terminal'] | (h < self.h_term) | ((-s[3] >= jnp.sqrt(2 * self.a_frein * h)) & (h < self.h_courbe))
        vz_ref = -jnp.sqrt(0.7 ** 2 + 2 * self.a_frein * h)          # 0,7 m/s au contact : jamais d'arrêt au-dessus du sol (T_min > poids)
        a_z = self.a_frein + 2.0 * (vz_ref - s[3])
        T_t = s[8] * (p['g'] + a_z) / jnp.maximum(jnp.cos(s[4] + s[6]), 0.8)
        lim = jnp.radians(jnp.where(h < self.h_vert, self.phi_bas, self.phi_haut))
        phi_t = jnp.clip(-(self.k_term[0] * s[0] + self.k_term[1] * s[2]) / p['g'], -lim, lim)
        phi_d = jnp.where(term, phi_t, phi_d)
        T = jnp.where(term, jnp.clip(T_t, p['T_min'], p['T_max']), T)
        v = jnp.where(term, jnp.array([phi_d / self.phi_max, (T - p['T_min']) / (p['T_max'] - p['T_min'])]), v)
        # attitude : θ -> θ_d = φ_d (poussée alignée), moment -> cardan (inversion nominale)
        l, J = Mo.bras_inertie(p, s[8])
        alpha = self.kp * (phi_d - s[4]) - self.kd * s[5]
        sd = jnp.clip(-alpha * J / (l * jnp.maximum(s[7], p['T_min'])), -jnp.sin(p['delta_max']), jnp.sin(p['delta_max']))
        un = jnp.array([jnp.arcsin(sd) / p['delta_max'], v[1]])
        return un, dict(e, t_plan=e['t_plan'] + self.dt_ctrl, u_somme=e['u_somme'] + v, phi_c=phi_d, terminal=term)
