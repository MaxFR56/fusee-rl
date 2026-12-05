"""MPC iLQR exécuté avec la latence d'un calculateur embarqué (comparaison « à budget de calcul égal »).

Sur l'ESP32-S3, une résolution du MPC de D (N = 20, 6 itérations iLQR, ≈ 1,6·10⁷ FLOP) prend ≈ 320 ms (hypothèse de
50 MFLOP/s effectifs), alors que la boucle lente tourne à 25 Hz (40 ms). Un MPC embarqué réel fonctionne donc ainsi :

  - à l'instant t_k il fige l'état estimé et lance une résolution, qui occupe le processeur pendant L = m périodes ;
  - la solution n'est disponible qu'en t_k + L : on applique alors le plan **décalé de son âge** (U[m:], X[m:], K[m:]),
    avec le retour d'état de Riccati à 100 Hz sur l'état courant (coût négligeable, comme dans D) ;
  - la résolution suivante démarre aussitôt (une résolution toutes les m périodes), à chaud sur le plan courant.

`MPCLatence(mpc, m)` reproduit exactement ce calendrier dans la boucle fermée vectorisée de `evaluation.simuler`
(même interface init / lent / rapide). La solution dépendant seulement des données figées en t_k, on la calcule
dès t_k et on ne l'**active** qu'en t_k + m périodes : c'est équivalent et plus simple. L'estimation de perturbation
(d_hat) est mise à jour à chaque période (coût négligeable : un pas de modèle).
m = 0 redonne le MPC de D (latence nulle, une résolution par période).

Compensation de latence (`compense=True`, pratique standard des MPC embarqués) : au lieu de résoudre depuis l'état
figé en t_k, on le prédit en t_k + L avec le modèle du MPC et la loi qui sera appliquée entre-temps (plan + retour
d'état de Riccati, m pas de modèle, coût négligeable), et le nouveau plan commence en t_k + L : il est appliqué sans décalage dès qu'il est disponible.
"""
import jax
import jax.numpy as jnp

from .controle import commun as C
from .controle import mpc as M


class MPCLatence:
    def __init__(self, mpc, m, compense=False):
        assert m >= 1, 'm = 0 : utiliser le MPC directement'
        self.mpc, self.m, self.compense = mpc, int(m), bool(compense)
        self.n_lent, self.dt_ctrl = mpc.n_lent, mpc.dt_ctrl
        self.nom = '%s, latence %d ms%s' % (mpc.nom, round(1000 * m * mpc.dt), ' compensée' if compense else '')

    @staticmethod
    def _decale(X, U, K, off):
        """Plan vu `off` périodes après son origine (dernier élément répété au-delà de l'horizon)."""
        N = U.shape[0]
        iu = jnp.clip(jnp.arange(N) + off, 0, N - 1)
        ix = jnp.clip(jnp.arange(N + 1) + off, 0, N)
        return X[ix], U[iu], K[iu]

    def init(self, xh, Vb, mode=1, p_ref=None):
        e = self.mpc.init(xh, Vb, mode, p_ref)
        # plan actif et plan en attente = solution initiale (origine : période 0)
        return dict(e, k=jnp.zeros((), jnp.int32), Xa=e['X'], Ua=e['U'], Ka=e['K'], oa=jnp.zeros((), jnp.int32),
                    Xp=e['X'], Up=e['U'], Kp=e['K'], op=jnp.zeros((), jnp.int32))

    def lent(self, etat, xh, Vb, t):
        mpc, p = self.mpc, self.mpc.p
        k = etat['k']
        s0 = M.etat_modele(xh, p)
        # 1. estimation de perturbation, à chaque période (identique à MPC.lent)
        c_moy = etat['c_somme'] / mpc.n_lent
        s_pred = M.pas_modele(etat['s_prec'], c_moy, etat['dacc'], p, mpc.dt)
        beta = mpc.dt / mpc.tau_dist
        err = jnp.concatenate([s0[3:6] - s_pred[3:6], s0[10:13] - s_pred[10:13]]) / mpc.dt
        bornes = jnp.array([1.0, 1.0, 1.0, 4.0, 4.0, 0.0]) * mpc.dacc_max
        dacc = jnp.clip(etat['dacc'] + beta * err, -bornes, bornes)
        dacc = jnp.where(etat['coupe'] | (s0[2] - mpc.zs < 0.05), etat['dacc'], dacc)
        # 2. fin d'une résolution (toutes les m périodes) : le plan en attente devient actif, une nouvelle résolution
        #    démarre sur l'état figé maintenant, à chaud sur le plan actif vu à l'instant présent
        fin = (k % self.m) == 0
        Xa = jnp.where(fin, etat['Xp'], etat['Xa'])
        Ua = jnp.where(fin, etat['Up'], etat['Ua'])
        Ka = jnp.where(fin, etat['Kp'], etat['Ka'])
        oa = jnp.where(fin, etat['op'], etat['oa'])
        Xn, Un, Kn = self._decale(Xa, Ua, Ka, k - oa)
        Tmax = 0.95 * C.poussee_max(p, Vb)
        N = Un.shape[0]
        if self.compense:
            # état prédit à l'instant d'application (t_k + L) sous la loi RÉELLEMENT appliquée pendant la résolution :
            # plan + retour d'état de Riccati (une prédiction en boucle ouverte réinjecte son erreur à chaque cycle et
            # déstabilise la boucle dès 80 ms de latence : vérifié)
            lo, hi = mpc.bornes(Tmax)
            s_al = s0.at[6:10].set(s0[6:10] * jnp.sign(jnp.dot(s0[6:10], Xn[0, 6:10]) + 1e-9))

            def f(s, i):
                c = jnp.clip(Un[i] + Kn[i] @ (s - Xn[i]), lo, hi)
                return M.pas_modele(s, c, dacc, p, mpc.dt), None
            s_res, _ = jax.lax.scan(f, s_al, jnp.clip(jnp.arange(self.m), 0, N - 1))
            U0 = Un[jnp.clip(jnp.arange(N) + self.m, 0, N - 1)]
            origine = k + self.m
        else:
            s_res, U0, origine = s0, Un, k                   # Un est déjà aligné sur l'instant présent
        Xs, Us, Ks, mu, J = mpc.resoudre(s_res, U0, dacc, etat['mode'], etat['p_ref'], Tmax, etat['mu'], mpc.n_iter)
        Xp = jnp.where(fin, Xs, etat['Xp'])
        Up = jnp.where(fin, Us, etat['Up'])
        Kp = jnp.where(fin, Ks, etat['Kp'])
        op = jnp.where(fin, origine, etat['op'])
        mu = jnp.where(fin, mu, etat['mu'])
        # 3. plan appliqué pendant cette période : le plan actif, décalé de son âge
        return dict(etat, X=Xn, U=Un, K=Kn, mu=mu, dacc=dacc, s_prec=s0, Vb=Vb, c_somme=jnp.zeros(M.NC),
                    k=k + 1, Xa=Xa, Ua=Ua, Ka=Ka, oa=oa, Xp=Xp, Up=Up, Kp=Kp, op=op)

    def rapide(self, etat, xh, Vb, t, j=0):
        return self.mpc.rapide(etat, xh, Vb, t, j)
