"""Politique amortie du MPC (volet apprentissage) : clonage de comportement puis DAgger (Ross et al., AISTATS 2011).

- `Melange` : contrôleur qui fait tourner le MPC de D (l'expert, `M.MPC`) en parallèle de la politique apprise. Il
  applique soit la commande de l'expert (itération 0, avec un bruit corrélé façon DART pour élargir la couverture),
  soit celle de l'élève (itérations DAgger), et enregistre à chaque pas de 10 ms le couple
  (caractéristiques de la politique, commande du MPC sur cet état). L'observateur de perturbation est alimenté par la
  commande réellement appliquée, comme il le serait en vol.
- `collecter` : boucle fermée vectorisée de D (`evaluation.simuler`, crochet `enregistrer`) -> jeu de données filtré
  (pas de vol avant le toucher).
- `entrainer` : régression (Huber) sur GPU, optax/Adam, mini-lots.
"""
import jax
import jax.numpy as jnp
import numpy as np
import optax

from ..controle import commun as C
from ..controle import evaluation as Ev
from ..controle import mpc as M
from . import politique as Pol


class Melange:
    nom = 'MPC + élève (DAgger)'

    def __init__(self, p, expert, params=None, eleve=False, bruit=0.0, tau_bruit=0.2, graine=0, dt_ctrl=0.01):
        self.p, self.mpc, self.params, self.eleve = p, expert, params, eleve
        self.bruit, self.tau_bruit, self.graine, self.dt_ctrl = bruit, tau_bruit, graine, dt_ctrl
        self.n_lent = expert.n_lent

    def init(self, xh, Vb, mode=1, p_ref=None):
        e = self.mpc.init(xh, Vb, mode, p_ref)
        k = jax.random.fold_in(jax.random.PRNGKey(self.graine), (jnp.abs(xh[0]) * 1e5 + jnp.abs(xh[1]) * 1e3).astype(jnp.int32))
        e.update(cle=k, ou=jnp.zeros(3), f=jnp.zeros(Pol.N_ENTREES), y=jnp.zeros(Pol.N_SORTIES))
        return e

    def lent(self, etat, xh, Vb, t):
        return self.mpc.lent(etat, xh, Vb, t)

    def rapide(self, etat, xh, Vb, t, j=0):
        p, mpc = self.p, self.mpc
        s = M.etat_modele(xh, p)
        # commande de l'expert (comme MPC.rapide : solution courante + retour d'état de Riccati à 100 Hz)
        f_ = j / mpc.n_lent
        xb = (1 - f_) * etat['X'][0] + f_ * etat['X'][1]
        s_r = s.at[6:10].set(s[6:10] * jnp.sign(jnp.dot(s[6:10], xb[6:10]) + 1e-9))
        Tmax = 0.95 * C.poussee_max(p, Vb)
        lo, hi = mpc.bornes(Tmax)
        du = etat['K'][0] @ (s_r - xb) if mpc.retour_etat else jnp.zeros(M.NC)
        c_mpc = jnp.clip(etat['U'][0] + du, lo, hi)[0:3]
        f = Pol.caracteristiques(s, etat['dacc'], Vb, p)
        if self.eleve:
            c = Pol.sortie_vers_commande(Pol.appliquer(self.params, f), p, Tmax)
        else:
            c = c_mpc
        # bruit corrélé (Ornstein-Uhlenbeck) sur la commande appliquée, étiquette = commande propre de l'expert
        k1, k2 = jax.random.split(etat['cle'])
        a = self.dt_ctrl / self.tau_bruit
        ou = etat['ou'] * (1 - a) + jnp.sqrt(2 * a) * jax.random.normal(k2, (3,))
        mg = p['masse'] * p['gravite']
        echelle = jnp.array([p['cardan_course_cmd'], p['cardan_course_cmd'], mg])
        c = jnp.clip(c + self.bruit * echelle * ou, lo[0:3], hi[0:3])
        etat = dict(etat, cle=k1, ou=ou, f=f, y=Pol.commande_vers_sortie(c_mpc, p))
        return Pol.appliquer_commande(p, etat, xh, Vb, c, self.dt_ctrl)


def enregistrer(cs, xh, Vb):
    return dict(f=cs['f'], y=cs['y'])


def collecter(ctrl, scen, p_nom, plages, pas=2):
    """Boucle fermée + enregistrement. Renvoie (F (n, 28), Y (n, 3), métriques par épisode)."""
    m, tr = Ev.simuler(ctrl, scen, p_nom, plages, enregistrer=enregistrer, pas_trace=pas)
    a = tr['actif'].reshape(-1)
    F = tr['f'].reshape(-1, Pol.N_ENTREES)[a]
    Y = tr['y'].reshape(-1, Pol.N_SORTIES)[a]
    ok = np.all(np.isfinite(F), 1) & np.all(np.isfinite(Y), 1)
    return F[ok], Y[ok], m


def normalisation(F):
    mu = F.mean(0)
    sig = F.std(0) + 1e-3
    return jnp.asarray(mu, jnp.float32), jnp.asarray(sig, jnp.float32)


def entrainer(params, F, Y, epochs=20, lr=1e-3, lot=4096, graine=0, poids=(1.0, 1.0, 1.0), delta=0.1, verbeux=True):
    """Régression de la commande de l'expert (perte de Huber par composante, poids par sortie). params : dict(couches,
    mu, sigma) ; seules les couches sont apprises. Renvoie (params, historique des pertes)."""
    F = jnp.asarray(F, jnp.float32)
    Y = jnp.asarray(Y, jnp.float32)
    n = F.shape[0]
    n_lots = max(n // lot, 1)
    w = jnp.asarray(poids)
    sched = optax.cosine_decay_schedule(lr, epochs * n_lots, alpha=0.05)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(sched))
    couches = params['couches']
    st = opt.init(couches)
    mu, sig = params['mu'], params['sigma']

    def perte(c, f, y):
        pred = Pol.mlp(c, (f - mu) / sig)
        return jnp.mean(jnp.sum(w * optax.huber_loss(pred, y, delta=delta), -1)) / delta

    @jax.jit
    def epoque(c, st, k):
        perm = jax.random.permutation(k, n)[:n_lots * lot].reshape(n_lots, lot)

        def pas(car, idx):
            c, st = car
            l, g = jax.value_and_grad(perte)(c, F[idx], Y[idx])
            u, st = opt.update(g, st, c)
            return (optax.apply_updates(c, u), st), l
        (c, st), ls = jax.lax.scan(pas, (c, st), perm)
        return c, st, ls.mean()

    hist = []
    k = jax.random.PRNGKey(graine)
    for ep in range(epochs):
        k, kk = jax.random.split(k)
        couches, st, l = epoque(couches, st, kk)
        hist.append(float(l))
        if verbeux and (ep % 5 == 0 or ep == epochs - 1):
            print('   époque %3d  perte %.5f' % (ep, hist[-1]), flush=True)
    return dict(params, couches=couches), hist


def erreur_imitation(params, F, Y):
    pred = jax.vmap(lambda f: Pol.appliquer(params, f))(jnp.asarray(F))
    return np.asarray(jnp.sqrt(jnp.mean((pred - jnp.asarray(Y)) ** 2, 0)))
