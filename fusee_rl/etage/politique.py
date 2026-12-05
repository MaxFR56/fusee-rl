"""Politique amortie de l'étage (premier modèle de l'étage) : même recette que pour le démonstrateur.

Entrées (16) : état de navigation mesuré (sans dimension), observateur de perturbation (accélérations non expliquées
par le modèle nominal, 25 Hz → ici 10 Hz, filtre de 1 s : la MÉMOIRE de la politique), marges de freinage
(vitesse de la courbe de freinage à 5 m/s², rapport h / |v_z|). Sortie (2) : u normalisée [δ_c / δ_max, (T_c − T_min) /
(T_max − T_min)] comme l'expert. DAgger : `Melange` (l'expert hiérarchique étiquette, l'élève ou l'expert pilote).
"""
import jax
import jax.numpy as jnp

from ..rl import politique as Pol
from . import modele as Mo

N_ENTREES, N_SORTIES = 16, 2


def caracteristiques(s, dacc, p):
    h = jnp.maximum(s[1], 0.0)
    courbe = jnp.sqrt(0.7 ** 2 + 2 * 5.0 * h)
    return jnp.array([s[0] / 100.0, s[1] / 1000.0, jnp.log1p(h) / 4.0, s[2] / 30.0, s[3] / 100.0, s[4] / 0.3,
                      s[5] / 0.1, s[6] / p['delta_max'], (s[7] - p['T_min']) / (p['T_max'] - p['T_min']),
                      (s[8] - 3500.0) / 500.0, dacc[0] / 3.0, dacc[1] / 3.0, dacc[2] / 0.1,
                      (courbe + s[3]) / 30.0, jnp.clip(h / jnp.maximum(-s[3], 1.0), 0.0, 60.0) / 30.0,
                      jnp.tanh(s[0] / 10.0)])


def maj_perturbation(e, s, p, dt_l, n_lent, tau=1.0):
    u_moy = e['u_somme'] / n_lent
    u = jnp.array([u_moy[0] * p['delta_max'], p['T_min'] + u_moy[1] * (p['T_max'] - p['T_min'])])
    s_pred = jax.lax.fori_loop(0, n_lent, lambda i, s_: Mo.pas_plan(s_, u, p, dt_l / n_lent, e['dacc']), e['s_prec'])
    err = jnp.array([s[2] - s_pred[2], s[3] - s_pred[3], s[5] - s_pred[5]]) / dt_l
    dacc = jnp.clip(e['dacc'] + dt_l / tau * err, jnp.array([-3.0, -3.0, -0.2]), jnp.array([3.0, 3.0, 0.2]))
    return jnp.where(e['premier'], e['dacc'], dacc)


class PolitiqueEtage:
    nom = 'politique amortie (étage)'

    def __init__(self, p, params, dt_ctrl=0.05, n_lent=2):
        self.p, self.params, self.dt_ctrl, self.n_lent = p, params, dt_ctrl, n_lent

    def init(self, s):
        return dict(dacc=jnp.zeros(3), s_prec=s, u_somme=jnp.zeros(2), premier=jnp.ones((), bool))

    def lent(self, e, s):
        dacc = maj_perturbation(e, s, self.p, self.dt_ctrl * self.n_lent, self.n_lent)
        return dict(e, dacc=dacc, s_prec=s, u_somme=jnp.zeros(2), premier=jnp.zeros((), bool))

    def rapide(self, e, s):
        f = caracteristiques(s, e['dacc'], self.p)
        un = jnp.clip(Pol.appliquer(self.params, f), jnp.array([-1.0, 0.0]), jnp.array([1.0, 1.0]))
        return un, dict(e, u_somme=e['u_somme'] + un)


class Melange:
    """Expert hiérarchique + élève : applique l'un ou l'autre (+ bruit corrélé DART), enregistre (entrées de
    l'élève, commande de l'expert). Les deux observateurs de perturbation voient la commande réellement appliquée."""
    nom = 'expert + élève (DAgger, étage)'

    def __init__(self, p, expert, params=None, eleve=False, bruit=0.0, tau_bruit=0.5, graine=0):
        self.p, self.x, self.params, self.eleve, self.bruit, self.tau_bruit = p, expert, params, eleve, bruit, tau_bruit
        self.graine, self.n_lent, self.dt_ctrl = graine, expert.n_lent, expert.dt_ctrl
        self.pol = PolitiqueEtage(p, params, expert.dt_ctrl, expert.n_lent)

    def init(self, s):
        k = jax.random.fold_in(jax.random.PRNGKey(self.graine), (jnp.abs(s[0]) * 1e3 + jnp.abs(s[1])).astype(jnp.int32))
        return dict(x=self.x.init(s), pol=self.pol.init(s), cle=k, ou=jnp.zeros(2), f=jnp.zeros(N_ENTREES), y=jnp.zeros(2))

    def lent(self, e, s):
        return dict(e, x=self.x.lent(e['x'], s), pol=self.pol.lent(e['pol'], s))

    def rapide(self, e, s):
        p = self.p
        ux, ex = self.x.rapide(e['x'], s)
        f = caracteristiques(s, e['pol']['dacc'], p)
        if self.eleve:
            u = jnp.clip(Pol.appliquer(self.params, f), jnp.array([-1.0, 0.0]), jnp.array([1.0, 1.0]))
        else:
            u = ux
        k1, k2 = jax.random.split(e['cle'])
        a = self.dt_ctrl / self.tau_bruit
        ou = e['ou'] * (1 - a) + jnp.sqrt(2 * a) * jax.random.normal(k2, (2,))
        u = jnp.clip(u + self.bruit * ou, jnp.array([-1.0, 0.0]), jnp.array([1.0, 1.0]))
        # observateur de l'expert : commande de guidage équivalente à la commande appliquée (direction réelle, poussée)
        if self.eleve or self.bruit > 0:
            v_app = jnp.array([(s[4] + s[6]) / self.x.phi_max, u[1]])
            ex = dict(ex, u_somme=e['x']['u_somme'] + v_app)
        ep = dict(e['pol'], u_somme=e['pol']['u_somme'] + u)
        return u, dict(e, x=ex, pol=ep, cle=k1, ou=ou, f=f, y=ux)


def enregistrer(e, s, u):
    return dict(f=e['f'], y=e['y'])
