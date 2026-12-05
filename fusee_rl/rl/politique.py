"""Politique apprise d'atterrissage (volet apprentissage) : caractéristiques d'entrée, réseau, contrôleur au format de D.

Ce que voit la politique (mêmes informations que le MPC, rien de plus) :
- l'état estimé par l'estimateur commun (`estimateur.py`) ramené au modèle réduit du MPC s = [p, v, q, w, d, T] ;
- l'**estimation de perturbation** d_hat (accélérations linéaire et angulaire non expliquées par le modèle nominal),
  calculée EXACTEMENT comme dans `MPC.lent` (25 Hz, filtre de 1 s) : c'est la **mémoire** de la politique (sans elle,
  le MPC tombe de 93 à 68 % sur V ; une politique sans mémoire ne peut pas annuler un balourd, leçon du pendule) ;
- la tension batterie (poussée maximale disponible) et la référence de la tâche commune à toutes les méthodes
  (vitesse de référence, inclinaison permise), qui sont des fonctions explicites de l'état.

Invariance en lacet : la tâche et la dynamique sont symétriques autour de la verticale ; on exprime les vecteurs du
monde dans le repère H tourné du cap ψ de la fusée (axe x_B projeté), les grandeurs du corps (w, cardan) restant en
axes corps. Le réseau n'a donc pas à apprendre la rotation de cap (aucune information perdue).

Sortie (3) : c = [δx_c / course, δy_c / course, T_c / (m g) − 1] (commande du MPC avant écrêtage), à 100 Hz. Le PI de
roulis, le mixeur et la logique de toucher restent ceux de D (communs à toutes les méthodes).
"""
import jax
import jax.numpy as jnp
import numpy as np

from .. import dynamique as dy
from ..controle import commun as C
from ..controle import mpc as M
from ..controle.baselines import etat_commun, logique_toucher

N_ENTREES = 28
N_SORTIES = 3


# ======================================================================= observateur de perturbation (copie de MPC.lent)
def maj_perturbation(etat, s0, p, dt=0.04, tau=1.0, dacc_max=2.5, n_lent=4):
    """d_hat <- d_hat + (dt / tau) (vitesses mesurées − prédites par le modèle nominal sur la dernière période) / dt.
    Identique à `MPC.lent` (mêmes bornes, gel au sol et après coupure)."""
    zs = C.hauteur_cdg_au_sol(p)
    c_moy = etat['c_somme'] / n_lent
    s_pred = M.pas_modele(etat['s_prec'], c_moy, etat['dacc'], p, dt)
    err = jnp.concatenate([s0[3:6] - s_pred[3:6], s0[10:13] - s_pred[10:13]]) / dt
    bornes = jnp.array([1.0, 1.0, 1.0, 4.0, 4.0, 0.0]) * dacc_max
    dacc = jnp.clip(etat['dacc'] + dt / tau * err, -bornes, bornes)
    return jnp.where(etat['coupe'] | (s0[2] - zs < 0.05), etat['dacc'], dacc)


# ======================================================================= caractéristiques
def caracteristiques(s, dacc, Vb, p):
    """(28,) entrées sans dimension, invariantes en lacet. s : état du modèle réduit (16), dacc (6), Vb (V)."""
    zs = C.hauteur_cdg_au_sol(p)
    mg = p['masse'] * p['gravite']
    q = s[6:10] / jnp.linalg.norm(s[6:10])
    R = dy.quat_rot(q)
    psi = jnp.arctan2(R[1, 0], R[0, 0])
    c, sn = jnp.cos(psi), jnp.sin(psi)
    RzT = jnp.array([[c, sn, 0.0], [-sn, c, 0.0], [0.0, 0.0, 1.0]])
    pH = RzT @ s[0:3]
    vH = RzT @ s[3:6]
    b3H = RzT @ R[:, 2]
    h = s[2] - zs
    dxy = jnp.sqrt(jnp.sum(s[0:2] ** 2) + 1e-4)
    vxy = jnp.sqrt(jnp.sum(s[3:5] ** 2) + 1e-4)
    k_pos, vmax = 0.9, C.Tache.v_h_max
    vref_xy = -k_pos * s[0:2] / jnp.sqrt(1.0 + (k_pos * dxy / vmax) ** 2)
    vref = jnp.concatenate([vref_xy, C.vz_reference(h, dxy, vxy)[None]])
    vrefH = RzT @ vref
    th = C.incl_max_hauteur(h)
    dl = RzT @ dacc[0:3]
    Tmax = 0.95 * C.poussee_max(p, Vb)
    course = p['cardan_course_cmd']
    return jnp.concatenate([
        pH[0:2] / 10.0, jnp.array([h / 10.0, jnp.log1p(jnp.maximum(h, 0.0))]),
        vH / 3.0, b3H, s[10:13] / 2.0, s[13:15] / course, jnp.array([s[15] / mg - 1.0]),
        dl / 2.5, dacc[3:5] / 10.0,
        (vrefH - vH) / 3.0, jnp.array([th / C.Tache.incl_max, Tmax / mg - 2.0, dxy / 10.0, vxy / 3.0]),
    ])


# ======================================================================= réseau (MLP tanh, déployable en C sur l'ESP32)
def init_mlp(key, cache=(64, 64), n_in=N_ENTREES, n_out=N_SORTIES, gain_sortie=0.01):
    tailles = (n_in,) + tuple(cache) + (n_out,)
    ks = jax.random.split(key, len(tailles) - 1)
    couches = []
    for i in range(len(tailles) - 1):
        g = gain_sortie if i == len(tailles) - 2 else np.sqrt(2.0)
        w = jax.nn.initializers.orthogonal(g)(ks[i], (tailles[i], tailles[i + 1]), jnp.float32)
        couches.append(dict(w=w, b=jnp.zeros(tailles[i + 1])))
    return couches


def mlp(couches, x):
    for c in couches[:-1]:
        x = jnp.tanh(x @ c['w'] + c['b'])
    return x @ couches[-1]['w'] + couches[-1]['b']


def appliquer(params, f):
    """params = dict(couches, mu, sigma) ; f : caractéristiques brutes -> sortie normalisée (3)."""
    return mlp(params['couches'], (f - params['mu']) / params['sigma'])


def sortie_vers_commande(y, p, Tmax):
    """Sortie du réseau -> commande du modèle (δx_c, δy_c, T_c), écrêtée aux bornes du MPC."""
    course = p['cardan_course_cmd']
    mg = p['masse'] * p['gravite']
    c = jnp.array([y[0] * course, y[1] * course, (y[2] + 1.0) * mg])
    lo = jnp.array([-course, -course, 0.15 * mg])
    hi = jnp.array([course, course, Tmax])
    return jnp.clip(c, lo, hi)


def commande_vers_sortie(c, p):
    course = p['cardan_course_cmd']
    mg = p['masse'] * p['gravite']
    return jnp.array([c[0] / course, c[1] / course, c[2] / mg - 1.0])


def n_flop(params):
    """Opérations flottantes d'une inférence (multiplications-additions x 2 + normalisation + tanh comptée 20 FLOP)."""
    fl = 2 * N_ENTREES
    for c in params['couches']:
        a, b = c['w'].shape
        fl += 2 * a * b + b
    fl += 20 * sum(c['w'].shape[1] for c in params['couches'][:-1])
    return int(fl)


def n_parametres(params):
    return int(sum(c['w'].size + c['b'].size for c in params['couches']))


# ======================================================================= contrôleur (interface init / lent / rapide de D)
class Politique:
    """Politique amortie (ou PPO) au format des contrôleurs de D : 100 Hz, observateur de perturbation à 25 Hz."""
    nom = 'politique apprise'
    n_lent = 4

    def __init__(self, p, params, nom=None, dt_ctrl=0.01):
        self.p, self.params, self.dt_ctrl = p, params, dt_ctrl
        if nom:
            self.nom = nom

    def init(self, xh, Vb, mode=1, p_ref=None):
        e = etat_commun(xh, Vb, mode, p_ref)
        s0 = M.etat_modele(xh, self.p)
        e.update(dacc=jnp.zeros(6), s_prec=s0, c_somme=jnp.zeros(M.NC), premier=jnp.ones((), bool))
        return e

    def lent(self, etat, xh, Vb, t):
        s0 = M.etat_modele(xh, self.p)
        dacc = maj_perturbation(etat, s0, self.p, dt=self.dt_ctrl * self.n_lent, n_lent=self.n_lent)
        dacc = jnp.where(etat['premier'], etat['dacc'], dacc)
        return dict(etat, dacc=dacc, s_prec=s0, c_somme=jnp.zeros(M.NC), premier=jnp.zeros((), bool))

    def commande(self, etat, xh, Vb):
        p = self.p
        s = M.etat_modele(xh, p)
        f = caracteristiques(s, etat['dacc'], Vb, p)
        y = appliquer(self.params, f)
        return sortie_vers_commande(y, p, 0.95 * C.poussee_max(p, Vb)), f

    def rapide(self, etat, xh, Vb, t, j=0):
        c, _ = self.commande(etat, xh, Vb)
        return appliquer_commande(self.p, etat, xh, Vb, c, self.dt_ctrl)


def appliquer_commande(p, etat, xh, Vb, c, dt):
    """Commande du modèle (δx_c, δy_c, T_c) -> action de l'environnement : PI de roulis, mixeur et logique de toucher
    communs (comme MPC.rapide). Met à jour la somme des commandes appliquées (observateur de perturbation)."""
    Mz, il = C.couple_lacet(p, xh, etat['int_lacet'], dt)
    gaz = C.mixeur(p, c[2], Mz, Vb)
    course = p['cardan_course_cmd']
    action = jnp.concatenate([c[0:2] / course, gaz])
    c4 = jnp.concatenate([c, Mz[None]])
    etat = dict(etat, int_lacet=il, Vb=Vb, c_somme=etat['c_somme'] + c4)
    return logique_toucher(p, etat, xh, c[2], action, dt)


# ======================================================================= sauvegarde
def sauver(chemin, params, meta=None):
    d = {'mu': np.asarray(params['mu']), 'sigma': np.asarray(params['sigma'])}
    for i, c in enumerate(params['couches']):
        d['w%d' % i] = np.asarray(c['w'])
        d['b%d' % i] = np.asarray(c['b'])
    if meta is not None:
        import json
        d['meta'] = np.array(json.dumps(meta, ensure_ascii=False))
    np.savez(chemin, **d)


def charger(chemin):
    d = np.load(chemin)
    n = sum(1 for k in d.files if k.startswith('w'))
    couches = [dict(w=jnp.asarray(d['w%d' % i]), b=jnp.asarray(d['b%d' % i])) for i in range(n)]
    return dict(couches=couches, mu=jnp.asarray(d['mu']), sigma=jnp.asarray(d['sigma']))
