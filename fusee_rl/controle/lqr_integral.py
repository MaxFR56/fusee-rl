"""LQR à action intégrale (volet borne a posteriori) : LQR de D (stationnaire, retard du servo dans le modèle) augmenté de trois
intégrateurs discrets — erreur de position horizontale saturée (x, y) et erreur de vitesse verticale (z) — dans le
même problème de Riccati. L'intégrale compense vent moyen, balourd et erreurs de poussée (le LQR de D n'en avait pas).
Mêmes observations (estimateur commun), même référence, même logique de toucher, même PI de roulis."""
import jax.numpy as jnp
import numpy as np
import scipy.linalg as sla

from .. import dynamique as dy
from .. import lqr as lqr_b
from . import commun as C
from .baselines import LQR, _sat_vec, logique_toucher

Q_BASE = np.r_[[1.0, 1.0, 2.0], [0.5, 0.5, 1.0], [20.0, 20.0, 2.0], [0.5, 0.5, 0.2], [0.1, 0.1], [0.001, 0.001], [1e-7, 1e-7]]


def concevoir_integral(p, dt=0.01, qi=(0.3, 0.3, 0.6), Rd=None):
    base = lqr_b.concevoir(p, dt=dt)
    Aa, Ba, nd = base['Aa'], base['Ba'], base['nd']
    # la position verticale n'agit sur rien et le contrôleur suit la vitesse verticale : on la retire (sinon
    # l'intégrale de v_z la duplique et le Riccati a une valeur propre sur le cercle unité)
    garde = np.r_[0:2, 3:Aa.shape[0]]
    Aa, Ba = Aa[np.ix_(garde, garde)], Ba[garde]
    na = Aa.shape[0]
    Ai = np.zeros((na + 3, na + 3))
    Ai[:na, :na] = Aa
    Ai[na:, na:] = np.eye(3)
    Ai[na, 0] = Ai[na + 1, 1] = Ai[na + 2, 4] = dt          # x, y (position saturée) ; v_z (indice 4 sans z)
    Bi = np.vstack([Ba, np.zeros((3, Ba.shape[1]))])
    Qd = np.diag(np.r_[np.delete(Q_BASE, 2), np.full(2 * nd, 0.1), qi])
    Rd = np.diag([20.0, 20.0, 5.0, 5.0]) if Rd is None else Rd
    P = sla.solve_discrete_are(Ai, Bi, Qd, Rd)
    K = np.linalg.solve(Rd + Bi.T @ P @ Bi, Bi.T @ P @ Ai)
    return dict(K=jnp.asarray(K, jnp.float32), eq=base['eq'], nd=nd, poles=np.linalg.eigvals(Ai - Bi @ K))


class LQRIntegral(LQR):
    nom = 'LQR + intégrale'

    def __init__(self, p, dt=0.01, sat_err=2.0, qi=(0.3, 0.3, 0.6), sat_int=2.0):
        super().__init__(p, dt, sat_err)
        self.ctrl = concevoir_integral(p, dt, qi)
        self.eq = self.ctrl['eq']
        self.sat_int = sat_int

    def init(self, xh, Vb, mode=1, p_ref=None):
        e = super().init(xh, Vb, mode, p_ref)
        e['xi'] = jnp.zeros(3)
        return e

    def rapide(self, etat, xh, Vb, t, j=0):
        p, eq, K = self.p, self.eq, self.ctrl['K']
        etat = dict(etat, Vb=Vb)
        v_ref, h = self.casc.v_reference(etat, xh)
        cible = jnp.where(etat['mode'] == 1, jnp.array([0.0, 0.0, 0.0]), etat['p_ref'])
        dz = lqr_b.etat_reduit(xh, eq, (cible[0], cible[1], xh[2]))
        dz = dz.at[0:2].set(_sat_vec(dz[0:2], self.sat_err))
        dz = dz.at[2].set(0.0).at[5].set(xh[5] - v_ref[2])
        # anti-emballement : intégrale bornée, gelée près du sol (h < 0,3 m) et après la coupure
        xi = jnp.clip(etat['xi'] + self.dt * jnp.stack([dz[0], dz[1], dz[5]]), -self.sat_int, self.sat_int)
        xi = jnp.where((h < 0.3) | etat['coupe'], etat['xi'], xi)
        za = jnp.concatenate([jnp.delete(dz, 2), (etat['attente'] - eq['u'][None, 0:2]).reshape(-1), xi])
        u = eq['u'] - K @ za
        g_eq = C.mixeur(p, p['masse'] * p['gravite'], 0.0, Vb)
        gaz = u[2:4] - eq['u'][2:4] + g_eq
        Mz, il = C.couple_lacet(p, xh, etat['int_lacet'], self.dt)
        T = C.poussee_mesuree(p, xh[dy.IW])
        dg = C.mixeur(p, T, Mz, Vb, gaz_min=-1.0) - C.mixeur(p, T, 0.0, Vb, gaz_min=-1.0)
        gaz = jnp.clip(gaz + dg, 0.08, 1.0)
        etat = dict(etat, int_lacet=il, xi=xi)
        dc = jnp.clip(u[0:2], -p['cardan_course_cmd'], p['cardan_course_cmd'])
        att = jnp.concatenate([dc[None], etat['attente'][:-1]], 0)
        action = jnp.concatenate([dc / p['cardan_course_cmd'], gaz])
        return logique_toucher(p, dict(etat, attente=att), xh, T, action, self.dt)
