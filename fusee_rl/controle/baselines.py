"""Baselines du volet commande optimale : la commande qu'on mettrait réellement sur l'ESP32.

1. `Cascade` : PID de vitesse (référence de vitesse issue de la position et du profil de descente) -> vecteur poussée
   -> PD d'attitude -> cardan (inversion du moment TVC) ; mixeur poussée / différentiel pour le roulis.
2. `LQR` : LQR à état complet du vol stationnaire (fusee_rl/lqr.py, retard du servo dans le modèle), même référence.
3. `Guidage` : guidage polynomial publié à énergie minimale (ZEM/ZEV, D'Souza 1997 ; t_go optimal par la quartique),
   suivi par la même boucle d'attitude ; phase terminale verticale identique à la cascade.

Interface commune (aussi pour le MPC) : un contrôleur expose
    init(xh, Vb) -> etat ; lent(etat, xh, Vb, t) -> etat (à n_lent pas) ; rapide(etat, xh, Vb, t, j) -> (action, etat)
xh : état estimé (20, format dynamique.py) ; Vb : tension mesurée ; action normalisée comme env.step.
Mode : etat['mode'] = 0 drone (consigne etat['p_ref']), 1 atterrissage (cible à l'origine) ; etat['t_bouton'].
"""
import jax
import jax.numpy as jnp

from .. import dynamique as dy
from .. import lqr as lqr_b
from . import commun as C


def _sat_vec(v, vmax):
    n = jnp.linalg.norm(v) + 1e-9
    return v * jnp.minimum(1.0, vmax / n)


def logique_toucher(p, etat, xh, T, action, dt):
    """Toucher (commun à tous les contrôleurs). Sous h_coupure (hauteur estimée, télémètre près du sol) : ralenti
    (poussée 0,6 m g) avec le cardan FIGÉ à sa position du moment (plus de commande d'attitude : au contact, l'asservissement
    réagirait au choc avec tout le cardan et pousserait la fusée sur le côté) ; coupure quand la vitesse verticale estimée
    s'annule (contact) ou après 0,4 s, ou dès qu'un choc est détecté par l'accéléromètre (utile sans télémètre).
    Une fois coupé, reste coupé, cardan maintenu (pas de couple de réaction)."""
    h = xh[2] - C.hauteur_cdg_au_sol(p)
    bas = (h < C.Tache.h_coupure) & (etat['mode'] == 1)
    debut = bas & (etat['t_bas'] <= 0)
    t_bas = jnp.where(bas | (etat['t_bas'] > 0), etat['t_bas'] + dt, 0.0)
    d_mes = xh[dy.ID] / p['cardan_course_cmd']
    d_gel = jnp.where(debut, d_mes, etat['d_gel'])
    contact = (t_bas > 0.05) & (xh[5] > -0.1)
    # choc détecté par l'accéléromètre (xh[19] : excès de force spécifique, en g ; voir estimateur.py), à moins de 2 m
    choc = (xh[19] > 1.5) & (h < 2.0) & (etat['mode'] == 1)
    d_gel = jnp.where(choc & ~etat['coupe'] & (t_bas <= 0), d_mes, d_gel)
    coupe = etat['coupe'] | (t_bas > 0.4) | contact | choc
    ralenti = (t_bas > 0) & ~coupe
    g_ral = C.mixeur(p, 0.6 * p['masse'] * p['gravite'], 0.0, etat['Vb'])
    a = jnp.where(ralenti, jnp.concatenate([d_gel, g_ral]), action)
    a = jnp.where(coupe, jnp.concatenate([d_gel, jnp.zeros(2)]), a)
    return a, dict(etat, t_bas=t_bas, coupe=coupe, d_gel=d_gel)


def etat_commun(xh, Vb, mode=1, p_ref=None):
    p_ref = jnp.zeros(3) if p_ref is None else jnp.asarray(p_ref, jnp.float32)
    return dict(mode=jnp.full((), mode, jnp.int32), p_ref=p_ref, int_lacet=jnp.zeros(()), d_gel=jnp.zeros(2), t_bas=jnp.zeros(()), coupe=jnp.zeros((), bool),
                Vb=jnp.asarray(Vb, jnp.float32))


# ======================================================================= 1. cascade PID
class Cascade:
    nom = 'cascade PID'
    n_lent = 1

    def __init__(self, p, dt=0.01, k_pos=0.9, k_v=(2.2, 2.2, 3.0), k_i=(0.4, 0.4, 1.2), att=(70.0, 14.0)):
        self.p, self.dt = p, dt
        self.k_pos, self.k_v, self.k_i = k_pos, jnp.array(k_v), jnp.array(k_i)
        self.att = jnp.array(att)

    def init(self, xh, Vb, mode=1, p_ref=None):
        e = etat_commun(xh, Vb, mode, p_ref)
        e['integ'] = jnp.zeros(3)
        return e

    def lent(self, etat, xh, Vb, t):
        return etat

    def v_reference(self, etat, xh):
        p = self.p
        h = xh[2] - C.hauteur_cdg_au_sol(p)
        pxy = xh[0:2]
        dxy = jnp.linalg.norm(pxy)
        v_att = jnp.concatenate([_sat_vec(-self.k_pos * pxy, C.Tache.v_h_max), C.vz_reference(h, dxy, jnp.linalg.norm(xh[3:5]))[None]])
        e3 = xh[0:3] - etat['p_ref']
        v_drone = jnp.concatenate([_sat_vec(-self.k_pos * e3[0:2], C.Tache.v_h_max), jnp.clip(-self.k_pos * e3[2:3], -2.0, 2.0)])
        return jnp.where(etat['mode'] == 1, v_att, v_drone), h

    def acc_commande(self, etat, xh, v_ref):
        ev = v_ref - xh[3:6]
        integ = jnp.clip(etat['integ'] + ev * self.dt, -2.0, 2.0)
        a = self.k_v * ev + self.k_i * integ
        return a, integ

    def rapide(self, etat, xh, Vb, t, j=0):
        p = self.p
        etat = dict(etat, Vb=Vb)
        v_ref, h = self.v_reference(etat, xh)
        a, integ = self.acc_commande(etat, xh, v_ref)
        return self._sortie(dict(etat, integ=integ), xh, Vb, a, h)

    def _sortie(self, etat, xh, Vb, a, h):
        p = self.p
        m, g = p['masse'], p['gravite']
        F = m * (a + jnp.array([0.0, 0.0, g]))
        Tmax = 0.95 * C.poussee_max(p, Vb)
        th = jnp.where(etat['mode'] == 1, C.incl_max_hauteur(h), C.Tache.incl_max)
        dxc, dyc, T = C.boucle_attitude(p, xh, F, self.att, th, Tmax)
        Mz, il = C.couple_lacet(p, xh, etat['int_lacet'], self.dt)
        etat = dict(etat, int_lacet=il)
        gaz = C.mixeur(p, T, Mz, Vb)
        c = p['cardan_course_cmd']
        action = jnp.concatenate([jnp.array([dxc, dyc]) / c, gaz])
        return logique_toucher(p, etat, xh, T, action, self.dt)


# ======================================================================= 2. LQR à état complet (fusee_rl/lqr.py)
class LQR:
    nom = 'LQR'
    n_lent = 1

    def __init__(self, p, dt=0.01, sat_err=2.0):
        self.p, self.dt, self.sat_err = p, dt, sat_err
        self.ctrl = lqr_b.concevoir(p, dt=dt)
        self.eq = self.ctrl['eq']
        # Le guidage utilise la hauteur ; le retour de suivi ne contient pas son écart.
        gain = self.ctrl['K']
        self.K_suivi = jnp.concatenate([gain[:, :2], gain[:, 3:]], axis=1)
        self.casc = Cascade(p, dt)

    def init(self, xh, Vb, mode=1, p_ref=None):
        e = etat_commun(xh, Vb, mode, p_ref)
        e['attente'] = jnp.tile(self.eq['u'][None, 0:2], (max(self.ctrl['nd'], 1), 1))[:self.ctrl['nd']]
        return e

    def lent(self, etat, xh, Vb, t):
        return etat

    def rapide(self, etat, xh, Vb, t, j=0):
        p, eq = self.p, self.eq
        etat = dict(etat, Vb=Vb)
        v_ref, h = self.casc.v_reference(etat, xh)
        cible = jnp.where(etat['mode'] == 1, jnp.array([0.0, 0.0, 0.0]), etat['p_ref'])
        dz = lqr_b.etat_reduit(xh, eq, (cible[0], cible[1], xh[2]))
        attente = (etat['attente'] - eq['u'][None, 0:2]).reshape(-1)
        za = jnp.concatenate([_sat_vec(dz[:2], self.sat_err), dz[3:5],
                              xh[5:6] - v_ref[2:3], dz[6:], attente])
        u = eq['u'] - self.K_suivi @ za
        # gaz : correction de la tension (gaz d'équilibre recalculés à la tension mesurée)
        g_eq = C.mixeur(p, p['masse'] * p['gravite'], 0.0, Vb)
        gaz = u[2:4] - eq['u'][2:4] + g_eq
        # roulis : PI commun (le LQR n'a pas d'intégrale ; déséquilibre des couples d'hélices)
        Mz, il = C.couple_lacet(p, xh, etat['int_lacet'], self.dt)
        T = C.poussee_mesuree(p, xh[dy.IW])
        dg = C.mixeur(p, T, Mz, Vb, gaz_min=-1.0) - C.mixeur(p, T, 0.0, Vb, gaz_min=-1.0)
        gaz = jnp.clip(gaz + dg, 0.08, 1.0)
        etat = dict(etat, int_lacet=il)
        dc = jnp.clip(u[0:2], -p['cardan_course_cmd'], p['cardan_course_cmd'])
        att = jnp.concatenate([dc[None], etat['attente'][:-1]], 0)
        action = jnp.concatenate([dc / p['cardan_course_cmd'], gaz])
        T = C.poussee_mesuree(p, xh[dy.IW])
        return logique_toucher(p, dict(etat, attente=att), xh, T, action, self.dt)


# ======================================================================= 3. guidage polynomial ZEM/ZEV + attitude
def t_go_optimal(r, v, g, Gamma):
    """t_go d'énergie minimale avec pondération du temps (D'Souza 1997) : racine positive unique de
    (Gamma + g^2/2) t^4 - 2 (v.v) t^2 - 12 (v.r) t - 18 (r.r) = 0 (r, v relatifs à la cible). Dichotomie sur [0, 60] s."""
    a = Gamma + 0.5 * g * g
    b, c, d = 2 * jnp.dot(v, v), 12 * jnp.dot(v, r), 18 * jnp.dot(r, r)
    f = lambda t: a * t ** 4 - b * t ** 2 - c * t - d

    def corps(i, lh):
        lo, hi = lh
        mi = 0.5 * (lo + hi)
        neg = f(mi) < 0
        return jnp.where(neg, mi, lo), jnp.where(neg, hi, mi)
    lo, hi = jax.lax.fori_loop(0, 40, corps, (jnp.zeros(()), jnp.full((), 60.0)))
    return 0.5 * (lo + hi)


class Guidage(Cascade):
    """ZEM/ZEV : a = 6 ZEM / t_go^2 - 2 ZEV / t_go, ZEM = r_f - (r + v t_go + g t_go^2 / 2), ZEV = v_f - (v + g t_go).
    Point visé : h_f au-dessus de la cible, à v_f = -v_contact ; sous h_f (ou t_go < t_min), phase terminale
    verticale (cascade). Accélération bornée par la boucle d'attitude (inclinaison, poussée)."""
    nom = 'guidage ZEM/ZEV'

    def __init__(self, p, dt=0.01, h_f=1.0, t_min=1.0, v_moy=1.5, **kw):
        super().__init__(p, dt, **kw)
        self.h_f, self.t_min, self.v_moy = h_f, t_min, v_moy

    def t_go(self, r, v):
        """Durée restante : D'Souza (Gamma = 0) minorée par des durées cinématiques (vitesse moyenne v_moy en vertical
        et en horizontal) ; le critère d'énergie seul donne des descentes trop rapides pour la poussée disponible."""
        g = self.p['gravite']
        t_ds = t_go_optimal(r, v, g, 0.0)
        t_cin = jnp.maximum(jnp.abs(r[2]), jnp.linalg.norm(r[0:2])) / self.v_moy + 0.3
        return jnp.maximum(jnp.maximum(t_ds, t_cin), self.t_min)

    def rapide(self, etat, xh, Vb, t, j=0):
        p = self.p
        etat = dict(etat, Vb=Vb)
        g = p['gravite']
        gv = jnp.array([0.0, 0.0, -g])
        zs = C.hauteur_cdg_au_sol(p)
        rf = jnp.array([0.0, 0.0, zs + self.h_f])
        vf = jnp.array([0.0, 0.0, -C.Tache.v_contact])
        r, v = xh[0:3] - rf, xh[3:6]
        tg = self.t_go(r, v - vf)
        zem = -(r + v * tg + 0.5 * gv * tg * tg)
        zev = vf - (v + gv * tg)
        a_zem = 6 * zem / tg ** 2 - 2 * zev / tg + gv          # accélération totale commandée
        # phase terminale (cascade) : sous h_f + 5 cm, ou t_go minimal atteint près de la cible, ou mode drone
        v_ref, h = self.v_reference(etat, xh)
        a_c, integ = self.acc_commande(etat, xh, v_ref)
        att = etat['mode'] == 1
        terminal = att & ((h < self.h_f + 0.05) | ((tg <= self.t_min + 0.05) & (jnp.linalg.norm(xh[0:2]) < 0.5))
                          | etat['terminal'])
        cascade = terminal | ~att
        a = jnp.where(cascade, a_c, a_zem)
        integ = jnp.where(cascade, integ, etat['integ'])
        return self._sortie(dict(etat, integ=integ, terminal=terminal, t_go=tg), xh, Vb, a, h)

    def init(self, xh, Vb, mode=1, p_ref=None):
        e = super().init(xh, Vb, mode, p_ref)
        e['terminal'] = jnp.zeros((), bool)
        e['t_go'] = jnp.zeros(())
        return e
