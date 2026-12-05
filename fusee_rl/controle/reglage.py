"""Réglage équitable des contrôleurs par optimisation (volet borne a posteriori) : CMA-ES (numpy) et boucle fermée vectorisée sur
(jeu de paramètres × scénario), mêmes estimateur, contraintes et métriques que D/E.

Règle : le réglage n'utilise QUE des tirages d'entraînement (graine 4242) et la sélection finale la graine de
validation (777, comme E) ; jamais les graines de test 20261203 + k.
"""
import math

import jax
import jax.numpy as jnp
import numpy as np

from .. import env as E
from . import baselines as B
from . import commun as C
from . import estimateur as est
from . import evaluation as Ev

GRAINE_ENTRAINEMENT = 4242
GRAINE_VALIDATION = 777


# ======================================================================= boucle fermée vmappée sur les paramètres
def simuler_theta(fab, thetas, scen, p_nom, plages, n_lent=1):
    """thetas : (P, d) ; scen : n scénarios. Renvoie les métriques (P, n) (dict numpy). fab(theta) -> contrôleur."""
    cfg = Ev.cfg_eval()
    dt = cfg.dt
    n_per = int(math.ceil((Ev.T_MAX + Ev.APRES_CONTACT) / (dt * n_lent)))

    def un(theta, sc):
        ctrl = fab(theta)
        e, z = Ev._reset_scenario(sc, cfg, p_nom, plages)
        es = est.init(z, p_nom)
        es, xh, Vb = est.pas(es, z, p_nom, dt)
        cs = ctrl.init(xh, Vb)
        m = Ev._metriques0()

        def periode(c, _):
            e, es, xh, Vb, cs, m = c
            cs = ctrl.lent(cs, xh, Vb, e.t)

            def pas(c2, j):
                e, es, xh, Vb, cs, m = c2
                a, cs = ctrl.rapide(cs, xh, Vb, e.t, j)
                e2, z, r, fini, info = E.step(e, a, cfg)
                es2, xe2, Vb2 = est.pas(es, z, p_nom, dt)
                m2 = Ev._maj_metriques(m, e2, info, a, cs['coupe'], p_nom, dt)
                return (e2, es2, xe2, Vb2, cs, m2), None
            (e, es, xh, Vb, cs, m), _ = jax.lax.scan(pas, (e, es, xh, Vb, cs, m), jnp.arange(n_lent))
            return (e, es, xh, Vb, cs, m), None

        (e, es, xh, Vb, cs, m), _ = jax.lax.scan(periode, (e, es, xh, Vb, cs, m), None, length=n_per)
        return m

    f = jax.jit(jax.vmap(lambda th: jax.vmap(lambda sc: un(th, sc))(scen)))
    m = f(jnp.asarray(thetas, jnp.float32))
    return jax.tree_util.tree_map(np.asarray, m)


def j_par_episode(m):
    """J total par épisode (même formule que evaluation.resumer : 100 par échec + termes continus)."""
    s = Ev.succes(m)
    xy, vz, vxy, incl, om = Ev.grandeurs_contact(m)
    c = m['contact'] & ~m['perte']
    return (m['J'] + m['energie'] / 1000.0 + np.where(c, 10 * xy ** 2 + 10 * np.maximum(np.abs(vz) - 1, 0) ** 2
                                                       + 10 * vxy ** 2 + 50 * np.radians(incl) ** 2, 0.0) + 100.0 * ~s), s


def score(m):
    """Coût à minimiser par jeu de paramètres : moyenne du J par épisode PLAFONNÉ à 150 (≈ 100 × taux d'échec + coût
    continu des réussites : le taux de succès domine, les grosses erreurs ne l'écrasent pas). Renvoie (P, 2) :
    (score, taux de succès)."""
    P = m['contact'].shape[0]
    out = []
    for i in range(P):
        mi = jax.tree_util.tree_map(lambda a: a[i], m)
        J, s = j_par_episode(mi)
        out.append((float(np.mean(np.minimum(J, 150.0))), float(np.mean(s))))
    return np.array(out)


# ======================================================================= CMA-ES (Hansen, version de base)
class CMAES:
    def __init__(self, x0, sigma0, popsize=None, graine=0):
        self.n = n = len(x0)
        self.m = np.array(x0, float)
        self.sigma = sigma0
        self.lam = popsize or 4 + int(3 * math.log(n))
        self.mu = self.lam // 2
        w = math.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.w = w / w.sum()
        self.mueff = 1.0 / np.sum(self.w ** 2)
        self.cc = (4 + self.mueff / n) / (n + 4 + 2 * self.mueff / n)
        self.cs = (self.mueff + 2) / (n + self.mueff + 5)
        self.c1 = 2 / ((n + 1.3) ** 2 + self.mueff)
        self.cmu = min(1 - self.c1, 2 * (self.mueff - 2 + 1 / self.mueff) / ((n + 2) ** 2 + self.mueff))
        self.damps = 1 + 2 * max(0, math.sqrt((self.mueff - 1) / (n + 1)) - 1) + self.cs
        self.pc = np.zeros(n)
        self.ps = np.zeros(n)
        self.C = np.eye(n)
        self.chiN = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
        self.rng = np.random.default_rng(graine)
        self.gen = 0

    def demander(self):
        D2, Bm = np.linalg.eigh(self.C)
        D = np.sqrt(np.maximum(D2, 1e-20))
        self._B, self._D = Bm, D
        z = self.rng.standard_normal((self.lam, self.n))
        self._y = z * D @ Bm.T
        return self.m + self.sigma * self._y

    def dire(self, X, f):
        idx = np.argsort(f)
        y = self._y[idx[:self.mu]]
        yw = self.w @ y
        self.m = self.m + self.sigma * yw
        Cinv_sqrt = self._B @ np.diag(1 / self._D) @ self._B.T
        self.ps = (1 - self.cs) * self.ps + math.sqrt(self.cs * (2 - self.cs) * self.mueff) * Cinv_sqrt @ yw
        self.gen += 1
        hs = np.linalg.norm(self.ps) / math.sqrt(1 - (1 - self.cs) ** (2 * self.gen)) < (1.4 + 2 / (self.n + 1)) * self.chiN
        self.pc = (1 - self.cc) * self.pc + hs * math.sqrt(self.cc * (2 - self.cc) * self.mueff) * yw
        self.C = ((1 - self.c1 - self.cmu) * self.C + self.c1 * (np.outer(self.pc, self.pc) + (1 - hs) * self.cc * (2 - self.cc) * self.C)
                  + self.cmu * (y.T * self.w) @ y)
        self.sigma *= math.exp((self.cs / self.damps) * (np.linalg.norm(self.ps) / self.chiN - 1))


# ======================================================================= cascade paramétrée (gains + références)
class TacheParam:
    """Comme commun.Tache, mais avec des attributs (éventuellement tracés) : références propres au contrôleur réglé."""

    def __init__(self, v_desc_max=3.0, a_frein=2.0, h_final=0.6, v_contact=0.4, cone_deg=55.0, v_h_max=2.0,
                 incl_max_deg=25.0, incl_max_bas_deg=10.0):
        self.v_desc_max, self.a_frein, self.h_final, self.v_contact = v_desc_max, a_frein, h_final, v_contact
        self.tan_cone = jnp.tan(jnp.radians(cone_deg))
        self.v_h_max = v_h_max
        self.incl_max = jnp.radians(incl_max_deg)
        self.incl_max_bas = jnp.radians(incl_max_bas_deg)
        self.h_coupure = C.Tache.h_coupure


class CascadeReglee(B.Cascade):
    """Cascade de D dont les gains (et, en option, les références de la tâche) viennent d'un vecteur theta."""
    nom = 'cascade PID réglée (CMA-ES)'

    def __init__(self, p, k_pos=0.9, k_v=(2.2, 2.2, 3.0), k_i=(0.4, 0.4, 1.2), att=(70.0, 14.0), tache=None, dt=0.01):
        super().__init__(p, dt, k_pos=k_pos, k_v=k_v, k_i=k_i, att=att)
        self.k_v = jnp.asarray(k_v) if not isinstance(k_v, tuple) else jnp.array(k_v)
        self.k_i = jnp.asarray(k_i) if not isinstance(k_i, tuple) else jnp.array(k_i)
        self.att = jnp.asarray(att) if not isinstance(att, tuple) else jnp.array(att)
        self.tache = tache or C.Tache

    def v_reference(self, etat, xh):
        p, T = self.p, self.tache
        h = xh[2] - C.hauteur_cdg_au_sol(p)
        pxy = xh[0:2]
        dxy = jnp.linalg.norm(pxy)
        v_att = jnp.concatenate([B._sat_vec(-self.k_pos * pxy, T.v_h_max), C.vz_reference(h, dxy, jnp.linalg.norm(xh[3:5]), T)[None]])
        return v_att, h

    def _sortie(self, etat, xh, Vb, a, h):
        p = self.p
        m, g = p['masse'], p['gravite']
        F = m * (a + jnp.array([0.0, 0.0, g]))
        Tmax = 0.95 * C.poussee_max(p, Vb)
        th = C.incl_max_hauteur(h, self.tache)
        dxc, dyc, T = C.boucle_attitude(p, xh, F, self.att, th, Tmax)
        Mz, il = C.couple_lacet(p, xh, etat['int_lacet'], self.dt)
        etat = dict(etat, int_lacet=il)
        gaz = C.mixeur(p, T, Mz, Vb)
        c = p['cardan_course_cmd']
        action = jnp.concatenate([jnp.array([dxc, dyc]) / c, gaz])
        return B.logique_toucher(p, etat, xh, T, action, self.dt)


# theta (espace log pour les gains) -> contrôleur
GAINS0 = np.log([0.9, 2.2, 3.0, 0.4, 1.2, 70.0, 14.0])
NOMS_GAINS = ['k_pos', 'k_v_xy', 'k_v_z', 'k_i_xy', 'k_i_z', 'att_kp', 'att_kd']
REF0 = np.array([3.0, 2.0, 0.6, 0.4, 55.0, 2.0, 25.0, 10.0])
NOMS_REF = ['v_desc_max', 'a_frein', 'h_final', 'v_contact', 'cone_deg', 'v_h_max', 'incl_max_deg', 'incl_max_bas_deg']
REF_ECHELLE = np.array([1.0, 1.0, 0.3, 0.2, 10.0, 0.5, 5.0, 3.0])
REF_BORNES = np.array([[1.0, 5.0], [0.8, 5.0], [0.2, 1.5], [0.15, 0.9], [30.0, 75.0], [0.8, 3.5], [10.0, 35.0], [4.0, 15.0]])


def fab_cascade(p, avec_references=False):
    def fab(theta):
        g = jnp.exp(theta[0:7])
        tache = None
        if avec_references:
            r = jnp.clip(jnp.asarray(REF0) + theta[7:15] * jnp.asarray(REF_ECHELLE), REF_BORNES[:, 0], REF_BORNES[:, 1])
            tache = TacheParam(*[r[i] for i in range(8)])
        return CascadeReglee(p, k_pos=g[0], k_v=jnp.stack([g[1], g[1], g[2]]), k_i=jnp.stack([g[3], g[3], g[4]]),
                             att=jnp.stack([g[5], g[6]]), tache=tache)
    return fab


def theta0_cascade(avec_references=False):
    return np.concatenate([GAINS0, np.zeros(8)]) if avec_references else GAINS0.copy()
