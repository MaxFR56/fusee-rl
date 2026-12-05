"""Baseline publiée de l'étage (volet étage) : guidage convexe 3 DDL rejoué à 2 Hz + attitude PD (architecture de
Lee & Lee 2023 ; « LQR » de Carradori 2024 = guidage hors ligne/basse fréquence + suivi linéaire).

- Toutes les 0,5 s (n_lent = 10 pas de 0,05 s), le SOCP de `socp.py` est re-résolu depuis l'état MESURÉ (même bruit
  que l'expert), avec la perturbation d'accélération estimée exactement comme l'expert (même observateur, même modèle
  point matériel) et la traînée évaluée le long du plan précédent. Durée de vol libre (recherche de t_f).
- Entre deux résolutions, le plan est rejoué (accélération de poussée interpolée) avec un petit retour en vitesse sur
  le plan (k_v = 0,3 s⁻¹, fixé a priori).
- Sous 40 m (ou sous la courbe de freinage en dessous de 300 m) : MÊME phase terminale et MÊME attitude PD que
  l'expert v2 (`guidage.GuidageEtage`, h_courbe = 300 m). Pas de retouche des gains.
Les SOCP d'un lot d'épisodes sont résolus en parallèle dans des sous-processus (jax.pure_callback, vmap groupé).
"""
import multiprocessing as mp
import os

import jax
import jax.numpy as jnp
import numpy as np

from . import guidage as Gd
from . import modele as Mo
from . import socp

N_NOEUDS = 30
_POOL = None


def demarrer_pool(contexte='fork'):
    """À appeler en TOUT DÉBUT de script, avant le premier calcul JAX (fork sûr : le GPU n'est pas encore initialisé ;
    les sous-processus n'utilisent que numpy/cvxpy). Sinon, _pool() démarre en « spawn » (script à protéger par
    if __name__ == '__main__')."""
    global _POOL
    if _POOL is None:
        n = int(os.environ.get('H_PROCESSUS', max(1, (os.cpu_count() or 2) - 2)))
        _POOL = mp.get_context(contexte).Pool(n)
    return _POOL


def _pool():
    return _POOL if _POOL is not None else demarrer_pool('spawn')


def fermer_pool():
    global _POOL
    if _POOL is not None:
        _POOL.terminate()
        _POOL = None


class GuidageConvexe:
    nom = 'guidage convexe 2 Hz + attitude PD (étage)'

    def __init__(self, p, n_lent=10, dt_ctrl=0.05, k_v=0.3, phi_max_deg=25.0, du_max=1.0, marge_T=0.85,
                 h_courbe=300.0, h_resoudre=45.0, facteurs=(0.94, 1.0, 1.06)):
        self.p, self.n_lent, self.dt_ctrl, self.k_v = p, n_lent, dt_ctrl, k_v
        self.gx = Gd.GuidageEtage(p, h_courbe=h_courbe, n_lent=n_lent)    # phase terminale, attitude, observateur
        self.phi_max = jnp.radians(phi_max_deg)
        self.h_resoudre = h_resoudre
        f = lambda k: float(p[k])
        self.cfg = dict(N=N_NOEUDS, isp=f('isp'), rho1=f('T_min'), rho2=f('T_min') + marge_T * (f('T_max') - f('T_min')),
                        m_sec=f('m_sec'), g=f('g'), rho=f('rho'), CdA_ax=f('CdA_ax'), CdA_lat=f('CdA_lat'),
                        phi_max=float(np.radians(phi_max_deg)), du_max=du_max, vf=(0.0, -0.5), facteurs=facteurs,
                        tf_min=1.5)

    # ------------------------------------------------------------ appel hôte (lot d'épisodes)
    def _hote(self, mode, s, dacc, tf_c, actif, t_anc, v_anc, m_anc, u_anc, sg_anc, r_anc, tf_anc):
        s, dacc, tf_c, actif = map(np.asarray, (s, dacc, tf_c, actif))
        anc = [np.asarray(a) for a in (u_anc, sg_anc, r_anc, v_anc, m_anc, tf_anc)]
        lot = s.ndim == 2
        if not lot:
            s, dacc, tf_c, actif = s[None], dacc[None], tf_c[None], actif[None]
            anc = [a[None] for a in anc]
            t_anc = np.asarray(t_anc)[None]
        else:
            t_anc = np.asarray(t_anc)
        B = s.shape[0]
        N1 = N_NOEUDS + 1
        out_u, out_sg, out_r, out_v, out_m, out_tf = [a.astype(np.float32).copy() for a in anc]
        ok = np.zeros(B, bool)
        idx = [i for i in range(B) if bool(actif[i])]
        args = []
        for i in idx:
            si = s[i].astype(float)
            ux0 = float(si[7] * np.sin(si[4] + si[6]) / si[8])
            pb = dict(r0=si[0:2], v0=si[2:4], m0=float(si[8]), dacc=dacc[i].astype(float), ux0=ux0)
            plan = None if mode == 'init' else dict(t=t_anc[i].astype(float), v=anc[3][i].astype(float),
                                                     m=anc[4][i].astype(float), u=anc[0][i].astype(float))
            args.append((pb, self.cfg, mode, float(tf_c[i]), plan))
        if args:
            pool = _pool()
            n_morceaux = min(len(args), 4 * pool._processes)
            morceaux = [args[k::n_morceaux] for k in range(n_morceaux)]
            res_m = pool.map(socp.resoudre_lot, morceaux)
            res = [None] * len(args)
            for k in range(n_morceaux):
                for j, r in enumerate(res_m[k]):
                    res[k + j * n_morceaux] = r
            for i, r in zip(idx, res):
                if r is None:
                    continue
                ok[i] = True
                out_u[i], out_sg[i], out_r[i], out_v[i], out_m[i], out_tf[i] = r['u'], r['sg'], r['r'], r['v'], r['m'], r['tf']
        sortie = (out_u, out_sg, out_r, out_v, out_m, out_tf.astype(np.float32), ok)
        if not lot:
            sortie = tuple(a[0] for a in sortie)
        return sortie

    def _resoudre(self, mode, s, dacc, tf_c, actif, e):
        N1 = N_NOEUDS + 1
        f32 = jnp.float32
        formes = (jax.ShapeDtypeStruct((N1, 2), f32), jax.ShapeDtypeStruct((N1,), f32), jax.ShapeDtypeStruct((N1, 2), f32),
                  jax.ShapeDtypeStruct((N1, 2), f32), jax.ShapeDtypeStruct((N1,), f32), jax.ShapeDtypeStruct((), f32),
                  jax.ShapeDtypeStruct((), bool))
        t_anc = jnp.arange(N1) * e['tf'] / N_NOEUDS - e['t_plan']        # temps des nœuds de l'ancien plan, origine = maintenant
        hote = lambda *a: self._hote(mode, *a)
        return jax.pure_callback(hote, formes, s, dacc, tf_c, actif, t_anc, e['v'], e['m'], e['u'], e['sg'], e['r'], e['tf'],
                                 vmap_method='broadcast_all')

    # ------------------------------------------------------------ interface contrôleur
    def init(self, s):
        N1 = N_NOEUDS + 1
        tf0 = jnp.clip(2.0 * jnp.maximum(s[1], 1.0) / jnp.maximum(-s[3], 5.0), 3.0, 80.0)
        e = dict(u=jnp.zeros((N1, 2)).at[:, 1].set(self.p['g']), sg=jnp.full(N1, self.p['g']), r=jnp.zeros((N1, 2)),
                 v=jnp.zeros((N1, 2)), m=jnp.full(N1, s[8]), tf=tf0, t_plan=jnp.zeros(()))
        u, sg, r, v, m, tf, ok = self._resoudre('init', s, jnp.zeros(2), tf0, jnp.ones((), bool), e)
        ex = self.gx.init(s)
        return dict(u=u, sg=sg, r=r, v=v, m=m, tf=tf, t_plan=jnp.zeros(()), n_ok=ok.astype(jnp.int32), n_res=jnp.ones((), jnp.int32),
                    dacc=jnp.zeros(2), s_prec=s, u_somme=jnp.zeros(2), premier=jnp.ones((), bool), phi_c=ex['phi_c'],
                    terminal=jnp.zeros((), bool))

    def lent(self, e, s):
        gx = self.gx
        dt_l = self.dt_ctrl * self.n_lent
        vv = e['u_somme'] / self.n_lent
        g_pred = gx.pas_noeud(gx.etat_g(e['s_prec']), vv, dt_l, e['dacc'])
        err = jnp.array([s[2] - g_pred[2], s[3] - g_pred[3]]) / dt_l
        dacc = jnp.clip(e['dacc'] + dt_l / gx.tau_dist * err, -3.0, 3.0)
        dacc = jnp.where(e['premier'], e['dacc'], dacc)
        tf_c = jnp.maximum(e['tf'] - e['t_plan'], 1.5)
        actif = (s[1] > self.h_resoudre) & ~e['terminal']
        u, sg, r, v, m, tf, ok = self._resoudre('maj', s, dacc, tf_c, actif, e)
        garder = ~ok
        nouv = dict(u=u, sg=sg, r=r, v=v, m=m, tf=tf)
        anc = dict(u=e['u'], sg=e['sg'], r=e['r'], v=e['v'], m=e['m'], tf=e['tf'])
        plan = jax.tree_util.tree_map(lambda a, b: jnp.where(garder, a, b), anc, nouv)
        t_plan = jnp.where(garder, e['t_plan'], 0.0)
        return dict(e, **plan, t_plan=t_plan, dacc=dacc, s_prec=s, u_somme=jnp.zeros(2), premier=jnp.zeros((), bool),
                    n_ok=e['n_ok'] + (ok & actif).astype(jnp.int32), n_res=e['n_res'] + actif.astype(jnp.int32))

    def rapide(self, e, s):
        p, gx = self.p, self.gx
        dtn = e['tf'] / N_NOEUDS
        kf = e['t_plan'] / dtn
        k = jnp.clip(jnp.floor(kf).astype(jnp.int32), 0, N_NOEUDS - 1)
        f = jnp.clip(kf - k, 0.0, 1.0)
        it = lambda X: (1 - f) * X[k] + f * X[k + 1]
        a_cmd = it(e['u']) + self.k_v * (it(e['v']) - s[2:4])
        phi_d = jnp.clip(jnp.arctan2(a_cmd[0], jnp.maximum(a_cmd[1], 1e-3)), -self.phi_max, self.phi_max)
        T = jnp.clip(jnp.linalg.norm(a_cmd) * s[8], p['T_min'], p['T_max'])
        # phase terminale (identique à l'expert v2)
        h = jnp.maximum(s[1], 0.0)
        term = e['terminal'] | (h < gx.h_term) | ((-s[3] >= jnp.sqrt(2 * gx.a_frein * h)) & (h < gx.h_courbe))
        vz_ref = -jnp.sqrt(0.7 ** 2 + 2 * gx.a_frein * h)
        a_z = gx.a_frein + 2.0 * (vz_ref - s[3])
        T_t = s[8] * (p['g'] + a_z) / jnp.maximum(jnp.cos(s[4] + s[6]), 0.8)
        lim = jnp.radians(jnp.where(h < gx.h_vert, gx.phi_bas, gx.phi_haut))
        phi_t = jnp.clip(-(gx.k_term[0] * s[0] + gx.k_term[1] * s[2]) / p['g'], -lim, lim)
        phi_d = jnp.where(term, phi_t, phi_d)
        T = jnp.where(term, jnp.clip(T_t, p['T_min'], p['T_max']), T)
        # attitude PD (mêmes gains que l'expert) -> cardan
        l, J = Mo.bras_inertie(p, s[8])
        alpha = gx.kp * (phi_d - s[4]) - gx.kd * s[5]
        sd = jnp.clip(-alpha * J / (l * jnp.maximum(s[7], p['T_min'])), -jnp.sin(p['delta_max']), jnp.sin(p['delta_max']))
        Tn = (T - p['T_min']) / (p['T_max'] - p['T_min'])
        un = jnp.array([jnp.arcsin(sd) / p['delta_max'], Tn])
        v_obs = jnp.array([phi_d / gx.phi_max, Tn])          # commande de guidage équivalente (observateur de l'expert)
        return un, dict(e, t_plan=e['t_plan'] + self.dt_ctrl, u_somme=e['u_somme'] + v_obs, phi_c=phi_d, terminal=term)
