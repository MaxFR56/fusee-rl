"""Borne a posteriori (« perfect foresight », hindsight) : un atterrissage réussi EXISTE-t-il pour un épisode donné ?

Le simulateur est déterministe une fois le scénario fixé : le vent turbulent, le bruit de poussée et
les bruits de mesure sont tirés de la clé de l'épisode (Etat.key), indépendamment des commandes. Un optimiseur qui
déroule des COPIES EXACTES de l'environnement (même clé, mêmes paramètres vrais, état vrai) connaît donc parfaitement
le futur. Toute trajectoire réussie qu'il trouve est ensuite rejouée dans le vrai simulateur : c'est une PREUVE
d'existence (certificat de faisabilité). L'échec de l'oracle n'est pas une preuve d'impossibilité : voir
`relaxation.py` (certificat d'impossibilité par relaxation convexe du point matériel).

Oracles, du moins cher au plus cher (chacun en boucle fermée dans le simulateur vrai, mêmes métriques que D/E) :
1. `PolCascadePriv` : cascade de D avec paramètres VRAIS, état VRAI, et anticipation exacte des forces aérodynamiques
   et du facteur de poussée (calculés par le simulateur au pas courant, vent vrai compris).
2. `PolMPCPriv` : MPC iLQR de D avec paramètres vrais, état vrai et perturbation d'accélération EXACTE (au lieu de
   l'estimation filtrée).
3. `PolMPPIExact` : MPPI glouton à modèle EXACT : toutes les 0,1 s, K séquences de corrections d'accélération (lissées,
   1 s) ajoutées à la cascade privilégiée sont déroulées sur 3,5 s dans des copies exactes du simulateur ; on garde la
   meilleure (l'ancien plan décalé est toujours candidat : coût prédit non croissant, prédiction exacte).
"""
import math

import jax
import jax.numpy as jnp
import numpy as np

from .. import dynamique as dy
from .. import env as E
from . import baselines as B
from . import commun as C
from . import evaluation as Ev
from . import mpc as M


# ======================================================================= grandeurs vraies
def commande_appliquee(e):
    """Commande effectivement appliquée (après retards) au pas courant."""
    p = e.p
    dt = Ev.cfg_eval().dt_phys
    d_s = jnp.clip(jnp.round(p['servo_retard'] / dt), 0, E.NBUF_CMD - 1).astype(jnp.int32)
    d_m = jnp.clip(jnp.round(p['retard_moteur'] / dt), 0, E.NBUF_CMD - 1).astype(jnp.int32)
    return jnp.concatenate([e.buf_cmd[d_s, 0:2], e.buf_cmd[d_m, 2:4]])


def tension_vraie(e):
    p, x = e.p, e.x
    _, kQ = C.coefs_rotors(p)
    V, _ = dy.tension_batterie(p, x[dy.ISOC], jnp.maximum(x[dy.IW], 0.0), kQ)
    return V


def forces_vraies(e):
    """(accélération monde des forces non propulsives (aéro fuselage + traînée des hélices), facteur poussée réelle /
    poussée statique, dérivée vraie de l'état)."""
    x, p = e.x, e.p
    u = commande_appliquee(e)
    xp, info = dy.derivee(x, u, E.vent_total(e, e.t), p, aux=True)
    R = dy.quat_rot(x[dy.IQ] / jnp.linalg.norm(x[dy.IQ]))
    a_lin = R @ (info['F_aero_b'] + info['F_ram_b']) / p['masse']
    kT, _ = C.coefs_rotors(p)
    w = jnp.maximum(x[dy.IW], 0.0)
    T0 = jnp.sum(kT * w * w)
    kf = jnp.clip(jnp.sum(info['T']) / jnp.maximum(T0, 1e-3), 0.5, 1.5)
    return a_lin, kf, xp


# ======================================================================= boucle fermée privilégiée
def simuler_pol(pol, scen, p_nom, plages, n_lent=1, garder_actions=False):
    """Comme evaluation.simuler, mais la politique reçoit l'état COMPLET de l'environnement (e : état vrai, paramètres
    vrais, vent, clé). pol.init(e) -> cs ; pol.lent(e, cs) -> cs (toutes les n_lent périodes) ; pol.rapide(e, cs, j) ->
    (action, cs). Renvoie les métriques de evaluation._maj_metriques (mêmes critères de succès)."""
    cfg = Ev.cfg_eval()
    dt = cfg.dt
    n_per = int(math.ceil((Ev.T_MAX + Ev.APRES_CONTACT) / (dt * n_lent)))

    def un(sc):
        e, _ = Ev._reset_scenario(sc, cfg, p_nom, plages)
        cs = pol.init(e)
        m = Ev._metriques0()

        def periode(c, _):
            e, cs, m = c
            cs = pol.lent(e, cs)

            def pas(c2, j):
                e, cs, m = c2
                a, cs = pol.rapide(e, cs, j)
                e2, _, _, _, info = E.step(e, a, cfg)
                m2 = _maj(m, e2, info, a, cs, p_nom, dt)
                return (e2, cs, m2), (a if garder_actions else None)
            (e, cs, m), acts = jax.lax.scan(pas, (e, cs, m), jnp.arange(n_lent))
            return (e, cs, m), acts

        (e, cs, m), acts = jax.lax.scan(periode, (e, cs, m), None, length=n_per)
        return m, acts

    m, acts = jax.jit(jax.vmap(un))(scen)
    m = jax.tree_util.tree_map(np.asarray, m)
    return (m, np.asarray(acts).reshape(len(m['contact']), -1, 4)) if garder_actions else m


def _maj(m, e2, info, a, cs, p_nom, dt):
    return Ev._maj_metriques(m, e2, info, a, cs['coupe'], p_nom, dt)


# ======================================================================= 1. cascade privilégiée
class PolCascadePriv:
    """Cascade de D, paramètres vrais, état vrai, anticipation exacte des forces aéro et du facteur de poussée."""
    n_lent = 1

    def __init__(self, anticipation=True, k_pos=0.9, k_v=(2.2, 2.2, 3.0), k_i=(0.4, 0.4, 1.2), att=(70.0, 14.0)):
        self.ff = anticipation
        self.kw = dict(k_pos=k_pos, k_v=k_v, k_i=k_i, att=att)

    def _c(self, e):
        return B.Cascade(e.p, **self.kw)

    def init(self, e):
        return self._c(e).init(e.x, tension_vraie(e))

    def lent(self, e, cs):
        return cs

    def rapide(self, e, cs, j=0, offset=None):
        c = self._c(e)
        p, xh = e.p, e.x
        Vb = tension_vraie(e)
        cs = dict(cs, Vb=Vb)
        v_ref, h = c.v_reference(cs, xh)
        a, integ = c.acc_commande(cs, xh, v_ref)
        a_lin, kf, _ = forces_vraies(e)
        if self.ff:
            a = a - a_lin
        else:
            kf = jnp.ones(())
        if offset is not None:
            a = a + offset
        cs = dict(cs, integ=integ)
        m, g = p['masse'], p['gravite']
        F = m * (a + jnp.array([0.0, 0.0, g])) / kf
        Tmax = 0.95 * C.poussee_max(p, Vb)
        th = jnp.where(cs['mode'] == 1, C.incl_max_hauteur(h), C.Tache.incl_max)
        dxc, dyc, T = C.boucle_attitude(p, xh, F, c.att, th, Tmax)
        Mz, il = C.couple_lacet(p, xh, cs['int_lacet'], c.dt)
        cs = dict(cs, int_lacet=il)
        gaz = C.mixeur(p, T, Mz, Vb)
        course = p['cardan_course_cmd']
        action = jnp.concatenate([jnp.array([dxc, dyc]) / course, gaz])
        return B.logique_toucher(p, cs, xh, T, action, c.dt)


# ======================================================================= 2. MPC privilégié
class _MPCPerturbationExacte(M.MPC):
    def lent(self, etat, xh, Vb, t):
        """Comme M.MPC.lent, mais d_hat = perturbation EXACTE (etat['dacc_vrai'], calculée par le simulateur)."""
        p = self.p
        s0 = M.etat_modele(xh, p)
        bornes = jnp.array([1.0, 1.0, 1.0, 4.0, 4.0, 0.0]) * self.dacc_max * 2.0
        dacc = jnp.clip(etat['dacc_vrai'], -bornes, bornes)
        dacc = jnp.where(etat['coupe'] | (s0[2] - self.zs < 0.05), etat['dacc'], dacc)
        U = jnp.concatenate([etat['U'][1:], etat['U'][-1:]], 0)
        Tmax = 0.95 * C.poussee_max(p, Vb)
        X, U, K, mu, J = self.resoudre(s0, U, dacc, etat['mode'], etat['p_ref'], Tmax, etat['mu'], self.n_iter)
        return dict(etat, X=X, U=U, K=K, mu=mu, J=J, dacc=dacc, s_prec=s0, Vb=Vb, c_somme=jnp.zeros(M.NC))


class PolMPCPriv:
    """MPC iLQR de D : paramètres vrais, état vrai, perturbation exacte."""

    def __init__(self, N=20, n_iter=6, perturbation_exacte=True):
        self.N, self.n_iter, self.exacte = N, n_iter, perturbation_exacte
        self.n_lent = 4

    def _c(self, e):
        cl = _MPCPerturbationExacte if self.exacte else M.MPC
        return cl(e.p, N=self.N, n_iter=self.n_iter)

    def _dacc(self, e):
        x, p = e.x, e.p
        _, _, xp = forces_vraies(e)
        s = M.etat_modele(x, p)
        sp = M.modele(s, jnp.zeros(4), jnp.zeros(6), p)
        return jnp.concatenate([xp[3:6] - sp[3:6], xp[10:13] - sp[10:13]]).at[5].set(0.0)

    def init(self, e):
        cs = self._c(e).init(e.x, tension_vraie(e))
        return dict(cs, dacc_vrai=jnp.zeros(6))

    def lent(self, e, cs):
        cs = dict(cs, dacc_vrai=self._dacc(e))
        return self._c(e).lent(cs, e.x, tension_vraie(e), e.t)

    def rapide(self, e, cs, j):
        return self._c(e).rapide(cs, e.x, tension_vraie(e), e.t, j)


# ======================================================================= 3. MPPI à modèle exact
def cout_issue(m, x_fin, cs_fin, base_ref, t_fin=0.0):
    """Coût d'une issue simulée : au premier contact, rapports aux seuils de succès ; échecs lourdement pénalisés ;
    sans contact à la fin du déroulé, coût heuristique de l'état (écart à la référence de vitesse, inclinaison, w)."""
    xc = m['x_contact']
    xy = jnp.linalg.norm(xc[0:2])
    vz = jnp.abs(xc[5])
    vxy = jnp.linalg.norm(xc[3:5])
    q = xc[6:10]
    incl = jnp.degrees(jnp.arccos(jnp.clip(1 - 2 * (q[1] ** 2 + q[2] ** 2), -1, 1)))
    om = jnp.linalg.norm(xc[10:13])
    S = Ev.SEUILS
    r = jnp.array([xy / S['xy'], vz / S['vz'], vxy / S['vxy'], incl / S['incl_deg'], om / S['om']])
    c_td = jnp.sum(r ** 2) / 5.0 + 50.0 * jnp.sum(jnp.maximum(r - 0.85, 0.0) ** 2)
    echec = m['perte'] | m['ecrase'] | m['bascule']
    v_ref = base_ref
    incl_f = dy.inclinaison(x_fin[dy.IQ])
    c_nc = 20.0 + 3.0 * jnp.maximum(t_fin - 4.0, 0.0) + 0.5 * jnp.sum((x_fin[3:6] - v_ref) ** 2) + 20.0 * incl_f ** 2 + 0.5 * jnp.sum(x_fin[10:13] ** 2) \
        + 0.02 * jnp.sum(x_fin[0:2] ** 2)
    c = jnp.where(m['contact'], c_td, c_nc)
    return c + 1000.0 * echec


class PolMPPIExact:
    """MPPI glouton à modèle exact autour de la cascade privilégiée (voir l'en-tête du module)."""

    def __init__(self, K=128, n_rep=10, H=100, L=500, n_noeuds=11, sigma=(2.0, 2.0, 1.5, 0.12, 0.12), graine=0,
                 anticipation=False):
        self.K, self.n_rep, self.H, self.L, self.nn = K, n_rep, H, L, n_noeuds
        self.sigma = jnp.array(sigma)
        self.base = PolCascadePriv(anticipation=anticipation)
        self.n_lent = n_rep
        self.nd = len(sigma)
        self.graine = graine

    def init(self, e):
        cs = self.base.init(e)
        return dict(base=cs, plan=jnp.zeros((self.H, self.nd)), cle=jax.random.PRNGKey(self.graine) + e.key.astype(jnp.uint32),
                    cout=jnp.full((), 1e9), k_plan=jnp.zeros((), jnp.int32), coupe=cs['coupe'])

    def _bruit(self, k):
        """Séquences lissées (interpolation linéaire entre nœuds), deux échelles : sigma et sigma / 4."""
        kn, ke = jax.random.split(k)
        nz = jax.random.normal(kn, (self.K, self.nn, self.nd)) * self.sigma
        ech = jnp.where(jnp.arange(self.K) < self.K // 2, 1.0, 0.25)[:, None, None]
        nz = nz * ech
        tq = jnp.linspace(0.0, self.nn - 1.0, self.H)
        i0 = jnp.clip(jnp.floor(tq).astype(jnp.int32), 0, self.nn - 2)
        f = (tq - i0)[None, :, None]
        seq = nz[:, i0] * (1 - f) + nz[:, i0 + 1] * f
        return seq.at[0].set(0.0)                     # candidat 0 : l'ancien plan décalé, sans bruit

    def _derouler(self, e, cs_base, plan):
        cfg = Ev.cfg_eval()
        m0 = Ev._metriques0()
        m0 = dict(m0, t_contact=jnp.full((), 1e9))

        def pas(c, k):
            e, cs, m = c
            off = jnp.where(k < self.H, plan[jnp.minimum(k, self.H - 1)], 0.0)
            a, cs = self._agir(e, cs, off)
            e2, _, _, _, info = E.step(e, a, cfg)
            m2 = Ev._maj_metriques(m, e2, info, a, cs['coupe'], None, cfg.dt)
            return (e2, cs, m2), None
        (ef, csf, mf), _ = jax.lax.scan(pas, (e, cs_base, m0), jnp.arange(self.L))
        c = B.Cascade(ef.p)
        v_ref, _ = c.v_reference(csf, ef.x)
        return cout_issue(mf, ef.x, csf, v_ref, ef.t) + 1e-3 * jnp.mean(jnp.sum(plan ** 2, -1))

    def lent(self, e, cs):
        cle, k = jax.random.split(cs['cle'])
        plan0 = jnp.concatenate([cs['plan'][self.n_rep:], jnp.zeros((self.n_rep, self.nd))], 0)
        plans = plan0[None] + self._bruit(k)
        couts = jax.vmap(lambda pl: self._derouler(e, cs['base'], pl))(plans)
        i = jnp.argmin(couts)
        actif = ~cs['coupe'] & (cs['base']['t_bas'] <= 0)
        plan = jnp.where(actif, plans[i], plan0)
        return dict(cs, plan=plan, cle=cle, cout=couts[i], k_plan=jnp.zeros((), jnp.int32))

    def _agir(self, e, cs_base, off):
        a, b = self.base.rapide(e, cs_base, 0, offset=off[0:3])
        if self.nd > 3:
            actif = ~b['coupe'] & (b['t_bas'] <= 0)
            a = a.at[0:2].add(jnp.where(actif, off[3:5], 0.0))
            a = a.at[0:2].set(jnp.clip(a[0:2], -1.0, 1.0))
        return a, b

    def rapide(self, e, cs, j):
        off = cs['plan'][jnp.minimum(j, self.H - 1)]
        a, b = self._agir(e, cs['base'], off)
        return a, dict(cs, base=b, coupe=b['coupe'])
