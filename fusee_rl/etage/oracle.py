"""Oracle de faisabilité de l'étage (volet étage ; même logique que `fusee_rl/controle/oracle.py` du volet borne a posteriori).

- PREUVE DE FAISABILITÉ : un contrôleur à connaissance parfaite (paramètres VRAIS de l'épisode, état VRAI sans bruit,
  perturbation d'accélération EXACTE au temps courant, vent compris) est simulé dans le simulateur vrai (même
  scénario, même physique). S'il réussit, une commande réussie existe : c'est une preuve d'existence.
  Son échec ne prouve rien (l'oracle n'est pas un optimiseur global).
- PREUVE D'IMPOSSIBILITÉ : borne de freinage vertical optimiste (poussée efficace maximale dès t = 0 et toujours
  verticale, sans retard moteur ; masse minimale compatible ; traînée verticale majorée). Si même ainsi l'étage arrive
  au sol à |v_z| > 2 m/s, aucun contrôleur ne peut réussir.
"""
import jax
import jax.numpy as jnp
import numpy as np

from . import guidage as Gd
from . import modele as Mo


def params_vrais(q):
    """Paramètres « efficaces » vus par un planificateur qui connaît les facteurs tirés de l'épisode : poussée efficace
    k_T T (bornes comprises), vitesse du cardan, bras, inertie et traînée vrais. La commande normalisée reste la même
    (T_c,eff normalisée par [k_T T_min, k_T T_max] = T_c normalisée par [T_min, T_max])."""
    kT = q.get('k_T', 1.0)
    pv = dict(q)
    pv['T_min'], pv['T_max'] = kT * q['T_min'], kT * q['T_max']
    pv['delta_vit'] = q['delta_vit'] * q.get('k_vit', 1.0)
    pv['l0'], pv['l1'] = q['l0'] * q.get('k_l', 1.0), q['l1'] * q.get('k_l', 1.0)
    pv['J0'], pv['J1'] = q['J0'] * q.get('k_J', 1.0), q['J1'] * q.get('k_J', 1.0)
    pv['CdA_ax'], pv['CdA_lat'] = q['CdA_ax'] * q.get('k_aero', 1.0), q['CdA_lat'] * q.get('k_aero', 1.0)
    for k in ('k_T', 'k_vit', 'k_l', 'k_J', 'k_aero'):
        pv[k] = jnp.float32(1.0)
    return pv


class ExpertPrivilegie:
    """Expert hiérarchique (guidage iLQR + attitude) avec paramètres vrais, état vrai et perturbation exacte."""
    nom = 'expert privilégié (oracle)'

    def __init__(self, q, vent, rafale, p_nom, **kw_guidage):
        self.q, self.vent, self.rafale, self.p_nom = q, vent, rafale, p_nom
        self.kT = q.get('k_T', 1.0)
        self.pv = params_vrais(q)
        self.g = Gd.GuidageEtage(self.pv, **kw_guidage)
        self.n_lent, self.dt_ctrl = self.g.n_lent, self.g.dt_ctrl

    def _s(self, s):
        return s.at[7].set(self.kT * s[7])        # poussée réelle (efficace) dans le repère du planificateur

    def _dacc_exact(self, s, t):
        """Accélération vraie (simulateur, vent vrai au temps t) − accélération du modèle point matériel du guidage."""
        u = jnp.array([s[6], s[7]])               # actionneurs tenus (la dynamique des actionneurs n'entre pas ici)
        vraie = Mo.derivee(s, u, self.q, Mo.vent_t(self.vent, self.rafale, t))[2:4]
        se = self._s(s)
        y = jnp.array([se[0], se[1], se[2], se[3], se[8]])
        modele = self.g.deriv_pm(y, se[4] + se[6], se[7], jnp.zeros(2))[2:4]
        return vraie - modele

    def init(self, s):
        e = self.g.init(self._s(s))
        return dict(g=e, t=jnp.zeros(()))

    def lent(self, e, s):
        """Comme GuidageEtage.lent, mais avec la perturbation EXACTE au lieu de l'estimation filtrée."""
        g, eg = self.g, e['g']
        dacc = jnp.clip(self._dacc_exact(s, e['t']), -6.0, 6.0)
        ec = eg['t_plan']
        tf_c = jnp.maximum(eg['tf'] - ec, g.tf_min)
        G, V, K, mu, J, tf = g.choisir(g.etat_g(self._s(s)), eg['V'], eg['tf'], ec, tf_c, dacc, eg['mu'], g.n_iter,
                                       g.facteurs)
        eg = dict(eg, G=G, V=V, K=K, mu=mu, J=J, tf=tf, t_plan=jnp.zeros(()), dacc=dacc, s_prec=s,
                  u_somme=jnp.zeros(2), premier=jnp.zeros((), bool))
        return dict(g=eg, t=e['t'])

    def rapide(self, e, s):
        un, eg = self.g.rapide(e['g'], self._s(s))
        return un, dict(g=eg, t=e['t'] + self.dt_ctrl)


# ======================================================================= certificat d'impossibilité (vertical)
def borne_freinage(s0, q, dt=0.01, t_max=120.0, v_h_max=80.0):
    """Intègre la descente la plus freinée possible (optimiste) : poussée efficace k_T T_max verticale dès t = 0, masse
    qui diminue au débit maximal (la plus légère possible), traînée verticale majorée par
    ½ ρ k_aero max(CdA) |v_z| √(v_z² + v_h_max²) (v_h_max majore la vitesse horizontale relative à l'air).
    Renvoie (v_z au sol (m/s, < 0), altitude où v_z ≥ 0 si l'étage s'arrête avant le sol (sinon 0))."""
    kT = float(q.get('k_T', 1.0))
    Tm = kT * float(q['T_max'])
    mdot = Tm / (float(q['isp']) * float(q['g0']))
    cda = float(q.get('k_aero', 1.0)) * max(float(q['CdA_ax']), float(q['CdA_lat']))
    rho, g = float(q['rho']), float(q['g'])
    z, vz, m = float(s0[1]), float(s0[3]), float(s0[8])
    m_sec = 2750.0
    t = 0.0
    while z > 0.1 and t < t_max:
        D = 0.5 * rho * cda * abs(vz) * np.sqrt(vz * vz + v_h_max ** 2)
        T = Tm if m > m_sec else 0.0
        a = (T + (D if vz < 0 else -D)) / m - g
        vz += a * dt
        z += vz * dt
        m = max(m - (mdot if m > m_sec else 0.0) * dt, m_sec)
        t += dt
        if vz >= 0:
            return 0.0, z
    return vz, 0.0


def certificats_impossibilite(scen, seuil_vz=2.0):
    """Pour chaque épisode : True si la borne de freinage optimiste arrive au sol à |v_z| > seuil (impossible).
    Renvoie aussi la vitesse au sol de la borne (0 si l'étage peut s'arrêter avant le sol)."""
    s0, q = np.asarray(scen[0]), jax.tree_util.tree_map(np.asarray, scen[1])
    n = s0.shape[0]
    imp, vsol, hstop = np.zeros(n, bool), np.zeros(n), np.zeros(n)
    for i in range(n):
        qi = {k: (v[i] if np.ndim(v) else v) for k, v in q.items()}
        vz, h = borne_freinage(s0[i], qi)
        vsol[i], hstop[i] = vz, h
        imp[i] = vz < -seuil_vz
    return imp, vsol, hstop
