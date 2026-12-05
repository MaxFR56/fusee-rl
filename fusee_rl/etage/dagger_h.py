"""DAgger de l'étage sur la distribution élargie E (volet étage), avec deux enseignants :

- 'nominal' : l'expert v2 (paramètres nominaux, mesures bruitées, son observateur), comme le volet apprentissage ;
- 'privilegie' : l'expert à connaissance parfaite de `oracle.py` (paramètres vrais, état vrai, perturbation exacte),
  utilisé SEULEMENT pour étiqueter à l'entraînement (« learning by cheating », Chen et al. 2020). La simulation tourne
  alors sans bruit, et le bruit de mesure (même loi que `evaluation.BRUIT`) est ajouté ICI à ce que voit l'élève
  (entrées et observateur de perturbation) : à l'évaluation, l'élève ne voit que des mesures bruitées, comme tous.

L'élève est la politique du volet apprentissage (`politique.PolitiqueEtage`, 16 entrées, MLP) : même architecture.
"""
import jax
import jax.numpy as jnp

from . import evaluation as Ev
from . import guidage as Gd
from . import oracle as Or
from . import politique as PE
from ..rl import politique as Pol

BAS, HAUT = jnp.array([-1.0, 0.0]), jnp.array([1.0, 1.0])


class MelangeH:
    def __init__(self, p, enseignant, params=None, eleve=False, bruit_action=0.0, tau_bruit=0.5, graine=0,
                 bruit_eleve=False):
        self.p, self.x, self.params, self.eleve = p, enseignant, params, eleve
        self.bruit_action, self.tau_bruit, self.graine, self.bruit_eleve = bruit_action, tau_bruit, graine, bruit_eleve
        self.n_lent, self.dt_ctrl = enseignant.n_lent, enseignant.dt_ctrl
        self.pol = PE.PolitiqueEtage(p, params, enseignant.dt_ctrl, enseignant.n_lent)
        self.nominal = isinstance(enseignant, Gd.GuidageEtage)

    def _mes(self, e, s):
        if not self.bruit_eleve:
            return s
        k = jax.random.fold_in(e['cle_mes'], e['i'])
        return s + Ev.BRUIT * jax.random.normal(k, s.shape)

    def init(self, s):
        k = jax.random.fold_in(jax.random.PRNGKey(self.graine), (jnp.abs(s[0]) * 1e3 + jnp.abs(s[1])).astype(jnp.int32))
        k1, k2 = jax.random.split(k)
        e = dict(cle=k1, cle_mes=k2, i=jnp.zeros((), jnp.int32), ou=jnp.zeros(2), f=jnp.zeros(PE.N_ENTREES), y=jnp.zeros(2))
        sm = self._mes(e, s)
        return dict(e, x=self.x.init(s), pol=self.pol.init(sm))

    def lent(self, e, s):
        return dict(e, x=self.x.lent(e['x'], s), pol=self.pol.lent(e['pol'], self._mes(e, s)))

    def rapide(self, e, s):
        ux, ex = self.x.rapide(e['x'], s)
        sm = self._mes(e, s)
        f = PE.caracteristiques(sm, e['pol']['dacc'], self.p)
        u = jnp.clip(Pol.appliquer(self.params, f), BAS, HAUT) if self.eleve else ux
        k1, k2 = jax.random.split(e['cle'])
        a = self.dt_ctrl / self.tau_bruit
        ou = e['ou'] * (1 - a) + jnp.sqrt(2 * a) * jax.random.normal(k2, (2,))
        u = jnp.clip(u + self.bruit_action * ou, BAS, HAUT)
        if self.nominal and (self.eleve or self.bruit_action > 0):
            # observateur de l'expert nominal : commande de guidage équivalente à la commande appliquée (comme E)
            v_app = jnp.array([(s[4] + s[6]) / self.x.phi_max, u[1]])
            ex = dict(ex, u_somme=e['x']['u_somme'] + v_app)
        ep = dict(e['pol'], u_somme=e['pol']['u_somme'] + u)
        return u, dict(e, x=ex, pol=ep, cle=k1, ou=ou, f=f, y=ux, i=e['i'] + 1)


def enregistrer(e, s, u):
    return dict(f=e['f'], y=e['y'])


def kw_expert_v3(theta):
    """Arguments de GuidageEtage de l'expert v3 (phase terminale et attitude réglées par CMA-ES sur E)."""
    th = [float(t) for t in theta]
    return dict(h_courbe=300.0, a_frein=th[0], h_term=th[1], k_term=(th[2], th[3]), phi_haut=th[4], phi_bas=th[5],
                h_vert=th[6], att=(th[7], th[8]), marge_T=min(th[9], 0.98))


def fabrique(p, enseignant, params=None, eleve=False, bruit_action=0.0, graine=0, kw_expert=None):
    """fab(ex, q, vent, rafale) pour simulation_h.simuler_gen ; renvoie aussi l'option de bruit de la simulation.
    kw_expert : arguments de GuidageEtage (défaut : expert v2, h_courbe = 300 m)."""
    kw = kw_expert or dict(h_courbe=300.0)
    if enseignant == 'nominal':
        ens = Gd.GuidageEtage(p, **kw)
        return (lambda ex, q, v, r: MelangeH(p, ens, params, eleve, bruit_action, graine=graine)), True
    return (lambda ex, q, v, r: MelangeH(p, Or.ExpertPrivilegie(q, v, r, p, **kw), params, eleve, bruit_action,
                                         graine=graine, bruit_eleve=True)), False
