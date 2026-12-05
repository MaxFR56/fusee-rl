"""Boucle fermée de l'étage généralisée (volet étage) : même physique, même bruit, même toucher, mêmes métriques que
`evaluation.simuler`, mais le contrôleur est FABRIQUÉ PAR ÉPISODE : fab(extra_i, q_i, vent_i, rafale_i) -> contrôleur.

Usages :
- réglage vectorisé (CMA-ES) : extra = vecteur de paramètres θ, un par épisode (scénarios répétés) ;
- oracle de faisabilité : le contrôleur reçoit les paramètres VRAIS q, le vent vrai, et l'état vrai (bruit=False) ;
- évaluation ordinaire : fab ignore ses arguments (résultat identique à evaluation.simuler, testé).
"""
import jax
import jax.numpy as jnp
import numpy as np

from . import evaluation as Ev
from . import modele as Mo


def simuler_gen(fab, scen, p_nom, extra=None, bruit=True, graine=0, trace=False, pas_trace=4, enregistrer=None, t_max=None,
                keys=None):
    DT = Ev.DT
    n_pas = int((t_max or Ev.T_MAX) / DT)
    s0s, qs, vents, rafs = scen
    n = s0s.shape[0]
    if extra is None:
        extra = jnp.zeros((n, 1))
    cle = (id(fab), id(p_nom), bool(bruit), n_pas, bool(trace), pas_trace, id(enregistrer))
    if cle not in _CACHE:
        # (fab, p_nom, enregistrer) gardés en référence : leurs id ne peuvent pas être réutilisés
        _CACHE[cle] = (jax.jit(jax.vmap(_construire(fab, p_nom, bruit, n_pas, trace, pas_trace, enregistrer))), fab, p_nom, enregistrer)
    if keys is None:
        keys = jax.random.split(jax.random.PRNGKey(graine), n)
    m, tr = _CACHE[cle][0](extra, s0s, qs, vents, rafs, keys)
    return jax.tree_util.tree_map(np.asarray, m), (jax.tree_util.tree_map(np.asarray, tr) if tr is not None else None)


_CACHE = {}


def _construire(fab, p_nom, bruit, n_pas, trace, pas_trace, enregistrer):
    DT, N_SOUS = Ev.DT, Ev.N_SOUS
    facteur_bruit = 1.0 if bruit else 0.0

    def un(ex, s0, q, vent, rafale, k):
        ctrl = fab(ex, q, vent, rafale)
        n_lent = ctrl.n_lent
        mes = lambda s, kk: s + facteur_bruit * Ev.BRUIT * jax.random.normal(kk, (Mo.NS,))
        k, k0 = jax.random.split(k)
        e = ctrl.init(mes(s0, k0))
        m = dict(fin=jnp.zeros((), bool), toucher=jnp.zeros((), bool), s_toucher=s0, t=jnp.zeros(()),
                 perte=jnp.zeros((), bool), sec=jnp.zeros((), bool), incl_max=jnp.zeros(()), t_sat_vit=jnp.zeros(()))

        def pas(c, i):
            s, e, m, k = c
            k, km = jax.random.split(k)
            sm = mes(s, km)
            e = jax.lax.cond(i % n_lent == 0, lambda e_: ctrl.lent(e_, sm), lambda e_: e_, e)
            un_, e = ctrl.rapide(e, sm)
            rec = enregistrer(e, sm, un_) if enregistrer is not None else None
            u = Ev.vers_commande(p_nom, un_)
            t0 = i * DT

            def sous(c2, j):
                s2, tch, st = c2
                t = t0 + j * DT / N_SOUS
                s3 = Mo.pas_rk4(s2, u, q, DT / N_SOUS, Mo.vent_t(vent, rafale, t))
                nouveau = (s3[1] <= Ev.H_CONTACT) & ~tch
                st = jnp.where(nouveau, s3, st)
                return (jnp.where(tch, s2, s3), tch | nouveau, st), None
            (s2, tch, st), _ = jax.lax.scan(sous, (s, m['toucher'], m['s_toucher']), jnp.arange(N_SOUS))
            vivant = ~m['fin']
            dvit = jnp.abs(s2[6] - s[6]) / DT >= 0.98 * q['delta_vit'] * q.get('k_vit', 1.0)
            m2 = dict(m)
            m2['toucher'] = tch
            m2['s_toucher'] = st
            m2['t'] = jnp.where(vivant, t0 + DT, m['t'])
            m2['perte'] = m['perte'] | (vivant & (jnp.abs(s2[4]) > jnp.radians(60.0)))
            m2['sec'] = m['sec'] | (vivant & (s2[8] <= p_nom['m_sec']))
            m2['incl_max'] = jnp.maximum(m['incl_max'], jnp.where(vivant, jnp.abs(s2[4]), 0.0))
            m2['t_sat_vit'] = m['t_sat_vit'] + jnp.where(vivant & dvit, DT, 0.0)
            m2['fin'] = m['fin'] | tch | m2['perte'] | m2['sec'] | (t0 + DT >= n_pas * DT)
            s2 = jnp.where(m['fin'], s, s2)
            tr = None
            if enregistrer is not None:
                tr = dict(rec, actif=vivant)
            elif trace:
                tr = dict(s=s2, u=un_)
            return (s2, e, m2, k), tr

        (s, e, m, k), tr = jax.lax.scan(pas, (s0, e, m, k), jnp.arange(n_pas))
        m['ergols'] = s0[8] - jnp.where(m['toucher'], m['s_toucher'][8], s[8])
        if tr is not None and enregistrer is None:
            tr = jax.tree_util.tree_map(lambda a: a[::pas_trace], tr)
        return m, tr
    return un


def simuler_par_lots(fab, scen, p_nom, lot=250, graine=0, extra=None, **kw):
    """Comme simuler_gen, par lots d'épisodes (mémoire GPU bornée), avec EXACTEMENT les mêmes clés de bruit par
    épisode que l'appel en un seul lot."""
    n = scen[0].shape[0]
    keys = jax.random.split(jax.random.PRNGKey(graine), n)
    morceaux = []
    for a in range(0, n, lot):
        sc = jax.tree_util.tree_map(lambda x: x[a:a + lot], scen)
        ex = None if extra is None else extra[a:a + lot]
        morceaux.append(simuler_gen(fab, sc, p_nom, extra=ex, keys=keys[a:a + lot], **kw)[0])
    return jax.tree_util.tree_map(lambda *v: np.concatenate(v, 0), *morceaux)
