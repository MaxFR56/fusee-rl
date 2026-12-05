"""Environnement d'apprentissage par renforcement (volet apprentissage) : la boucle fermée EXACTE de l'évaluation de D, pas à pas.

Un pas = 10 ms : action de la politique y (3, mêmes sorties que la politique amortie) -> commande (δx_c, δy_c, T_c)
-> PI de roulis + mixeur + logique de toucher communs -> simulateur de B (500 Hz, retards, vent, bruits) ->
estimateur commun -> métriques de D (`evaluation._maj_metriques`) -> observation (caractéristiques de
`politique.caracteristiques`, observateur de perturbation à 25 Hz).

Randomisation de domaine : chaque épisode est un tirage de la batterie V (`evaluation.tirer_un`) : états initiaux,
paramètres physiques dans les plages de la fiche de paramètres (masse, CdG, inertie, poussée, moteurs, servo, retards, capteurs),
vent 0-4 m/s avec turbulence. Graines d'entraînement disjointes de la graine de test (les clés viennent de PPO).

Récompense (justification : docs/apprentissage.md §3) — cohérente avec le critère de D :
  r_t = − dt [ coût d'étape du MPC de D (suivi de la même référence de vitesse, inclinaison, ω, dépassement
               d'inclinaison permise) ] − λ_Δ ‖Δy‖²
        + au premier contact : R_succès · 1[seuils de succès de D] − pénalités graduées (xy, v_z, v_xy, θ)
        − R_échec à l'écrasement / basculement / perte de contrôle / délai (premier instant où D les compte).
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .. import dynamique as dy
from .. import env as E
from ..controle import commun as C
from ..controle import estimateur as est
from ..controle import evaluation as Ev
from ..controle import mpc as M
from . import politique as Pol

N_PRIV = 14


class EtatRL(NamedTuple):
    e: E.Etat
    es: est.EtatEst
    xh: jnp.ndarray
    Vb: jnp.ndarray
    cs: dict
    m: dict
    k: jnp.ndarray
    y_prec: jnp.ndarray


class Recompense(NamedTuple):
    vxy: float = 0.5
    vz: float = 1.0
    pxy: float = 0.05
    incl: float = 2.0
    om: float = 0.5
    viol_incl: float = 30.0
    du: float = 0.02
    succes: float = 10.0
    echec: float = 10.0
    bascule: float = 20.0
    term_xy: float = 2.0
    term_v: float = 2.0
    term_incl: float = 2.0


def _ctrl(p):
    return Pol.Politique(p, None)


def reinitialiser(key, p_nom, plages, batterie='V'):
    cfg = Ev.cfg_eval()
    sc = Ev.tirer_un(key, batterie, p_nom, plages)
    e, z = Ev._reset_scenario(sc, cfg, p_nom, plages)
    es = est.init(z, p_nom)
    es, xh, Vb = est.pas(es, z, p_nom, cfg.dt)
    ctrl = _ctrl(p_nom)
    cs = ctrl.init(xh, Vb)
    cs = ctrl.lent(cs, xh, Vb, 0.0)
    return EtatRL(e=e, es=es, xh=xh, Vb=Vb, cs=cs, m=Ev._metriques0(), k=jnp.zeros((), jnp.int32), y_prec=jnp.zeros(3))


def observer(s: EtatRL, p_nom):
    return Pol.caracteristiques(M.etat_modele(s.xh, p_nom), s.cs['dacc'], s.Vb, p_nom)


def privilegie(s: EtatRL, p_nom):
    """Entrées supplémentaires du CRITIQUE seulement (entraînement) : état vrai, vent, paramètres tirés."""
    x, p = s.e.x, s.e.p
    R = dy.quat_rot(s.xh[6:10])
    psi = jnp.arctan2(R[1, 0], R[0, 0])
    c, sn = jnp.cos(psi), jnp.sin(psi)
    RzT = jnp.array([[c, sn, 0.0], [-sn, c, 0.0], [0.0, 0.0, 1.0]])
    vent = RzT @ E.vent_total(s.e, s.e.t)
    return jnp.concatenate([RzT @ x[0:3] / 10.0, RzT @ x[3:6] / 3.0, vent / 4.0,
                            jnp.array([p['masse'] / p_nom['masse'] - 1.0, p['kT_haut'] / p_nom['kT_haut'] - 1.0,
                                       (p['cdg'][2] - p_nom['cdg'][2]) * 50.0, s.e.t / Ev.T_MAX,
                                       s.m['contact'].astype(jnp.float32)])])


def _succes_contact(x):
    xy = jnp.linalg.norm(x[0:2])
    vz = x[5]
    vxy = jnp.linalg.norm(x[3:5])
    q = x[6:10]
    incl = jnp.degrees(jnp.arccos(jnp.clip(1 - 2 * (q[1] ** 2 + q[2] ** 2), -1, 1)))
    om = jnp.linalg.norm(x[10:13])
    S = Ev.SEUILS
    ok = (xy <= S['xy']) & (jnp.abs(vz) <= S['vz']) & (vxy <= S['vxy']) & (incl <= S['incl_deg']) & (om <= S['om'])
    return ok, xy, vz, vxy, jnp.radians(incl)


def pas(s: EtatRL, y, p_nom, w: Recompense = Recompense()):
    """Un pas de 10 ms. Renvoie (nouvel état, récompense, fini, info). Pas de réinitialisation ici (voir pas_auto)."""
    cfg = Ev.cfg_eval()
    dt = cfg.dt
    ctrl = _ctrl(p_nom)
    Tmax = 0.95 * C.poussee_max(p_nom, s.Vb)
    c = Pol.sortie_vers_commande(y, p_nom, Tmax)
    a, cs = Pol.appliquer_commande(p_nom, s.cs, s.xh, s.Vb, c, dt)
    e2, z, _, _, info = E.step(s.e, a, cfg)
    es2, xh2, Vb2 = est.pas(s.es, z, p_nom, dt)
    m2 = Ev._maj_metriques(s.m, e2, info, a, cs['coupe'], p_nom, dt)
    k2 = s.k + 1
    cs = jax.lax.cond(k2 % ctrl.n_lent == 0, lambda c_: ctrl.lent(c_, xh2, Vb2, 0.0), lambda c_: c_, cs)
    # ---- récompense
    m, x = s.m, e2.x
    vol = ~m['fin'] & ~m['contact']
    st = M.etat_modele(x, p_nom)
    h = x[2] - C.hauteur_cdg_au_sol(e2.p)
    dxy = jnp.sqrt(jnp.sum(x[0:2] ** 2) + 1e-4)
    vxy_n = jnp.sqrt(jnp.sum(x[3:5] ** 2) + 1e-4)
    vref_xy = -0.9 * x[0:2] / jnp.sqrt(1.0 + (0.9 * dxy / C.Tache.v_h_max) ** 2)
    vref_z = C.vz_reference(h, dxy, vxy_n)
    incl = info['inclinaison']
    th = C.incl_max_hauteur(h)
    cout = (w.vxy * jnp.sum((x[3:5] - vref_xy) ** 2) + w.vz * (x[5] - vref_z) ** 2 + w.pxy * dxy ** 2
            + w.incl * incl ** 2 + w.om * jnp.sum(x[10:13] ** 2) + w.viol_incl * jnp.maximum(incl - th, 0.0) ** 2)
    r = -jnp.where(vol, dt * cout + w.du * jnp.sum((y - s.y_prec) ** 2), 0.0)
    premier = m2['contact'] & ~m['contact'] & ~m['fin']
    ok, xy, vz, vxy, inc = _succes_contact(m2['x_contact'])
    r_c = (w.succes * ok - w.term_xy * jnp.minimum(xy / 0.5, 4.0) ** 2 - w.term_v * (jnp.minimum(jnp.abs(vz), 4.0) ** 2 + 10 * jnp.minimum(vxy, 2.0) ** 2)
           - w.term_incl * jnp.minimum(inc / jnp.radians(5.0), 4.0) ** 2) * 0.25
    r = r + jnp.where(premier, r_c + 0.75 * w.succes * ok, 0.0)
    nouveau = lambda k: m2[k] & ~m[k]
    r = r - w.echec * (nouveau('ecrase') | nouveau('perte')) - w.bascule * nouveau('bascule')
    delai = m2['fin'] & ~m['fin'] & ~m2['contact']
    r = r - w.echec * delai
    s2 = EtatRL(e=e2, es=es2, xh=xh2, Vb=Vb2, cs=cs, m=m2, k=k2, y_prec=jnp.where(vol, y, s.y_prec))
    return s2, r, m2['fin'], dict(premier=premier, succes_contact=premier & ok, fin=m2['fin'] & ~m['fin'])


def pas_auto(s, y, key, p_nom, plages, w=Recompense(), batterie='V'):
    s2, r, fini, info = pas(s, y, p_nom, w)
    s_new = reinitialiser(key, p_nom, plages, batterie)
    s3 = jax.tree_util.tree_map(lambda a, b: jnp.where(fini, a, b), s_new, s2)
    return s3, r, fini, info
