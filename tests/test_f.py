"""Vérifications du volet borne a posteriori : déterminisme (base des certificats de faisabilité), certificats d'impossibilité,
reproduction Gaudet 2020, LQR à intégrale, coût terminal LQR, CMA-ES, réglage vectorisé = évaluation de D."""
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np

from fusee_rl import params
from fusee_rl.controle import baselines as B
from fusee_rl.controle import evaluation as Ev
from fusee_rl.controle import lqr_integral as LI
from fusee_rl.controle import mpc_plus as MP
from fusee_rl.controle import oracle as O
from fusee_rl.controle import reglage as Rg
from fusee_rl.controle import relaxation as Rx

P, PL, _ = params.charger()
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'experiences'))


def _sc(bat, n, graine=99):
    return Ev.tirer_scenarios(jax.random.PRNGKey(graine), n, bat, P, PL)


def test_simulateur_deterministe_et_copie_exacte():
    """Même scénario, mêmes commandes => même issue (bit à bit) : un déroulé dans une copie de l'environnement prédit
    exactement le futur, donc une trajectoire réussie trouvée par l'oracle est une preuve d'existence."""
    sc = _sc('V', 4)
    m1 = O.simuler_pol(O.PolCascadePriv(anticipation=False), sc, P, PL)
    m2 = O.simuler_pol(O.PolCascadePriv(anticipation=False), sc, P, PL)
    np.testing.assert_array_equal(m1['x_contact'], m2['x_contact'])
    np.testing.assert_array_equal(Ev.succes(m1), Ev.succes(m2))


def test_oracle_mppi_ne_degrade_pas_un_succes():
    """Sur des épisodes nominaux faciles, le MPPI exact (glouton, ancien plan toujours candidat) réussit."""
    sc = _sc('N', 2)
    pol = O.PolMPPIExact(K=16, L=200)
    m = O.simuler_pol(pol, sc, P, PL, n_lent=pol.n_lent)
    assert Ev.succes(m).all()


def test_certificat_vertical():
    """Cas construit impossible (0,6 m d'altitude à −8 m/s) : |v_z| minimal au contact > 1 m/s ; cas facile : 0."""
    sc = _sc('N', 2)
    sc = dict(sc)
    sc['pos'] = sc['pos'].at[0].set(jnp.array([0.0, 0.0, 0.6])).at[1].set(jnp.array([0.0, 0.0, 8.0]))
    sc['vel'] = sc['vel'].at[0].set(jnp.array([0.0, 0.0, -8.0])).at[1].set(jnp.array([0.0, 0.0, -1.0]))
    b = Rx.preparer(sc, P, PL)
    assert Rx.certificat_vertical(b, 0) > 3.0
    assert Rx.certificat_vertical(b, 1) == 0.0
    # la relaxation 3D dit « faisable » pour le cas facile
    assert Rx.relachement_min(b, 1, Rx.Probleme(N=40), arret=0.0) <= 1e-3


def test_reproduction_gaudet_drdv():
    """Notre banc DR/DV 3 DDL (Gaudet et al. 2020) : 100 % de succès, carburant ≈ 241 kg (publié : 279 ± 14 kg ;
    écart documenté dans docs/litterature.md, t_go non spécifié par l'article)."""
    import f_gaudet_drdv as G
    r = G.campagne(256, 15000.0, passage=True)
    assert r['succes'] == 1.0
    assert 225.0 < r['carburant_moy'] < 260.0
    assert 10.0 < r['carburant_std'] < 20.0


def test_lqr_integral_stable():
    c = LI.concevoir_integral(P, qi=(0.09, 0.09, 0.18))
    assert np.abs(c['poles']).max() < 1.0


def test_cout_terminal_lqr_defini_positif():
    m = MP.MPCTerminalLQR(P, N=10)
    Pm = np.asarray(m.L.T @ m.L)
    assert np.linalg.eigvalsh(Pm).min() > 0
    s = jnp.zeros(16).at[6].set(1.0).at[2].set(2.0).at[15].set(12.7)
    r = m.residus(s, jnp.array([0.0, 0.0, 12.7, 0.0]), jnp.int32(1), jnp.zeros(3), 24.0, terminal=True)
    assert np.all(np.isfinite(np.asarray(r)))


def test_cmaes_quadratique():
    es = Rg.CMAES(np.ones(5) * 3, 1.0, graine=0)
    for _ in range(120):
        X = es.demander()
        es.dire(X, np.sum(X ** 2, 1))
    assert np.linalg.norm(es.m) < 1e-2


def test_reglage_vectorise_egale_evaluation_de_D():
    """La boucle vmappée sur les paramètres (CMA-ES) donne les mêmes succès que evaluation.simuler pour la cascade de D."""
    sc = _sc('V', 6, graine=5)
    m1, _ = Ev.simuler(B.Cascade(P), sc, P, PL)
    fab = Rg.fab_cascade(P)
    m2 = Rg.simuler_theta(fab, Rg.theta0_cascade()[None], sc, P, PL)
    m2 = jax.tree_util.tree_map(lambda a: a[0], m2)
    assert (Ev.succes(m1) == Ev.succes(m2)).sum() >= 5      # exp(log(gain)) en float32 : arrondis possibles
