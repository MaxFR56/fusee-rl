"""Marqueur `lent` posé à la collecte.

Les tests longs sont listés ici de façon centralisée. Un test peut aussi être décoré directement avec @pytest.mark.lent.

  pytest -m "not lent"   sous-ensemble rapide (≈ 3 min sur CPU) : paramètres, données du banc, étage, latence,
                         cas limites rapides du simulateur
  pytest                 suite complète (≈ 8 min sur GPU)

Durées indicatives.
"""
import pytest

# fichier entier
FICHIERS_LENTS = {
    'test_f.py',             # oracle, MPPI exact, CMA-ES, relaxation convexe
    'test_reproduction.py',  # R1 (40 s) et R2 (30 s) : solveurs convexes CVXPY sur CPU
}
# tests isolés (> 10 s sous charge)
TESTS_LENTS = {
    'test_controle.py::test_modele_mpc_proche_du_simulateur',          # 158 s sous charge
    'test_controle.py::test_atterrissage_nominal',                     # 142 s (MPC) + 49 s (cascade)
    'test_controle.py::test_ilqr_fait_baisser_le_cout',                # 38 s
    'test_controle.py::test_estimateur_converge_sans_bruit',           # 21 s
    'test_controle.py::test_signe_du_couple_de_roulis',                # 10 s
    'test_rl.py::test_environnement_rl_et_une_mise_a_jour_ppo',        # 253 s
    'test_rl.py::test_collecte_dagger_et_politique_en_boucle_fermee',  # 166 s
    'test_rl.py::test_observateur_identique_au_mpc',                   # 47 s
    'test_rl.py::test_regression_apprend_une_loi_lineaire',            # 40 s
    'test_dynamique.py::test_api_env',                                 # 46 s
    'test_dynamique.py::test_debit_gpu',
    'test_dynamique.py::test_linearisation_poles_commandabilite',
    'test_dynamique.py::test_retard_servo',
    'test_dynamique.py::test_basculement',
    'test_dynamique.py::test_retard_gps',
    'test_dynamique.py::test_symetrie_miroir_cardan',
    'test_dynamique.py::test_invariance_lacet',                        # 9 s
    'test_etage.py::test_poussee_min_superieure_au_poids_et_chute_libre',  # 12 s
    'test_etage.py::test_simulation_generalisee_identique_et_cascade',     # 18 s
}


def pytest_collection_modifyitems(config, items):
    for item in items:
        fichier = item.path.name
        nom = '%s::%s' % (fichier, item.originalname)
        if fichier in FICHIERS_LENTS or nom in TESTS_LENTS:
            item.add_marker(pytest.mark.lent)
