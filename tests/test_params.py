# -*- coding: utf-8 -*-
"""Tests de cohérence de la fiche de paramètres. pytest tests/test_params.py
Ne relance pas FreeCAD : utilise params/cad_extrait.json et profil_ext.json déjà extraits."""
import json, math, os, sys
import numpy as np
import pytest

RAC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAR = os.path.join(RAC, 'params')
sys.path.insert(0, PAR)


SORTIES = ['masses_cad.json', 'propulsion.json', 'aero.json', 'fusee_params.json', 'fusee_params.md']


@pytest.fixture(scope='module')
def fiche():
    # construire_params.main() réécrit les fiches de params/ : on les remet telles quelles après le test,
    # sinon lancer pytest change les paramètres utilisés par les campagnes
    import construire_params
    avant = {f: open(os.path.join(PAR, f), 'rb').read() for f in SORTIES if os.path.exists(os.path.join(PAR, f))}
    try:
        out = construire_params.main()
        masses = json.load(open(os.path.join(PAR, 'masses_cad.json')))
    finally:
        for f, b in avant.items():
            open(os.path.join(PAR, f), 'wb').write(b)
    out['_masses_test'] = masses
    return out


@pytest.fixture(scope='module')
def masses(fiche):
    return fiche['_masses_test']


def v(fiche, k):
    return np.asarray(fiche['parametres'][k]['valeur'], float)


def test_format_et_unites(fiche):
    types = {'CAO', 'mesure pendule', 'fiche', 'littérature', 'estimation', 'calcul'}
    for k, p in fiche['parametres'].items():
        assert set(p) >= {'valeur', 'unite', 'source', 'type_source', 'plage'}, k
        assert p['unite'], k
        assert p['type_source'] in types, (k, p['type_source'])
        if p['plage'] is not None and np.ndim(p['valeur']) == 0:
            lo, hi = p['plage']
            assert lo <= p['valeur'] + 1e-12 and p['valeur'] <= hi + 1e-12, (k, p['plage'], p['valeur'])
    # unités attendues des grandeurs clés
    assert fiche['parametres']['masse']['unite'] == 'kg'
    assert fiche['parametres']['inertie_cdg']['unite'] == 'kg.m2'
    assert fiche['parametres']['cdg']['unite'] == 'm'


def test_masse_totale_egale_somme(masses, fiche):
    tot = sum(r[1] for r in masses['detail']) * 1e-3
    assert abs(tot - v(fiche, 'masse')) < 1e-4
    postes = sum(p['masse_g'] for p in masses['par_poste_g'].values()) * 1e-3
    assert abs(postes - tot) < 1e-3
    # corps + cadre + bloc = total
    s = v(fiche, 'masse_corps') + v(fiche, 'masse_cadre') + v(fiche, 'masse_bloc_moteur')
    assert abs(s - v(fiche, 'masse')) < 1e-4


def test_masse_plausible(fiche):
    m = float(v(fiche, 'masse'))
    assert 1.0 < m < 1.6      # 1,08-1,24 kg pour les versions V1-V2k (historique de la CAO), + câblage V2l
    assert 0.12 < float(v(fiche, 'masse_bloc_moteur')) < 0.18


def test_inertie_definie_positive_et_triangle(fiche):
    for k in ('inertie_cdg', 'inertie_corps_cdg', 'inertie_bloc_moteur_cdg', 'inertie_cadre_cdg'):
        I = v(fiche, k)
        assert np.allclose(I, I.T, atol=1e-12), k
        w = np.linalg.eigvalsh(I)
        assert (w > 0).all(), k
        assert w[0] + w[1] >= w[2] * (1 - 1e-6), k    # inégalité triangulaire des moments principaux


def test_inertie_huygens_coherente(fiche):
    """I_total(CdG) = Σ [I_k(CdG_k) + m_k (|d|² 1 − d dᵀ)] sur corps / cadre / bloc."""
    C = v(fiche, 'cdg'); tot = np.zeros((3, 3))
    for m_, c_, I_ in (('masse_corps', 'cdg_corps', 'inertie_corps_cdg'), ('masse_cadre', 'cdg_cadre', 'inertie_cadre_cdg'),
                       ('masse_bloc_moteur', 'cdg_bloc_moteur', 'inertie_bloc_moteur_cdg')):
        d = v(fiche, c_) - C; m = float(v(fiche, m_))
        tot += v(fiche, I_) + m * (d @ d * np.eye(3) - np.outer(d, d))
    assert np.allclose(tot, v(fiche, 'inertie_cdg'), rtol=1e-3, atol=1e-7)


def test_cdg_plausible(fiche):
    c = v(fiche, 'cdg')
    assert np.hypot(c[0], c[1]) < 0.005             # fusée axisymétrique à quelques mm près
    assert 0.10 < c[2] < 0.18                       # au-dessus du cardan, sous le bas de la batterie
    cm = v(fiche, 'cdg_mobile')
    assert np.linalg.norm(cm) < 0.003               # cardan équilibré (moteurs symétriques)
    I = v(fiche, 'inertie_cdg')
    assert I[0, 0] > 5 * I[2, 2]                    # corps élancé : tangage >> roulis


def test_rotor_inertie_ordre_de_grandeur(fiche):
    J = float(v(fiche, 'J_rotor'))
    assert 2e-6 < J < 1.2e-5
    # hélice 4,3 g de rayon 64,7 mm : entre une barre mince (m R²/3) et 1/10
    Jh = 4.3e-3 * 0.0647 ** 2
    assert Jh / 12 < J < Jh / 2


def test_propulsion_coherente(fiche):
    import propulsion
    # régime établi : couple moteur = couple aéro + pertes
    r = propulsion.regime(0.6, 22.2)
    M = propulsion.M
    assert abs(M['Kt'] * r['I_m'] - (M['Q0'] + r['Q'])) < 1e-6
    # fiche EMAX : 2020 g à pleine charge 6S -> modèle à 24 V dans ±10 %
    T24 = propulsion.regime(1.0, 24.0)['T'] / 9.80665 * 1e3
    assert abs(T24 - 2020) / 2020 < 0.10
    # vol stationnaire possible avec marge, gaz < 0,8
    assert float(v(fiche, 'poussee_sur_poids_max')) > 1.5
    assert all(0.3 < u < 0.8 for u in fiche['parametres']['gaz_vol_stationnaire']['valeur'])
    kb = float(v(fiche, 'coax_poussee_bas'))
    assert 0.6 < kb < 0.9


def test_cardan(fiche):
    import construire_params as cp
    assert abs(math.degrees(cp.theta_vers_phi(math.radians(15))) - 22.3) < 0.2
    assert 0.6 < cp.dtheta_dphi(0.0) < 0.7
    assert float(v(fiche, 'cardan_butee')) > float(v(fiche, 'cardan_course_cmd'))


def test_aero_signes(fiche):
    # nez en avant : centre de poussée sous le CdG -> stable ; culot en avant : instable
    zc = float(v(fiche, 'cdg')[2])
    assert float(v(fiche, 'z_cp_montee')) < zc
    assert float(v(fiche, 'somme_CNa_dz_descente')) < 0
