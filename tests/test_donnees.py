# -*- coding: utf-8 -*-
"""Les constantes d'actionneurs du simulateur (params/fusee_params.json) recalculées à partir des données réelles
du banc publiées dans donnees/ (voir donnees/README.md). CPU, ≈ 20 s.   pytest tests/test_donnees.py -q"""
import json, os, sys
import numpy as np
import pytest

RAC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RAC, 'donnees'))
import identification as I  # noqa: E402

P = json.load(open(os.path.join(RAC, 'params', 'fusee_params.json')))['parametres']
# Loi empirique publiée (modèle de comparaison, pas une constante du simulateur) : F_stat = 6,19 uV + 4,31 (uV)² [g]
F_STAT_REF = (6.19, 4.31)


def val(k):
    return float(P[k]['valeur'])


def ecart(x, ref):
    return x / ref - 1.0


@pytest.fixture(scope='module')
def paliers():
    return I.paliers_escalier()


@pytest.fixture(scope='module')
def echelons():
    return I.echelons_regime()


@pytest.fixture(scope='module')
def servo():
    d = I.servo_donnees()
    x, rms, _ = I.servo_ajuste(d)
    return d, I.servo_constantes(x), rms


# ------------------------------------------------------------------------------------------- capteurs
def test_etalonnage_jauge():
    """19 points stables (charge + décharge) : lu = 1,0017 m − 0,9 g ; la jauge est juste à 0,2 % près."""
    j = I.lire_csv('moteur/jauge_etalonnage_2026-10-20.csv')
    ok = j['stable'] == 1
    pente, zero = np.linalg.lstsq(np.c_[j['masse_ref_g'][ok], np.ones(ok.sum())], j['lu_g'][ok], rcond=None)[0]
    assert ok.sum() == 19
    assert abs(pente - 1.0) < 0.005 and abs(zero) < 3.0


# ------------------------------------------------------------------------------------------- moteur
def test_kT(paliers):
    kT, rms = I.poussee_kT(paliers)
    assert len(paliers['u']) == 39
    assert abs(ecart(kT, val('kT_haut'))) < 0.10, (kT, val('kT_haut'))
    assert rms < 0.08          # T = k_T Ω² tient à quelques % sur u ≥ 0,2


def test_kQ_Q0(paliers):
    kQ, Q0, _ = I.couple_kQ_Q0(paliers)
    assert abs(ecart(kQ, val('kQ_haut'))) < 0.25, (kQ, val('kQ_haut'))
    assert abs(ecart(Q0, val('Q0_moteur'))) < 0.25, (Q0, val('Q0_moteur'))


def test_tau_et_retard_moteur(echelons):
    td, tau = np.median(echelons[:, 2]), np.median(echelons[:, 3])
    assert len(echelons) >= 40
    assert 0.017 <= tau <= 0.045, tau
    assert 0.002 <= td <= 0.020, td
    # le simulateur retient τ et un retard dans ces mêmes bornes (plus lents que le régime au banc, cf. README)
    assert 0.017 <= val('tau_moteur') <= 0.045 and 0.002 <= val('retard_moteur') <= 0.020


def test_transitions_de_reference():
    """Ajustements publiés sur la poussée (jauge, cage) : τ du même ordre ; t_d plus grand (filtre de la jauge)."""
    r = I.lire_csv('moteur/ref_transitions_cage_2026-10-26.csv')
    assert len(r['tau_ms']) == 230
    assert 17 <= np.median(r['tau_ms']) <= 45
    assert 5 <= np.median(r['td_ms']) <= 20


def test_loi_empirique():
    d = I.paliers_pwm()
    a, b, n, rms = I.loi_empirique(d)
    assert n == 213
    ok = d['u'] <= 0.78
    Fr, Fp = I.F_stat(d['u'][ok], d['V'][ok], a, b), I.F_stat(d['u'][ok], d['V'][ok], *F_STAT_REF)
    m = Fp > 20.0                 # au-dessus de 20 g (le bas de courbe est relatif, sans intérêt)
    assert np.max(np.abs(Fr[m] / Fp[m] - 1)) < 0.05


# ------------------------------------------------------------------------------------------- servo
def test_servo_omega(servo):
    d, c, rms = servo
    assert np.degrees(rms) < 1.0
    assert abs(ecart(c['omega_s'], val('servo_omega'))) < 0.25, c


def test_servo_tau_equivalent(servo):
    """1er ordre équivalent 2ζ/ω_s (la grandeur bien identifiée, cf. README) contre servo_tau."""
    d, c, rms = servo
    assert abs(ecart(c['tau_equivalent'], val('servo_tau'))) < 0.25, c


def test_servo_retard(servo):
    """Retard commande -> tête = retard ajusté (commande -> position lue) − 4,5 ms de retard de lecture."""
    d, c, rms = servo
    assert abs(c['t_d_tete'] - val('servo_retard')) < 0.006, c


def test_servo_vitesse(servo):
    """ST3025 (12 V) mesuré contre la fiche du STS3032 (6 V) : cohérence d'ordre de grandeur seulement."""
    d, c, rms = servo
    v99, vmax = I.servo_vitesse_max(d)
    assert 0.5 < v99 / val('servo_vitesse_vide') < 2.0
    assert abs(c['v_max'] / v99 - 1) < 0.15     # la saturation du modèle ajusté = la vitesse mesurée
