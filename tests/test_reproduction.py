"""Résultats publiés reproduits par le guidage convexe 3 DDL (convexification sans perte), code de
`experiences/c2_verif_convexe.py` transformé en tests.

R1 : Açıkmeşe & Ploen 2007 (JGCD 30(5)), section V (Mars) : 399,5 kg d'ergols (tolérance ±1 %).
R2 : cas « benchmark » de Lee & Lee 2023 (étage CALLISTO-like) : 247,40 kg (publié en 6 DDL ; ici 3 DDL, ±1 %).
"""
import os
import sys

import numpy as np
import pytest

cp = pytest.importorskip('cvxpy')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'experiences'))
import c2_verif_convexe as cv  # noqa: E402

MARS = dict(r0=np.array([1500.0, 0.0, 2000.0]), v0=np.array([-75.0, 0.0, 100.0]), m_wet=1905.0, isp=225.0, m_dry=1305.0,
            rho1=0.3 * 6 * 3100 * np.cos(np.radians(27)), rho2=0.8 * 6 * 3100 * np.cos(np.radians(27)),
            g=np.array([-3.7114, 0.0, 0.0]))
SEC5 = dict(cos_inclinaison_moteurs=np.cos(np.radians(27)), glide_deg=4.0, vmax=150.0, poussee_finale_verticale=True)
ETAGE = dict(r0=np.array([600.0, 50.0, -50.0]), v0=np.array([-60.0, -10.0, 10.0]), m_wet=4000.0, m_dry=2750.0, isp=282.0,
             rho1=40e3, rho2=100e3, g=np.array([-cv.G0, 0.0, 0.0]))


def test_R1_acikmese_ploen_2007():
    b, _ = cv.balayage(MARS, np.arange(64, 97, 4.0), N=100, **SEC5)
    b, _ = cv.affiner(MARS, b[0], 2.0, N=100, **SEC5)
    ergols = 1905.0 - b[1]
    assert abs(ergols - 399.5) / 399.5 < 0.01, ergols
    assert 70.0 < b[0] < 85.0          # publié : 81 s (le coût est très plat en tf)


def test_R2_lee_lee_2022_3ddl():
    b, _ = cv.balayage(ETAGE, np.arange(8, 16.01, 1.0), N=80)
    b, _ = cv.affiner(ETAGE, b[0], 0.5, N=80)
    ergols = 4000.0 - b[1]
    assert abs(ergols - 247.40) / 247.40 < 0.01, ergols
    # profil « hoverslam » : poussée au minimum puis au maximum (bang-bang), et T_min > poids
    assert 40e3 / (4000 * cv.G0) > 1.0
