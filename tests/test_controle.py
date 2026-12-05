"""Vérifications du volet commande optimale : mixeur, estimateur, guidage, modèle du MPC, iLQR, boucle fermée, statistiques."""
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fusee_rl import dynamique as dy
from fusee_rl import env as E
from fusee_rl import params
from fusee_rl.controle import baselines as B
from fusee_rl.controle import commun as C
from fusee_rl.controle import estimateur as est
from fusee_rl.controle import evaluation as Ev
from fusee_rl.controle import mpc as M

P, PL, _ = params.charger()


def test_mixeur_inverse_le_modele_moteur():
    """Gaz du mixeur -> régimes établis du simulateur -> poussée et couple de roulis demandés (modèle statique)."""
    Vb = 22.0
    kT, kQ = C.coefs_rotors(P)
    for T, Mz in ((12.0, 0.0), (18.0, 0.01), (8.0, -0.01)):
        g = C.mixeur(P, T, Mz, Vb)
        w, _ = dy.moteur_regime_etabli(P, g, Vb, kQ)
        np.testing.assert_allclose(float(jnp.sum(kT * w * w)), T, rtol=2e-3)
        np.testing.assert_allclose(float(kQ[0] * w[0] ** 2 - kQ[1] * w[1] ** 2), Mz, atol=2e-4)


def test_signe_du_couple_de_roulis():
    """M_z > 0 demandé au mixeur => accélération angulaire w_z > 0 dans le simulateur (hélice haute CW vue de dessus)."""
    p0 = dict(P)
    p0['J_rotor'] = jnp.float32(0.0)
    kT, kQ = C.coefs_rotors(P)
    g = C.mixeur(P, 12.0, 0.02, 22.0)
    w, _ = dy.moteur_regime_etabli(P, g, 22.0, kQ)
    x = dy.etat_initial(pos=(0.0, 0.0, 10.0), w=tuple(np.asarray(w)), soc=0.9)
    assert float(dy.derivee(x, jnp.concatenate([jnp.zeros(2), g]), jnp.zeros(3), p0)[12]) > 0


def test_t_go_quartique():
    r, v = jnp.array([3.0, -2.0, 8.0]), jnp.array([0.5, 0.0, -1.0])
    g, G = 9.81, 1.0
    t = float(B.t_go_optimal(r, v, g, G))
    f = (G + g * g / 2) * t ** 4 - 2 * float(v @ v) * t ** 2 - 12 * float(v @ r) * t - 18 * float(r @ r)
    assert abs(f) < 1e-3 * 18 * float(r @ r)


def test_estimateur_converge_sans_bruit():
    """Vol en boucle ouverte (gaz du stationnaire) depuis 5 m, sans bruit ni vent : l'estimateur suit la position et la
    vitesse vraies à quelques cm près (dérive lente de la fusée : mode instable et balourd)."""
    import dataclasses
    cfg = dataclasses.replace(Ev.cfg_eval(), bruit=False)
    sc = jax.tree_util.tree_map(lambda a: a[0], Ev.tirer_scenarios(jax.random.PRNGKey(0), 1, 'N', P, PL))
    sc.update(pos=jnp.array([1.0, -1.0, 5.0]), vel=jnp.zeros(3), q=jnp.array([1.0, 0, 0, 0]), om=jnp.zeros(3))
    e, z = Ev._reset_scenario(sc, cfg, P, PL)
    _, g0 = E.gaz_stationnaire(e.p, e.x[dy.ISOC])
    es = est.init(z, P)
    pas = jax.jit(lambda e, es, a: (lambda r: (r[0], r[1], est.pas(es, r[1], P, cfg.dt)))(E.step(e, a, cfg)))
    a = jnp.concatenate([jnp.zeros(2), g0])
    for _ in range(150):
        e, z, (es, xh, Vb) = pas(e, es, a)
    assert float(jnp.linalg.norm(xh[0:3] - e.x[0:3])) < 0.1
    assert float(jnp.linalg.norm(xh[3:6] - e.x[3:6])) < 0.1
    assert 15.0 < float(Vb) < 25.3


def test_modele_mpc_proche_du_simulateur():
    """Le modèle réduit du MPC prédit le simulateur complet (vent nul) sur 0,4 s (descente à 1 m/s, cardan incliné)."""
    w0, _ = E.gaz_stationnaire(P, 0.9)
    x = dy.etat_initial(pos=(0.0, 0.0, 10.0), vel=(1.0, 0.0, -1.0), w=tuple(np.asarray(w0)), soc=0.9)
    s = M.etat_modele(x, P)
    c = jnp.array([0.02, -0.03, float(P['masse'] * P['gravite']), 0.0])
    gaz = C.mixeur(P, c[2], c[3], 22.0)
    u = jnp.concatenate([c[0:2], gaz])
    for _ in range(10):
        s = M.pas_modele(s, c, jnp.zeros(6), P, 0.04)
        for _ in range(20):
            x = dy.pas_rk4(x, u, jnp.zeros(3), P, 0.002)
    # horizontal et attitude : bon accord ; vertical : le modèle ignore l'effet de la vitesse axiale sur la poussée
    # (en descente à 1 m/s le simulateur pousse ~2 % de plus) -> absorbé en ligne par la perturbation estimée d_hat
    assert float(jnp.linalg.norm(s[0:2] - x[0:2])) < 0.03
    assert abs(float(s[2] - x[2])) < 0.15
    assert float(jnp.linalg.norm(s[3:6] - x[3:6])) < 0.6
    # attitude : en boucle ouverte (cardan incliné) la fusée s'incline de ~17° en 0,4 s ; le modèle (sans aéro du
    # fuselage ni ailerons) en prédit ~14° : écart < 5°, rattrapé par la perturbation angulaire estimée et le retour d'état
    ang = 2 * jnp.arccos(jnp.clip(jnp.abs(jnp.dot(s[6:10], x[6:10])), 0.0, 1.0))
    assert float(jnp.degrees(ang)) < 5.0


def test_ilqr_fait_baisser_le_cout():
    mpc = M.MPC(P)
    w0, _ = E.gaz_stationnaire(P, 0.9)
    x = dy.etat_initial(pos=(2.0, -1.0, 6.0), vel=(0.0, 0.5, -1.0), w=tuple(np.asarray(w0)), soc=0.9)
    s0 = M.etat_modele(x, P)
    Tmax = 0.95 * C.poussee_max(P, 22.0)
    U0 = mpc.rollout_politique(s0, 1, jnp.zeros(3), Tmax)
    J0 = float(mpc.cout_traj(mpc.rollout(s0, U0, jnp.zeros(6)), U0, 1, jnp.zeros(3), Tmax))
    X, U, K, mu, J = jax.jit(lambda: mpc.resoudre(s0, U0, jnp.zeros(6), 1, jnp.zeros(3), Tmax, jnp.float32(1e-2), 10))()
    assert float(J) < 0.9 * J0
    lo, hi = mpc.bornes(Tmax)
    assert bool(jnp.all((U >= lo - 1e-6) & (U <= hi + 1e-6)))


@pytest.mark.parametrize('nom', ['cascade', 'mpc'])
def test_atterrissage_nominal(nom):
    """Batterie N (paramètres nominaux, sans vent) : 8 épisodes, au moins 7 réussis, erreur XY médiane < 0,3 m."""
    ctrl = B.Cascade(P) if nom == 'cascade' else M.MPC(P)
    sc = Ev.tirer_scenarios(jax.random.PRNGKey(7), 8, 'N', P, PL)
    m, _ = Ev.simuler(ctrl, sc, P, PL, oracle=True)
    s = Ev.succes(m)
    xy = Ev.grandeurs_contact(m)[0]
    assert s.sum() >= 7, (s, xy)
    assert np.median(xy[m['contact']]) < 0.3


def test_statistiques():
    p, lo, hi = Ev.wilson(95, 100)
    assert abs(p - 0.95) < 1e-12 and 0.88 < lo < 0.90 and 0.97 < hi < 0.99
    s1 = np.array([True] * 10 + [False] * 5)
    s2 = np.array([True] * 5 + [False] * 10)
    b, c, pv = Ev.mcnemar(s1, s2)
    assert (b, c) == (5, 0) and abs(pv - 2 * 1 / 32) < 1e-12
