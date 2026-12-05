"""Vérifications du volet apprentissage : caractéristiques de la politique, observateur de perturbation, collecte DAgger,
régression, environnement RL, PPO (une mise à jour), sauvegarde."""
import os

import jax
import jax.numpy as jnp
import numpy as np

from fusee_rl import dynamique as dy
from fusee_rl import env as E
from fusee_rl import params
from fusee_rl.controle import evaluation as Ev
from fusee_rl.controle import mpc as M
from fusee_rl.rl import amortissement as A
from fusee_rl.rl import env_rl as R
from fusee_rl.rl import politique as Pol
from fusee_rl.rl import ppo

P, PL, _ = params.charger()


def _etat(psi):
    """État du modèle réduit tourné de psi autour de la verticale (même situation physique)."""
    Rz = jnp.array([[jnp.cos(psi), -jnp.sin(psi), 0.0], [jnp.sin(psi), jnp.cos(psi), 0.0], [0.0, 0.0, 1.0]])
    p = Rz @ jnp.array([3.0, -2.0, 6.0])
    v = Rz @ jnp.array([0.5, 0.8, -1.2])
    q = dy.quat_mul(dy.quat_axe_angle(jnp.array([0.0, 0.0, 1.0]), psi),
                    dy.quat_mul(dy.quat_axe_angle(jnp.array([0.6, 0.8, 0.0]), 0.2),
                                dy.quat_axe_angle(jnp.array([0.0, 0.0, 1.0]), 0.7)))
    s = jnp.concatenate([p, v, q, jnp.array([0.1, -0.2, 0.05]), jnp.array([0.02, -0.03]), jnp.array([13.0])])
    dacc = jnp.concatenate([Rz @ jnp.array([0.3, -0.1, 0.2]), jnp.array([0.5, -0.4, 0.0])])
    return s, dacc


def test_caracteristiques_invariantes_en_lacet():
    f0 = Pol.caracteristiques(*_etat(0.0), 22.0, P)
    assert f0.shape == (Pol.N_ENTREES,)
    for psi in (0.9, -2.5, 3.0):
        np.testing.assert_allclose(np.asarray(Pol.caracteristiques(*_etat(psi), 22.0, P)), np.asarray(f0), atol=2e-5)


def test_sortie_commande_aller_retour():
    Tmax = 30.0
    for y in (jnp.array([0.3, -0.5, 0.2]), jnp.array([-0.9, 0.1, -0.4])):
        c = Pol.sortie_vers_commande(y, P, Tmax)
        np.testing.assert_allclose(np.asarray(Pol.commande_vers_sortie(c, P)), np.asarray(y), atol=1e-5)
    c = Pol.sortie_vers_commande(jnp.array([5.0, -5.0, 10.0]), P, Tmax)          # écrêtage aux bornes du MPC
    assert abs(float(c[0])) <= float(P['cardan_course_cmd']) + 1e-6 and float(c[2]) <= Tmax + 1e-4


def test_observateur_identique_au_mpc():
    """maj_perturbation (politique) donne exactement le d_hat de MPC.lent pour la même histoire."""
    mpc = M.MPC(P, n_iter=1, n_iter_init=1)
    w0, _ = E.gaz_stationnaire(P, 0.9)
    x = dy.etat_initial(pos=(1.0, 0.5, 6.0), vel=(0.3, 0.0, -0.5), w=tuple(np.asarray(w0)), soc=0.9)
    st = mpc.init(x, 22.0)
    x2 = x.at[3:6].add(jnp.array([0.05, -0.02, 0.03])).at[10:13].add(jnp.array([0.02, 0.01, 0.0]))
    d_mpc = mpc.lent(st, x2, 22.0, 0.0)['dacc']
    d_pol = Pol.maj_perturbation(st, M.etat_modele(x2, P), P, dt=mpc.dt, tau=mpc.tau_dist, dacc_max=mpc.dacc_max, n_lent=mpc.n_lent)
    np.testing.assert_allclose(np.asarray(d_pol), np.asarray(d_mpc), atol=1e-6)
    assert float(jnp.abs(d_pol).max()) > 0


def test_regression_apprend_une_loi_lineaire():
    rng = np.random.default_rng(0)
    F = rng.standard_normal((20000, Pol.N_ENTREES)).astype(np.float32)
    Wv = rng.standard_normal((Pol.N_ENTREES, 3)).astype(np.float32) * 0.05
    Y = F @ Wv
    mu, sig = A.normalisation(F)
    pp = dict(couches=Pol.init_mlp(jax.random.PRNGKey(0), (32, 32)), mu=mu, sigma=sig)
    e0 = A.erreur_imitation(pp, F[:2000], Y[:2000])
    pp, h = A.entrainer(pp, F, Y, epochs=15, lot=1024, verbeux=False)
    e1 = A.erreur_imitation(pp, F[:2000], Y[:2000])
    assert h[-1] < h[0] and np.all(e1 < 0.3 * e0)


def test_collecte_dagger_et_politique_en_boucle_fermee(tmp_path):
    """Collecte de démonstrations du MPC (4 épisodes nominaux), clonage, puis la politique pilote la boucle de D."""
    sc = Ev.tirer_scenarios(jax.random.PRNGKey(5), 4, 'N', P, PL)
    F, Y, m = A.collecter(A.Melange(P, M.MPC(P, n_iter=2)), sc, P, PL, pas=4)
    assert F.shape[1] == Pol.N_ENTREES and Y.shape[1] == 3 and len(F) > 500
    assert np.all(np.abs(Y[:, 0:2]) <= 1.0 + 1e-5)
    assert Ev.succes(m).mean() >= 0.75
    mu, sig = A.normalisation(F)
    pp = dict(couches=Pol.init_mlp(jax.random.PRNGKey(1), (16, 16)), mu=mu, sigma=sig)
    pp, _ = A.entrainer(pp, F, Y, epochs=3, lot=256, verbeux=False)
    ch = os.path.join(tmp_path, 'p.npz')
    Pol.sauver(ch, pp, dict(test=1))
    pp2 = Pol.charger(ch)
    f = jnp.asarray(F[0])
    np.testing.assert_allclose(np.asarray(Pol.appliquer(pp2, f)), np.asarray(Pol.appliquer(pp, f)), atol=1e-6)
    m2, _ = Ev.simuler(Pol.Politique(P, pp2), sc, P, PL)
    assert np.all(np.isfinite(m2['J']))


def test_environnement_rl_et_une_mise_a_jour_ppo():
    s = R.reinitialiser(jax.random.PRNGKey(0), P, PL)
    o = R.observer(s, P)
    assert o.shape == (Pol.N_ENTREES,) and R.privilegie(s, P).shape == (R.N_PRIV,)
    tot = 0.0
    for _ in range(20):                                     # action « stationnaire » : cardan neutre, T = m g
        s, r, fini, info = R.pas(s, jnp.zeros(3), P)
        tot += float(r)
        assert np.isfinite(float(r))
    assert tot < 0.0
    pp0 = dict(couches=Pol.init_mlp(jax.random.PRNGKey(2), (16, 16)), mu=jnp.zeros(Pol.N_ENTREES), sigma=jnp.ones(Pol.N_ENTREES))
    cfg = ppo.Config(n_env=8, n_pas=8, minibatchs=2, epochs=1, cache_v=(16, 16))
    init, bloc, _ = ppo.creer(P, PL, pp0, cfg, bc=pp0)
    prm = ppo.init_params(jax.random.PRNGKey(3), pp0, cfg)
    runner = init(jax.random.PRNGKey(4), prm)
    runner, met = bloc(runner, 1)
    assert np.isfinite(float(met['r'][0])) and np.isfinite(float(met['pv'][0]))
