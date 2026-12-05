"""Étage (volets apprentissage et étage) : modèle plan, batteries découpées, simulation généralisée."""
import jax
import jax.numpy as jnp
import numpy as np

from fusee_rl.etage import batteries as Bt
from fusee_rl.etage import modele as Mo

P = Mo.charger()


def _sc(bat, n=64, graine=3):
    return Bt.tirer_scenarios_h(jax.random.PRNGKey(graine), n, bat, P)


def test_vu_et_u_tout_reproduisent_le_premier_modele():
    k = jax.random.PRNGKey(5)
    for bat, nv in (('vu', False), ('U-tout', True)):
        a = Bt.tirer_batterie(k, P, bat)
        b = Mo.tirer(k, P, non_vu=nv)
        for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)):
            np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


def test_chaque_batterie_ne_change_qu_un_facteur():
    vu = _sc('vu')
    attendu = {'U-cardan': {'k_vit', 'tau_delta'}, 'U-poussee': {'k_T'}, 'U-modele': {'k_l', 'k_J', 'k_aero'}}
    for bat in Bt.BATTERIES_H[1:-1]:
        u = _sc(bat)
        etat = not np.allclose(np.asarray(u[0]), np.asarray(vu[0]))
        vent = not (np.allclose(np.asarray(u[2]), np.asarray(vu[2])) and np.allclose(np.asarray(u[3]), np.asarray(vu[3])))
        params = {k for k in u[1] if not np.allclose(np.asarray(u[1][k]), np.asarray(vu[1][k]))}
        assert etat == (bat == 'U-etats'), bat
        assert vent == (bat == 'U-vent'), bat
        assert params == attendu.get(bat, set()), (bat, params)
    u = _sc('U-cardan')
    np.testing.assert_allclose(np.asarray(u[1]['k_vit']) * 15.0, 10.0, rtol=1e-6)
    assert np.all(np.asarray(_sc('U-vent')[2]) ** 2 >= 99.9)
    np.testing.assert_allclose(np.asarray(_sc('U-poussee')[1]['k_T']), 0.95)


def test_batteries_u_hors_de_la_distribution_elargie():
    """Chaque U-x sort de E sur au moins un axe (E ne contient pas le test : extrapolation)."""
    e = Bt.tirer_scenarios_e(jax.random.PRNGKey(1), 4096, P)
    lo_vit, hi_vit = float(np.min(e[1]['k_vit'])), float(np.max(e[1]['k_vit']))
    assert lo_vit * 15.0 > 10.0 + 1e-3
    assert float(np.max(e[1]['tau_delta'])) < float(P['tau_delta']) + 0.05
    assert float(np.max(np.abs(e[3][:, 2]))) < 5.0
    assert float(np.min(e[1]['k_T'])) > 0.95
    assert float(np.max(np.abs(e[1]['k_J'] - 1))) < 0.25 and float(np.max(np.abs(e[1]['k_l'] - 1))) < 0.08
    m = np.asarray(e[0][:, 8])
    assert m.min() > 3800 and m.max() < 4200
    assert hi_vit * 15.0 <= 16.5 + 1e-3


def test_poussee_min_superieure_au_poids_et_chute_libre():
    """T_min > poids (pas de stationnaire) ; sans poussée efficace ni traînée, chute libre à g."""
    assert float(P['T_min']) > 4000.0 * float(P['g'])
    q = dict(P, k_T=jnp.float32(0.0), rho=jnp.float32(0.0))
    s = jnp.array([0.0, 1000.0, 0.0, 0.0, 0.0, 0.0, 0.0, P['T_min'], 4000.0])
    for _ in range(100):
        s = Mo.pas_rk4(s, jnp.array([0.0, P['T_min']]), q, 0.01)
    np.testing.assert_allclose(float(s[3]), -float(P['g']), rtol=1e-4)
    np.testing.assert_allclose(float(s[1]), 1000.0 - 0.5 * float(P['g']), rtol=1e-5)
    np.testing.assert_allclose(float(s[8]), 4000.0, rtol=1e-6)     # débit ∝ poussée efficace nulle


# ======================================================================= étage : batteries découpées et simulation généralisée
def test_simulation_generalisee_identique_et_cascade():
    """simuler_gen (contrôleur fabriqué par épisode) = evaluation.simuler, bit à bit ; découpage en lots sans effet."""
    from fusee_rl.etage import cascade as Ca, evaluation as Ev, simulation_h as Sh
    sc = _sc('vu', n=6)
    c = Ca.CascadeEtage(P, jnp.asarray(Ca.THETA0, jnp.float32))
    m1, _ = Ev.simuler(c, sc, P, graine=4)
    fab = lambda ex, q, v, r: c
    m2, _ = Sh.simuler_gen(fab, sc, P, graine=4)
    m3 = Sh.simuler_par_lots(fab, sc, P, lot=4, graine=4)
    for k in m1:
        np.testing.assert_array_equal(m1[k], m2[k])
        np.testing.assert_allclose(m1[k], m3[k], rtol=1e-5, atol=1e-5)
    # paramètres par épisode (extra) : la cascade vectorisée sur θ redonne la même chose
    th = jnp.tile(jnp.asarray(Ca.THETA0, jnp.float32), (6, 1))
    m4, _ = Sh.simuler_gen(lambda ex, q, v, r: Ca.CascadeEtage(P, ex), sc, P, extra=th, graine=4)
    np.testing.assert_allclose(m1['s_toucher'], m4['s_toucher'], rtol=1e-5, atol=1e-4)


def test_guidage_convexe_plan_reproduit_lee_et_lee():
    """SOCP plan (socp.py) sur le cas benchmark de Lee & Lee, sans traînée : 247,4 kg (publié 6 DDL : 247,40 kg ;
    guidage convexe 3 DDL : 247,0 kg)."""
    from fusee_rl.etage import socp
    cfg = dict(N=30, isp=282.0, rho1=40e3, rho2=100e3, m_sec=2750.0, g=9.81, rho=0.0, CdA_ax=1.41, CdA_lat=11.25,
               phi_max=np.radians(89.0), du_max=1e3, vf=(0.0, 0.0), facteurs=(1.0,), tf_min=1.5)
    pb = dict(r0=np.array([np.hypot(50, 50), 600.0]), v0=np.array([-np.hypot(10, 10), -60.0]), m0=4000.0, dacc=np.zeros(2), ux0=0.0)
    best = socp.chercher_tf(pb, cfg, np.arange(10.0, 14.01, 0.5))
    assert abs((4000.0 - best['m'][-1]) - 247.4) < 2.5
    np.testing.assert_allclose(best['r'][-1], 0.0, atol=0.05)
    assert np.all(best['sg'] * best['m'] <= 100e3 * 1.001) and np.all(best['sg'] * best['m'] >= 40e3 * 0.98)


def test_borne_de_freinage_et_parametres_vrais():
    from fusee_rl.etage import oracle as Or
    q = {k: float(v) for k, v in P.items()}
    q.update(k_T=0.95, k_aero=1.0)
    s_haut = np.array([0, 2000.0, 0, -100.0, 0, 0, 0, 40e3, 4000.0])
    s_bas = np.array([0, 50.0, 0, -100.0, 0, 0, 0, 40e3, 4000.0])
    assert Or.borne_freinage(s_haut, q)[1] > 1000.0           # s'arrête très au-dessus du sol : pas de certificat
    assert Or.borne_freinage(s_bas, q)[0] < -2.0              # 50 m à 100 m/s : impossible
    pv = Or.params_vrais(dict(P, k_T=jnp.float32(0.95), k_vit=jnp.float32(10 / 15), k_l=jnp.float32(1.08),
                              k_J=jnp.float32(0.75), k_aero=jnp.float32(1.3)))
    np.testing.assert_allclose(float(pv['T_max']), 0.95 * 100e3, rtol=1e-6)
    np.testing.assert_allclose(float(pv['delta_vit']) * 180 / np.pi, 10.0, rtol=1e-5)
    # même commande normalisée : poussée efficace normalisée par les bornes vraies = poussée commandée normalisée
    Tc = 70e3
    np.testing.assert_allclose((0.95 * Tc - float(pv['T_min'])) / (float(pv['T_max']) - float(pv['T_min'])),
                               (Tc - 40e3) / 60e3, rtol=1e-6)
