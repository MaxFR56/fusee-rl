"""Tests du modèle plan de l'étage réutilisable (fusee_rl/etage/modele.py) : unités, cas limites, conventions.

Rapides (CPU, quelques secondes) : aucune boucle fermée, seulement la dynamique.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fusee_rl.etage import modele as Mo


@pytest.fixture(scope='module')
def p():
    return Mo.charger()


def _sans_aero(p):
    q = dict(p)
    q['rho'] = jnp.float32(0.0)
    return q


def _integrer(s, u, p, dt, n):
    pas = jax.jit(lambda s_: Mo.pas_rk4(s_, u, p, dt))
    for _ in range(n):
        s = pas(s)
    return np.asarray(s)


def test_poussee_minimale_superieure_au_poids(p):
    """Trait dur de l'étage : T_min > poids de la masse nominale (4 000 kg) à la masse sèche (pas de stationnaire,
    « hoverslam »). Limite connue : T_min = poids pour m = 4 077 kg ; les tirages au-dessus (V : m0 jusqu'à 4 100 kg,
    non vu : m0 = 4 200 kg pour la moitié des épisodes) commencent avec T_min < poids, le temps de brûler l'excédent."""
    for m in (float(p['m_ref0']), float(p['m_ref1']), float(p['m_sec'])):
        assert float(p['T_min']) > m * float(p['g'])
    assert float(p['T_min']) / float(p['g']) == pytest.approx(4077.0, abs=1.0)
    rapport = float(p['T_min']) / (float(p['m_ref0']) * float(p['g']))
    assert 1.0 < rapport < 1.1                       # 1,02 annoncé (formulation.md §0)
    assert 2.4 < float(p['T_max']) / (float(p['m_ref0']) * float(p['g'])) < 2.8


def test_chute_libre_sans_poussee(p):
    """Poussée nulle (T_min forcé à 0), sans air : z = z0 − g t²/2, masse constante, aucune rotation."""
    q = _sans_aero(p)
    q['T_min'] = jnp.float32(0.0)
    s0 = jnp.array([0.0, 2000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0])
    t, dt = 5.0, 0.01
    s = _integrer(s0, jnp.array([0.0, 0.0]), q, dt, int(t / dt))
    g = float(p['g'])
    assert s[1] == pytest.approx(2000.0 - 0.5 * g * t ** 2, abs=1e-2)
    assert s[3] == pytest.approx(-g * t, abs=1e-3)
    assert s[8] == pytest.approx(4000.0, abs=1e-3)
    assert abs(s[0]) < 1e-6 and abs(s[4]) < 1e-9 and abs(s[5]) < 1e-9


def test_descente_a_masse_variable_tsiolkovski(p):
    """Poussée constante axiale (θ = δ = 0), sans air : m(t) = m0 − T t /(Isp g0) et
    v_z(t) = v0 − g t + Isp g0 ln(m0 / m(t)) (équation de Tsiolkovski avec gravité)."""
    q = _sans_aero(p)
    T = float(p['T_min'])
    m0, v0 = 4000.0, -100.0
    s0 = jnp.array([0.0, 2000.0, 0.0, v0, 0.0, 0.0, 0.0, T, m0])
    t, dt = 10.0, 0.01
    s = _integrer(s0, jnp.array([0.0, T]), q, dt, int(t / dt))
    c = float(p['isp']) * float(p['g0'])
    m_t = m0 - T * t / c
    assert s[8] == pytest.approx(m_t, rel=1e-4)       # float32 cumulé sur 1 000 pas
    assert s[3] == pytest.approx(v0 - float(p['g']) * t + c * np.log(m0 / m_t), abs=0.1)
    assert s[7] == pytest.approx(T, rel=1e-6)        # poussée tenue à sa consigne
    # T_min > poids : la vitesse de descente diminue en norme (on freine même à poussée minimale)
    assert s[3] > v0


def test_bornes_des_actionneurs(p):
    """Consignes hors bornes écrêtées : δ ≤ δ_max, |δ̇| ≤ vitesse max (15 °/s), T dans [T_min, T_max]."""
    s0 = jnp.array([0.0, 2000.0, 0.0, -50.0, 0.0, 0.0, 0.0, float(p['T_min']), 4000.0])
    d = Mo.derivee(s0, jnp.array([1.0, 1e6]), p)
    assert float(d[6]) == pytest.approx(float(p['delta_vit']), rel=1e-6)       # vitesse du cardan saturée
    assert float(d[7]) == pytest.approx((float(p['T_max']) - float(p['T_min'])) / float(p['tau_T']), rel=1e-5)
    s = _integrer(s0, jnp.array([1.0, 0.0]), p, 0.01, 200)                     # 2 s de consigne extrême
    assert s[6] <= float(p['delta_max']) + 1e-6
    assert s[7] >= float(p['T_min']) - 1e-2


def test_signe_du_moment_de_cardan(p):
    """Convention du module : δ > 0 pousse le bas vers +x, donc ω̇ < 0 (le nez part vers −x)."""
    s0 = jnp.array([0.0, 2000.0, 0.0, 0.0, 0.0, 0.0, 0.05, float(p['T_min']), 4000.0])
    d = Mo.derivee(s0, jnp.array([0.05, float(p['T_min'])]), _sans_aero(p))
    l, J = Mo.bras_inertie(p, 4000.0)
    assert float(d[5]) < 0
    assert float(d[5]) == pytest.approx(-float(l) * float(p['T_min']) * np.sin(0.05) / float(J), rel=1e-5)


def test_seuils_de_succes(p):
    """Critères de Carradori (GR-04 à GR-09) : 10 m, 2 m/s, 1,5 m/s, 3°, 3 °/s."""
    ok = jnp.array([5.0, 0.0, 1.0, -1.5, jnp.radians(2.0), jnp.radians(2.0), 0.0, 0.0, 3800.0])
    assert bool(Mo.succes_toucher(ok))
    for i, v in ((0, 11.0), (3, -2.5), (2, 1.6), (4, jnp.radians(3.5)), (5, jnp.radians(3.5))):
        assert not bool(Mo.succes_toucher(ok.at[i].set(v)))


def test_tirage_des_scenarios(p):
    """États initiaux dans les plages annoncées ; masse dans [m_sec, 4 200] ; poussée initiale à T_min."""
    for non_vu in (False, True):
        s0, q, vent, raf = jax.vmap(lambda k: Mo.tirer(k, p, non_vu))(jax.random.split(jax.random.PRNGKey(0), 64))
        s0 = np.asarray(s0)
        assert np.all((s0[:, 1] > 1400) & (s0[:, 1] < 2600))
        assert np.all(s0[:, 3] < 0)                                     # descente
        assert np.all((s0[:, 8] > float(p['m_sec'])) & (s0[:, 8] <= 4200.0))
        assert np.allclose(s0[:, 7], float(p['T_min']))
        assert np.all(np.sign(s0[:, 0]) == -np.sign(s0[:, 2]))          # vitesse horizontale vers la cible
