"""Vérifications du simulateur : unités, chute libre, stationnaire, énergie, quaternion, linéarisation,
symétries, contact au sol, retards, API de l'environnement, débit GPU."""
import time

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fusee_rl import dynamique as dy
from fusee_rl import env as E
from fusee_rl import linearisation as li
from fusee_rl import params

P, PL, SOURCE = params.charger()
DT = 0.002
Z3 = jnp.zeros(3)


def modif(**kw):
    q = dict(P)
    for k, v in kw.items():
        q[k] = jnp.asarray(v, jnp.float32)
    return q


def integrer(x, u, p, n, vent=Z3):
    f = jax.jit(lambda x: jax.lax.fori_loop(0, n, lambda i, x: dy.pas_rk4(x, u, vent, p, DT), x))
    return f(x)


@pytest.fixture(scope='module')
def eq():
    return li.equilibre(P)


# ------------------------------------------------------------------ unités et ordres de grandeur
def test_unites_et_ordres_de_grandeur(eq):
    m = float(P['masse'])
    assert 0.9 < m < 1.6, 'masse en kg'
    assert 0.08 < float(P['cdg'][2]) < 0.2, 'CdG en m au-dessus du pivot'
    I = np.asarray(P['inertie_cdg'])
    assert np.all(np.linalg.eigvalsh(I) > 0) and 0.01 < I[0, 0] < 0.1 and I[2, 2] < I[0, 0]
    _, info = dy.derivee(eq['x'], eq['u'], Z3, P, aux=True)
    T = float(jnp.sum(info['T']))
    assert abs(T - m * float(P['gravite'])) / (m * 9.81) < 0.02, 'poussée d équilibre = poids'
    g = np.asarray(eq['u'][2:])
    assert np.all((g > 0.3) & (g < 0.8)), g
    # poussée maximale statique (batterie pleine, régime établi) / poids ~ 2,5 (estimation de la CAO : 2,53)
    # poussée maximale statique, batterie pleine (fiche de paramètres : 29,3 N, P/P 2,31)
    x = eq['x'].at[dy.ISOC].set(1.0)
    for _ in range(30):                                   # point fixe régime <-> chute de tension
        xp, inf = dy.derivee(x, jnp.array([0.0, 0.0, 1.0, 1.0]), Z3, P, aux=True)
        x = x.at[dy.IW].set(inf['w_ss'])
    Tmax = float(jnp.sum(inf['T']))
    assert 1.9 < Tmax / (m * 9.81) < 2.8, Tmax
    assert 15.0 < float(info['V']) < 25.3 and 5 < float(info['I_bat']) < 40, 'tension (V) et courant (A) 6S'


# ------------------------------------------------------------------ chute libre
def test_chute_libre():
    p = modif(rho_air=0.0, c_ram=0.0)
    x0 = dy.etat_initial(pos=(0.0, 0.0, 50.0), vel=(1.0, -2.0, 3.0), om=(0.3, -0.2, 0.1))
    t = 1.0
    x = integrer(x0, jnp.zeros(4), p, int(t / DT))
    g = float(P['gravite'])
    np.testing.assert_allclose(np.asarray(x[0:3]), [1.0 * t, -2.0 * t, 50 + 3 * t - 0.5 * g * t * t], atol=2e-4)
    np.testing.assert_allclose(np.asarray(x[3:6]), [1.0, -2.0, 3 - g * t], atol=2e-4)


# ------------------------------------------------------------------ vol stationnaire à l'équilibre
def test_stationnaire(eq):
    assert eq['residu'] < 2e-3        # bruit float32 sur dw/dt (w ~ 2200 rad/s)
    x = integrer(eq['x'], eq['u'], P, int(1.0 / DT))
    assert float(jnp.linalg.norm(x[0:3] - eq['x'][0:3])) < 0.01
    assert float(jnp.linalg.norm(x[3:6])) < 0.02
    # le gaz d'équilibre approché utilisé par l'environnement est cohérent avec Newton
    _, g0 = E.gaz_stationnaire(P, 0.9)
    assert float(jnp.max(jnp.abs(g0 - eq['u'][2:]))) < 0.03


# ------------------------------------------------------------------ énergie et moment cinétique sans poussée ni frottement
def test_conservation_energie_moment():
    p = modif(rho_air=0.0, c_ram=0.0, J_rotor=0.0, inertie_mobile_x=0.0, inertie_mobile_y=0.0)
    x0 = dy.etat_initial(pos=(0.0, 0.0, 100.0), vel=(2.0, 0.0, 5.0), om=(1.5, -2.0, 4.0),
                         q=tuple(np.asarray(dy.quat_axe_angle(jnp.array([1.0, 2.0, 0.5]), 0.7))))
    E0 = float(dy.energie_mecanique(x0, p))

    def L_monde(x):
        return dy.quat_rot(x[dy.IQ]) @ (p['inertie_cdg'] @ x[dy.IOM])
    x = integrer(x0, jnp.zeros(4), p, int(2.0 / DT))
    assert abs(float(dy.energie_mecanique(x, p)) - E0) / E0 < 1e-4
    np.testing.assert_allclose(np.asarray(L_monde(x)), np.asarray(L_monde(x0)), rtol=1e-3, atol=1e-6)


def test_quaternion_norme():
    x0 = dy.etat_initial(pos=(0.0, 0.0, 30.0), om=(5.0, -3.0, 10.0))
    u = jnp.array([0.2, -0.2, 0.7, 0.3])
    x = integrer(x0, u, P, 2000)
    assert abs(float(jnp.linalg.norm(x[dy.IQ])) - 1) < 1e-6
    assert bool(jnp.all(jnp.isfinite(x)))


# ------------------------------------------------------------------ linéarisation
def test_linearisation_poles_commandabilite(eq):
    A, B = li.lineariser(P, eq)
    assert A.shape == (18, 18) and B.shape == (18, 4)
    ev = np.linalg.eigvals(A)
    # aucune dynamique rapide instable ; les modes instables lents viennent du couplage traînée des hélices / attitude
    assert ev.real.max() < 5.0
    assert li.rang_commandable(A, B) == 18, '4 entrées : commandable'
    assert li.rang_commandable(A, B[:, :3]) == 17, 'sans le 2e moteur : un régime non commandable'
    assert li.rang_commandable(A, B[:, 2:]) < 18, 'sans cardan : non commandable (inclinaison)'
    # jacobienne contre différences finies (centrées) sur quelques colonnes
    f = lambda z, u: np.asarray(li.f_reduit(jnp.asarray(z, jnp.float32), jnp.asarray(u, jnp.float32), Z3, P, eq['q0'], eq['soc']))
    z0, u0 = np.asarray(eq['z']), np.asarray(eq['u'])
    for j, h in ((3, 1e-2), (6, 1e-3), (12, 1e-3), (16, 1.0)):
        dz = np.zeros(18); dz[j] = h
        fd = (f(z0 + dz, u0) - f(z0 - dz, u0)) / (2 * h)
        np.testing.assert_allclose(fd, A[:, j], rtol=0.05, atol=2e-2 * max(1, np.abs(A[:, j]).max()))
    for j, h in ((0, 1e-3), (2, 1e-3)):
        du = np.zeros(4); du[j] = h
        fd = (f(z0, u0 + du) - f(z0, u0 - du)) / (2 * h)
        np.testing.assert_allclose(fd, B[:, j], rtol=0.05, atol=2e-2 * np.abs(B[:, j]).max())


def test_signes_commandes(eq):
    """dy > 0 incline la poussée vers +x_B : couple de tangage négatif autour de y_B ; plus de gaz sur l'hélice haute
    (CW vue de dessus) : le corps tourne en sens direct (+z)."""
    x = eq['x']
    xp0 = dy.derivee(x.at[dy.ID].set(jnp.array([0.0, 0.1])), eq['u'], Z3, P)
    xp1 = dy.derivee(x, eq['u'], Z3, P)
    assert float(xp0[11] - xp1[11]) < 0
    xw = x.at[17].add(100.0)
    p0 = dict(P); p0['J_rotor'] = jnp.float32(0.0)          # sans le couple de réaction de l'accélération du rotor
    assert float(dy.derivee(xw, eq['u'], Z3, p0)[12]) > 0


# ------------------------------------------------------------------ symétries
def test_invariance_lacet():
    """Le modèle (sans vent) est invariant par rotation autour de la verticale."""
    x0 = dy.etat_initial(pos=(1.0, 2.0, 20.0), vel=(3.0, -1.0, 0.5), om=(0.4, -0.3, 0.2),
                         q=tuple(np.asarray(dy.quat_axe_angle(jnp.array([1.0, 0.3, 0.0]), 0.3))), w=(2000.0, 2100.0))
    u = jnp.array([0.1, -0.05, 0.6, 0.62])
    psi = 0.9
    Rz = np.array([[np.cos(psi), -np.sin(psi), 0], [np.sin(psi), np.cos(psi), 0], [0, 0, 1]])
    qz = dy.quat_axe_angle(jnp.array([0.0, 0.0, 1.0]), psi)
    x0r = x0.at[0:3].set(Rz @ np.asarray(x0[0:3])).at[3:6].set(Rz @ np.asarray(x0[3:6])).at[6:10].set(dy.quat_mul(qz, x0[6:10]))
    x = integrer(x0, u, P, 500)
    xr = integrer(x0r, u, P, 500)
    np.testing.assert_allclose(np.asarray(xr[0:3]), Rz @ np.asarray(x[0:3]), atol=2e-4)
    np.testing.assert_allclose(np.asarray(xr[10:]), np.asarray(x[10:]), rtol=1e-3, atol=1e-3)


def test_symetrie_miroir_cardan():
    """Fusée rendue symétrique (CdG sur l'axe, inertie diagonale, sans ailerons, rotors et couples nuls) :
    +dx et -dx donnent des mouvements miroirs (y -> -y)."""
    I = np.asarray(P['inertie_cdg'])
    p = modif(cdg=[0.0, 0.0, float(P['cdg'][2])], inertie_cdg=np.diag([I[0, 0], I[0, 0], I[2, 2]]), aileron_aire=1e-6,
              aileron_cna=0.0, J_rotor=0.0, coax_couple_bas=1.0, cardan_decalage=[0.0, 0.0])
    x0 = dy.etat_initial(pos=(0.0, 0.0, 20.0), w=(2050.0, 2050.0))
    xa = integrer(x0, jnp.array([0.1, 0.0, 0.6, 0.6]), p, 300)
    xb = integrer(x0, jnp.array([-0.1, 0.0, 0.6, 0.6]), p, 300)
    np.testing.assert_allclose(np.asarray(xa[1]), -np.asarray(xb[1]), rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(np.asarray(xa[2]), np.asarray(xb[2]), rtol=1e-5)
    np.testing.assert_allclose(np.asarray(xa[10]), -np.asarray(xb[10]), rtol=1e-4, atol=1e-6)
    assert abs(float(xa[0])) < 1e-5 and abs(float(xa[11])) < 1e-4


# ------------------------------------------------------------------ sol
def test_repos_au_sol():
    zc = float(-P['pied_z'] + P['cdg'][2])
    x0 = dy.etat_initial(pos=(0.0, 0.0, zc + 0.10))
    x = integrer(x0, jnp.zeros(4), P, int(2.0 / DT))
    _, info = dy.derivee(x, jnp.zeros(4), Z3, P, aux=True)
    assert int(jnp.sum(info['contact_pieds'])) == 3 and not bool(info['contact_autre'])
    assert float(jnp.linalg.norm(x[3:6])) < 1e-3 and float(dy.inclinaison(x[dy.IQ])) < np.radians(1.0)
    pen = float(P['masse'] * P['gravite'] / (3 * P['sol_k']))
    assert abs((zc - float(x[2])) - pen) < 1.5e-3
    np.testing.assert_allclose(float(info['F_contact_w'][2]), float(P['masse'] * P['gravite']), rtol=1e-3)


def test_basculement():
    """Posée inclinée au-delà de l'angle de basculement (~17°) elle tombe ; en deçà elle se redresse sur ses pieds."""
    zc = float(-P['pied_z'] + P['cdg'][2])
    res = {}
    for ang in (8.0, 30.0):
        q = dy.quat_axe_angle(jnp.array([np.cos(np.radians(80.0 + 60)), np.sin(np.radians(80.0 + 60)), 0.0]), np.radians(ang))
        x0 = dy.etat_initial(pos=(0.0, 0.0, zc + 0.01), q=tuple(np.asarray(q)))
        x = integrer(x0, jnp.zeros(4), P, int(3.0 / DT))
        res[ang] = float(np.degrees(dy.inclinaison(x[dy.IQ])))
    assert res[8.0] < 2.0 and res[30.0] > 60.0, res


# ------------------------------------------------------------------ environnement : retards, API
def test_retard_servo():
    cfg = E.Config(randomiser=False, bruit=False, vent_moyen_max=0.0, vent_sigma_echelle=0.0, n_sous=1)
    e, _ = E.reset(jax.random.PRNGKey(0), cfg, P, PL)
    _, g0 = E.gaz_stationnaire(P)
    a = jnp.concatenate([jnp.array([1.0, 0.0]), g0])
    st = jax.jit(lambda e: E.step(e, a, cfg)[0])
    d = []
    for _ in range(25):
        e = st(e)
        d.append(float(e.x[dy.ID][0]))
    n = int(round(float(P['servo_retard']) / DT))
    assert abs(d[n - 1]) < 1e-6 and d[n + 1] > 1e-4, d


def test_api_env():
    env = E.FuseeEnv(n=8, cfg=E.Config(t_max=1.0))
    obs, _ = env.reset(seed=3)
    assert obs.shape == (8, E.NOBS) and np.all(np.isfinite(obs))
    _, g0 = E.gaz_stationnaire(env.p_nom)
    a = np.tile(np.r_[0.0, 0.0, np.asarray(g0)], (8, 1))
    for _ in range(100):
        obs, r, term, trunc, info = env.step(a)
    assert np.all(np.isfinite(obs)) and r.shape == (8,)
    assert np.all(trunc | term), 'troncature à t_max'
    # observation : le quaternion mesuré est normé, la tension plausible
    np.testing.assert_allclose(np.linalg.norm(obs[:, 6:10], axis=1), 1.0, atol=1e-4)
    assert np.all((obs[:, E.OBS_NOMS.index('v_batt')] > 0.6) & (obs[:, E.OBS_NOMS.index('v_batt')] < 1.05))


def test_retard_gps():
    """Sans bruit, la position GPS observée est la vraie position d'il y a ~ retard_gps (+ tenue à 10 Hz)."""
    cfg = E.Config(randomiser=False, bruit=False, vent_moyen_max=0.0, vent_sigma_echelle=0.0)
    e, _ = E.reset(jax.random.PRNGKey(5), cfg, P, PL)
    st = jax.jit(lambda e, a: E.step(e, a, cfg))
    a = jnp.array([0.0, 0.0, 0.0, 0.0])        # chute : z varie vite
    zs, obs_z = [], []
    for _ in range(40):
        e, o, *_ = st(e, a)
        zs.append(float(e.x[2])); obs_z.append(float(o[E.OBS_NOMS.index('gps_z')]))
    k = 35
    d = int(round(float(P['retard_gps']) / cfg.dt))
    per = int(round(float(P['periode_gps']) / cfg.dt))
    candidats = [zs[k - d - j] for j in range(per + 1)]
    assert min(abs(obs_z[k] - c) for c in candidats) < 1e-4


@pytest.mark.skipif(jax.default_backend() != 'gpu', reason='GPU absent')
def test_debit_gpu():
    n = 4096
    env = E.FuseeEnv(n=n, cfg=E.Config())
    env.reset(0)
    _, g0 = E.gaz_stationnaire(env.p_nom)
    a = np.tile(np.r_[0.0, 0.0, np.asarray(g0)], (n, 1)).astype(np.float32)
    env.step(a)
    t = time.time()
    for _ in range(20):
        env.step(a)
    jax.block_until_ready(env.etat.x)
    pas_par_s = n * 20 * env.cfg.n_sous / (time.time() - t)
    print('pas physiques / s :', pas_par_s)
    assert pas_par_s > 1e6
