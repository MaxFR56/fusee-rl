#!/usr/bin/env python3
"""Volet commande optimale — temps de calcul par décision et coût en opérations (faisabilité sur l'ESP32-S3).

- CPU, une seule instance (jit) : estimateur, cascade, LQR, guidage, MPC (résolution complète, n_iter = 2 / 4 / 6),
  retour d'état du MPC entre deux résolutions ;
- GPU : débit relevé pendant la campagne Monte-Carlo (1000 épisodes en parallèle) ;
- opérations flottantes par appel (analyse de coût XLA) et durée extrapolée sur l'ESP32-S3 sous l'hypothèse de
  50 MFLOP/s effectifs (Xtensa LX7 à 240 MHz avec FPU simple précision : 480 MFLOP/s crête avec FMA ; le code
  matriciel compilé n'en atteint qu'une fraction — hypothèse à mesurer sur la carte).
Sortie : experiences/resultats_d/temps_calcul.json
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import jax
import jax.numpy as jnp
import numpy as np

from fusee_rl import dynamique as dy
from fusee_rl import env as E
from fusee_rl import params
from fusee_rl.controle import baselines as B
from fusee_rl.controle import estimateur as est
from fusee_rl.controle import mpc as M

RAC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(RAC, 'experiences', 'resultats_d')
os.makedirs(RES, exist_ok=True)
MFLOPS_ESP32 = 50.0
P, PL, _ = params.charger()
cpu = jax.devices('cpu')[0]


def chrono(f, *a, n=50):
    r = f(*a)
    jax.block_until_ready(r)
    t = time.perf_counter()
    for _ in range(n):
        r = f(*a)
    jax.block_until_ready(r)
    return (time.perf_counter() - t) / n


def flops(f, *a):
    try:
        ca = jax.jit(f).lower(*a).compile().cost_analysis()
        ca = ca[0] if isinstance(ca, (list, tuple)) else ca
        return float(ca.get('flops', float('nan')))
    except Exception as ex:  # noqa
        print('analyse de coût indisponible :', ex)
        return float('nan')


out = dict(hypothese_esp32_MFLOPS=MFLOPS_ESP32, cpu=str(cpu), gpu=str(jax.devices()[0]))
w0, _ = E.gaz_stationnaire(P, 0.9)
x = dy.etat_initial(pos=(3.0, -2.0, 8.0), vel=(0.5, 0.0, -1.0), w=tuple(np.asarray(w0)), soc=0.9)
Vb = jnp.float32(22.0)
lignes = {}
with jax.default_device(cpu):
    x = jax.device_put(x, cpu)
    cfg = E.Config(randomiser=False)
    e, z = E.reset(jax.random.PRNGKey(0), cfg, P, PL)
    es = est.init(z, P)
    f_est = jax.jit(lambda es, z: est.pas(es, z, P, 0.01))
    lignes['estimateur (KF 7 états)'] = (chrono(f_est, es, z), flops(lambda es, z: est.pas(es, z, P, 0.01), es, z))
    for nom, c in (('cascade PID', B.Cascade(P)), ('LQR', B.LQR(P)), ('guidage ZEM/ZEV', B.Guidage(P))):
        st = c.init(x, Vb)
        f = jax.jit(lambda st, x: c.rapide(st, x, Vb, 0.0, 0))
        lignes[nom] = (chrono(f, st, x), flops(lambda st, x: c.rapide(st, x, Vb, 0.0, 0), st, x))
    for it in (2, 4, 6):
        c = M.MPC(P, n_iter=it)
        st = c.init(x, Vb)
        f = jax.jit(lambda st, x: c.lent(st, x, Vb, 0.0))
        lignes['MPC : résolution (%d itérations iLQR, N = %d)' % (it, c.N)] = (chrono(f, st, x, n=20),
                                                                              flops(lambda st, x: c.lent(st, x, Vb, 0.0), st, x))
    c = M.MPC(P)
    st = c.init(x, Vb)
    f = jax.jit(lambda st, x: c.rapide(st, x, Vb, 0.0, 1))
    lignes['MPC : retour d état entre deux résolutions'] = (chrono(f, st, x), flops(lambda st, x: c.rapide(st, x, Vb, 0.0, 1), st, x))


def flops_resolution_mpc(c, x, n_iter):
    """FLOP d'une résolution iLQR, comptées par morceaux (l'analyse XLA ne compte qu'une fois le corps des boucles) :
    linéarisation (vmap, sans boucle) + N pas de Riccati + N x n_alpha pas de passe avant + coûts, le tout x n_iter,
    plus le déroulé initial."""
    s0 = M.etat_modele(x, P)
    U = jnp.tile(jnp.array([0.0, 0.0, c.T_eq, 0.0]), (c.N, 1))
    X = c.rollout(s0, U, jnp.zeros(6))
    d6 = jnp.zeros(6)
    fs = lambda s, u: M.pas_modele(s, u, d6, P, c.dt)
    res = lambda s, u: c.residus(s, u, 1, jnp.zeros(3), 25.0)

    def lin(X, U):
        return (jax.vmap(jax.jacfwd(fs, 0))(X[:-1], U), jax.vmap(jax.jacfwd(fs, 1))(X[:-1], U), jax.vmap(res)(X[:-1], U),
                jax.vmap(jax.jacfwd(res, 0))(X[:-1], U), jax.vmap(jax.jacfwd(res, 1))(X[:-1], U))
    A, Bm, r, Js, Ju = jax.jit(lin)(X, U)

    def arriere(Vx, Vxx, Ak, Bk, rk, Jsk, Juk):
        Qx = Jsk.T @ rk + Ak.T @ Vx
        Qu = Juk.T @ rk + Bk.T @ Vx
        Qxx = Jsk.T @ Jsk + Ak.T @ Vxx @ Ak
        Quu = Juk.T @ Juk + Bk.T @ Vxx @ Bk + 1e-3 * jnp.eye(4)
        Qux = Juk.T @ Jsk + Bk.T @ Vxx @ Ak
        kk = -jnp.linalg.solve(Quu, Qu)
        KK = -jnp.linalg.solve(Quu, Qux)
        return Qx + KK.T @ Quu @ kk + KK.T @ Qu + Qux.T @ kk, Qxx + KK.T @ Quu @ KK + KK.T @ Qux + Qux.T @ KK

    avant = lambda s, u, k, K, xb: fs(s, jnp.clip(u + k + K @ (s - xb), -30, 30))
    f_lin = flops(lin, X, U)
    f_arr = flops(arriere, jnp.zeros(16), jnp.eye(16), A[0], Bm[0], r[0], Js[0], Ju[0])
    f_av = flops(avant, s0, U[0], U[0], jnp.zeros((4, 16)), s0)
    f_cout = flops(lambda X, U: c.cout_traj(X, U, 1, jnp.zeros(3), 25.0), X, U)
    n_alpha = len(c.alphas)
    par_iter = f_lin + c.N * f_arr + n_alpha * (c.N * f_av + f_cout) + f_cout
    return n_iter * par_iter + c.N * flops(fs, s0, U[0]), dict(linearisation=f_lin, riccati_par_pas=f_arr,
                                                                 passe_avant_par_pas=f_av, cout_trajectoire=f_cout)


with jax.default_device(cpu):
    for it in (2, 4, 6):
        c = M.MPC(P, n_iter=it)
        fl, detail = flops_resolution_mpc(c, x, it)
        cle = 'MPC : résolution (%d itérations iLQR, N = %d)' % (it, c.N)
        lignes[cle] = (lignes[cle][0], fl)
        out.setdefault('detail_flop_mpc', detail)

out['cpu_une_instance'] = {k: dict(temps_ms=1000 * t, flop=fl, esp32_ms_estime=fl / (MFLOPS_ESP32 * 1e3) if np.isfinite(fl) else None)
                           for k, (t, fl) in lignes.items()}
for k, v in out['cpu_une_instance'].items():
    print('%-48s CPU %8.3f ms   %10.3g FLOP   ESP32 ~ %s ms' % (k, v['temps_ms'], v['flop'],
                                                             None if v['esp32_ms_estime'] is None else round(v['esp32_ms_estime'], 2)))

# GPU : débit mesuré pendant la campagne (1000 épisodes en parallèle, t_max + 2 s simulés, 25 résolutions MPC par s)
fc = os.path.join(RES, 'campagne.json')
if os.path.exists(fc):
    camp = json.load(open(fc))
    d = {k: v['duree_calcul_s'] for k, v in camp['resultats'].items() if k.endswith('__mpc')}
    out['gpu_campagne_mpc'] = dict(duree_par_batterie_s=d, episodes=camp['meta']['n'], s_simulees_par_episode=32.0,
                                   resolutions_par_episode=int(32.0 * 25))
    print('GPU (campagne) : 1000 épisodes MPC de 32 s simulés en %.0f-%.0f s' % (min(d.values()), max(d.values())))
json.dump(out, open(os.path.join(RES, 'temps_calcul.json'), 'w'), indent=1, ensure_ascii=False, default=float)
