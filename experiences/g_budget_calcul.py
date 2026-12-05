#!/usr/bin/env python3
"""Comparaison à budget de calcul égal : MPC exécuté avec la latence d'un calcul embarqué (ESP32-S3) contre la
politique amortie (0,17 ms), sur les mêmes batteries de test que D et E (graine 20261203 + indice), McNemar apparié.

Coût d'une résolution compté en FLOP (analyse XLA, comme experiences/d_temps_calcul.py), converti en durée sur
l'ESP32-S3 sous l'hypothèse de D (50 MFLOP/s effectifs) ; la latence est arrondie à un nombre entier de périodes de
40 ms (la boucle lente). Variantes :
  - mpc_latL      : MPC de D (N = 20, 6 itérations iLQR), plan appliqué avec L ms de retard, une résolution toutes les
                    L ms (balayage 40-320 ms ; 320 ms = estimation ESP32 du MPC de D) ;
  - mpc_it2_lat120 : 2 itérations (même succès que 6 sans latence, d'après D), ≈ 106 ms estimés -> 120 ms ;
  - mpc_reduit_lat40 : le plus grand horizon qui tient dans 40 ms avec 1 itération, appliqué une période plus tard ;
  - mpc_N7_it1_lat40 : sensibilité à l'hypothèse de débit (25 MFLOP/s au lieu de 50 : seul N = 7 tient dans 40 ms) ;
  - suffixe _c : latence compensée (état prédit à l'instant d'application, fusee_rl/latence.py) : la version loyale.
Sorties : experiences/resultats_g/budget_calcul.json, experiences/resultats_g/brut/<batterie>__<variante>.npz

  .venv/bin/python experiences/g_budget_calcul.py --flop            # CPU : FLOP et choix de l'horizon réduit
  .venv/bin/python experiences/g_budget_calcul.py --variantes mpc_lat320,mpc_it2_lat120 --batteries V,U-modele
"""
import argparse
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import jax
import jax.numpy as jnp
import numpy as np

from fusee_rl import dynamique as dy
from fusee_rl import env as E
from fusee_rl import params
from fusee_rl.controle import evaluation as Ev
from fusee_rl.controle import mpc as M
from fusee_rl.latence import MPCLatence

ap = argparse.ArgumentParser()
ap.add_argument('--flop', action='store_true', help='compter les FLOP des variantes (CPU) et écrire le budget')
ap.add_argument('--variantes', default='')
ap.add_argument('--batteries', default=','.join(Ev.BATTERIES))
ap.add_argument('--n', type=int, default=1000)
args = ap.parse_args()

RAC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(RAC, 'experiences', 'resultats_g')
BRUT = os.path.join(RES, 'brut')
os.makedirs(BRUT, exist_ok=True)
SORTIE = os.path.join(RES, 'budget_calcul.json')
MFLOPS_ESP32 = 50.0        # hypothèse de D (d_temps_calcul.py), non mesurée
PERIODE_MS = 40.0          # boucle lente du MPC (25 Hz)
GRAINE_TEST = 20261203
P, PL, SOURCE = params.charger()
sortie = json.load(open(SORTIE)) if os.path.exists(SORTIE) else {}
sortie.setdefault('resultats', {})
sortie.setdefault('mcnemar', {})


def flops(f, *a):
    ca = jax.jit(f).lower(*a).compile().cost_analysis()
    ca = ca[0] if isinstance(ca, (list, tuple)) else ca
    return float(ca.get('flops', float('nan')))


def flop_resolution(c, x):
    """Même décompte que experiences/d_temps_calcul.py (flops_resolution_mpc)."""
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
    par_iter = f_lin + c.N * f_arr + len(c.alphas) * (c.N * f_av + f_cout) + f_cout
    return c.n_iter * par_iter + c.N * flops(fs, s0, U[0])


def variante(nom):
    """nom -> (contrôleur, description)."""
    b = sortie.get('budget', {})
    comp = nom.endswith('_c')                 # suffixe _c : latence compensée (prédiction de l'état)
    base = nom[:-2] if comp else nom
    d = dict(compense=comp)
    if base.startswith('mpc_lat'):
        L = int(base[len('mpc_lat'):])
        return MPCLatence(M.MPC(P), int(round(L / PERIODE_MS)), comp), dict(d, N=20, n_iter=6, latence_ms=L)
    if base == 'mpc_it2_lat120':
        return MPCLatence(M.MPC(P, n_iter=2), 3, comp), dict(d, N=20, n_iter=2, latence_ms=120)
    if base == 'mpc_reduit_lat40':
        N = b['N_reduit']
        return MPCLatence(M.MPC(P, N=N, n_iter=1), 1, comp), dict(d, N=N, n_iter=1, latence_ms=40)
    mm = re.fullmatch(r'mpc_N(\d+)_it(\d+)_lat(\d+)', base)       # variante libre, ex. mpc_N7_it1_lat40
    if mm:
        N, it, L = (int(g) for g in mm.groups())
        return MPCLatence(M.MPC(P, N=N, n_iter=it), int(round(L / PERIODE_MS)), comp), dict(d, N=N, n_iter=it, latence_ms=L)
    raise ValueError(nom)


if args.flop:
    cpu = jax.devices('cpu')[0]
    w0, _ = E.gaz_stationnaire(P, 0.9)
    x = dy.etat_initial(pos=(3.0, -2.0, 8.0), vel=(0.5, 0.0, -1.0), w=tuple(np.asarray(w0)), soc=0.9)
    bud = dict(hypothese_esp32_MFLOPS=MFLOPS_ESP32, periode_ms=PERIODE_MS, flop_par_resolution={})
    with jax.default_device(cpu):
        for N, it in [(20, 6), (20, 2), (20, 1)] + [(n, 1) for n in range(6, 21)]:
            fl = flop_resolution(M.MPC(P, N=N, n_iter=it), x)
            bud['flop_par_resolution']['N%d_it%d' % (N, it)] = dict(flop=fl, esp32_ms=fl / (MFLOPS_ESP32 * 1e3))
            print('N = %2d, %d itération(s) : %.3g FLOP -> %.1f ms sur l ESP32-S3 (hypothèse)' % (N, it, fl, fl / (MFLOPS_ESP32 * 1e3)))
    # horizon réduit : le plus grand N dont 1 itération tient dans une période, en laissant la place à l'estimateur
    # (8,3·10³ FLOP) et au retour d'état (4·10² FLOP x 4)
    marge = 8285 + 4 * 386
    ok = [n for n in range(6, 21) if bud['flop_par_resolution']['N%d_it1' % n]['flop'] + marge <= MFLOPS_ESP32 * 1e3 * PERIODE_MS]
    bud['N_reduit'] = max(ok)
    ok25 = [n for n in range(6, 21) if bud['flop_par_resolution']['N%d_it1' % n]['flop'] + marge <= 0.5 * MFLOPS_ESP32 * 1e3 * PERIODE_MS]
    bud['N_reduit_debit_moitie'] = max(ok25)      # sensibilité : débit effectif deux fois plus faible
    print('à %.0f MFLOP/s : N = %d' % (0.5 * MFLOPS_ESP32, bud['N_reduit_debit_moitie']))
    print('horizon réduit retenu : N = %d (%.2f s)' % (bud['N_reduit'], bud['N_reduit'] * 0.04))
    sortie['budget'] = bud
    json.dump(sortie, open(SORTIE, 'w'), indent=1, ensure_ascii=False)

sortie['meta'] = dict(params=SOURCE, n=args.n, graine_test=GRAINE_TEST, date=time.strftime('%Y-%m-%d %H:%M'),
                      gpu=str(jax.devices()[0]))
for nom in [v for v in args.variantes.split(',') if v]:
    ctrl, desc = variante(nom)
    for bat in args.batteries.split(','):
        sc = Ev.tirer_scenarios(jax.random.PRNGKey(GRAINE_TEST + Ev.BATTERIES.index(bat)), args.n, bat, P, PL)
        t0 = time.time()
        m, _ = Ev.simuler(ctrl, sc, P, PL)
        np.savez_compressed(os.path.join(BRUT, '%s__%s.npz' % (bat, nom)), **m)
        r = Ev.resumer(m)
        r.update(desc, duree_calcul_s=time.time() - t0)
        sortie['resultats']['%s__%s' % (bat, nom)] = r
        s = Ev.succes(m)
        print('%-11s %-18s succès %5.1f %% [%4.1f-%4.1f]  (%.0f s)' % (bat, nom, 100 * r['succes'][0], 100 * r['succes'][1],
                                                                 100 * r['succes'][2], r['duree_calcul_s']), flush=True)
        for ref, dos in (('amortie48', 'resultats_e'), ('mpc', 'resultats_d')):
            fr = os.path.join(RAC, 'experiences', dos, 'brut', '%s__%s.npz' % (bat, ref))
            sr = Ev.succes(dict(np.load(fr))) if os.path.exists(fr) else None
            if sr is not None and len(sr) == len(s):
                b, c, pv = Ev.mcnemar(sr, s)
                sortie['mcnemar']['%s__%s_vs_%s' % (bat, ref, nom)] = dict(reference_seule=b, variante_seule=c, p=pv)
                print('     McNemar %-9s seule %4d, %s seul %4d, p = %.2g' % (ref, b, nom, c, pv), flush=True)
        json.dump(sortie, open(SORTIE, 'w'), indent=1, ensure_ascii=False, default=float)
print('écrit', SORTIE)
