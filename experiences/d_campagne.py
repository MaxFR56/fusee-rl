#!/usr/bin/env python3
"""Volet commande optimale — campagne Monte-Carlo appariée (protocole : docs/controle_optimal.md §4) : baselines (cascade PID, LQR, guidage ZEM/ZEV) et
MPC iLQR sur les batteries N, V, U-* ; mêmes tirages (graine maîtresse de test) pour tous les contrôleurs.

Sorties : experiences/resultats_d/campagne.json (résumés, IC, McNemar), resultats_d/brut/<batterie>__<ctrl>.npz.
Lancement (GPU, ~1 h pour N = 1000) :
  XLA_PYTHON_CLIENT_PREALLOCATE=false \
      .venv/bin/python experiences/d_campagne.py --n 1000
Options : --batteries N,V,... --ctrl cascade,lqr,guidage,mpc --oracle (ajoute l'ablation « état vrai » sur V)
          --ablations (horizon et itérations du MPC sur V).
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import jax
import numpy as np

from fusee_rl import params
from fusee_rl.controle import baselines as B
from fusee_rl.controle import evaluation as Ev
from fusee_rl.controle import mpc as M

RAC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(RAC, 'experiences', 'resultats_d')
BRUT = os.path.join(RES, 'brut')
os.makedirs(BRUT, exist_ok=True)
GRAINE_TEST = 20261203          # graine maîtresse de test (jamais utilisée pour régler)

ap = argparse.ArgumentParser()
ap.add_argument('--n', type=int, default=1000)
ap.add_argument('--batteries', default=','.join(Ev.BATTERIES), help='liste, ou « aucune »')
ap.add_argument('--ctrl', default='cascade,lqr,guidage,mpc')
ap.add_argument('--oracle', action='store_true')
ap.add_argument('--ablations', action='store_true')
ap.add_argument('--abl', default='', help='liste restreinte d\'ablations (noms de ABL)')
ap.add_argument('--sortie', default='campagne.json')
args = ap.parse_args()

P, PL, SOURCE = params.charger()
FAB = {
    'cascade': lambda: B.Cascade(P),
    'lqr': lambda: B.LQR(P),
    'guidage': lambda: B.Guidage(P),
    'mpc': lambda: M.MPC(P),
}
ABL = {
    'mpc_N10': lambda: M.MPC(P, N=10),           # horizon 0,4 s
    'mpc_N30': lambda: M.MPC(P, N=30),           # horizon 1,2 s
    'mpc_N40': lambda: M.MPC(P, N=40),           # horizon 1,6 s
    'mpc_N60': lambda: M.MPC(P, N=60),           # horizon 2,4 s   (référence : N = 20, 0,8 s)
    'mpc_it2': lambda: M.MPC(P, n_iter=2),
    'mpc_sans_retour': lambda: M.MPC(P, retour_etat=False),
    'mpc_sans_perturbation': lambda: M.MPC(P, tau_dist=1e9),
}

chemin = os.path.join(RES, args.sortie)
sortie = json.load(open(chemin)) if os.path.exists(chemin) else {}
sortie['meta'] = dict(params=SOURCE, n=args.n, graine_test=GRAINE_TEST, seuils=Ev.SEUILS, t_max_s=Ev.T_MAX,
                      gpu=str(jax.devices()[0]), date=time.strftime('%Y-%m-%d %H:%M'))
sortie.setdefault('resultats', {})


def lancer(bat, nom, fab, oracle=False):
    cle = '%s__%s%s' % (bat, nom, '__oracle' if oracle else '')
    graine = GRAINE_TEST + (Ev.BATTERIES.index(bat) if bat in Ev.BATTERIES else 99)
    sc = Ev.tirer_scenarios(jax.random.PRNGKey(graine), args.n, bat, P, PL)
    t0 = time.time()
    m, _ = Ev.simuler(fab(), sc, P, PL, oracle=oracle)
    duree = time.time() - t0
    np.savez_compressed(os.path.join(BRUT, cle + '.npz'), **m)
    r = Ev.resumer(m)
    r['duree_calcul_s'] = duree
    r['oracle'] = oracle
    sortie['resultats'][cle] = r
    print('%-12s %-24s succès %5.1f %% [%4.1f-%4.1f]  xy med %.2f m  |vz| %.2f  vxy %.2f  incl %.1f°  viol %.2f  (%.0f s)' % (
        bat, nom + (' oracle' if oracle else ''), 100 * r['succes'][0], 100 * r['succes'][1], 100 * r['succes'][2],
        r['xy_med'][0], r['vz_moy'][0], r['vxy_moy'][0], r['incl_moy'][0], r['violations']['au_moins_une'], duree), flush=True)
    json.dump(sortie, open(chemin, 'w'), indent=1, ensure_ascii=False, default=float)
    return m


ctrls = args.ctrl.split(',')
for bat in ([] if args.batteries == 'aucune' else args.batteries.split(',')):
    succ = {}
    for nom in ctrls:
        m = lancer(bat, nom, FAB[nom])
        succ[nom] = Ev.succes(m)
    if 'mpc' in succ:
        for nom in ('cascade', 'lqr', 'guidage'):
            if nom not in succ and os.path.exists(os.path.join(BRUT, '%s__%s.npz' % (bat, nom))):
                succ[nom] = Ev.succes(dict(np.load(os.path.join(BRUT, '%s__%s.npz' % (bat, nom)))))
        for nom in succ:
            if nom != 'mpc':
                b, c, pv = Ev.mcnemar(succ['mpc'], succ[nom])
                sortie.setdefault('mcnemar', {})['%s__mpc_vs_%s' % (bat, nom)] = dict(mpc_seul=b, baseline_seule=c, p=pv)
                print('   McNemar MPC vs %s : MPC seul %d, %s seul %d, p = %.2g' % (nom, b, nom, c, pv))
        json.dump(sortie, open(chemin, 'w'), indent=1, ensure_ascii=False, default=float)

if args.oracle:
    for nom in ctrls:
        lancer('V', nom, FAB[nom], oracle=True)
if args.ablations or args.abl:
    for nom, fab in ABL.items():
        if not args.abl or nom in args.abl.split(','):
            lancer('V', nom, fab)
print('écrit', chemin)
