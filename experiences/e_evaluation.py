#!/usr/bin/env python3
"""Volet apprentissage — évaluation FINALE des politiques apprises sur les batteries de test de D (graine 20261203 + indice,
mêmes tirages que D, N = 1000 par case), une seule fois après gel des politiques ; McNemar apparié contre le MPC et
les baselines (experiences/resultats_d/brut/*.npz).

  .venv/bin/python experiences/e_evaluation.py --pol amortie=experiences/resultats_e/amortie64/politique.npz,ppo=...
Sorties : experiences/resultats_e/evaluation.json, experiences/resultats_e/brut/<batterie>__<nom>.npz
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
from fusee_rl.controle import evaluation as Ev
from fusee_rl.rl import politique as Pol

ap = argparse.ArgumentParser()
ap.add_argument('--pol', required=True, help='nom=chemin.npz,...')
ap.add_argument('--n', type=int, default=1000)
ap.add_argument('--batteries', default=','.join(Ev.BATTERIES))
ap.add_argument('--sortie', default='evaluation.json')
args = ap.parse_args()

RAC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(RAC, 'experiences', 'resultats_e')
BRUT = os.path.join(RES, 'brut')
BRUT_D = os.path.join(RAC, 'experiences', 'resultats_d', 'brut')
os.makedirs(BRUT, exist_ok=True)
GRAINE_TEST = 20261203
P, PL, SOURCE = params.charger()
chemin = os.path.join(RES, args.sortie)
sortie = json.load(open(chemin)) if os.path.exists(chemin) else {}
sortie['meta'] = dict(params=SOURCE, n=args.n, graine_test=GRAINE_TEST, date=time.strftime('%Y-%m-%d %H:%M'),
                      gpu=str(jax.devices()[0]))
sortie.setdefault('resultats', {})
sortie.setdefault('mcnemar', {})
pols = dict(kv.split('=') for kv in args.pol.split(','))
for bat in args.batteries.split(','):
    sc = Ev.tirer_scenarios(jax.random.PRNGKey(GRAINE_TEST + Ev.BATTERIES.index(bat)), args.n, bat, P, PL)
    for nom, f in pols.items():
        t0 = time.time()
        m, _ = Ev.simuler(Pol.Politique(P, Pol.charger(os.path.join(RAC, f)), nom=nom), sc, P, PL)
        np.savez_compressed(os.path.join(BRUT, '%s__%s.npz' % (bat, nom)), **m)
        r = Ev.resumer(m)
        r['duree_calcul_s'] = time.time() - t0
        r['politique'] = f
        sortie['resultats']['%s__%s' % (bat, nom)] = r
        s = Ev.succes(m)
        print('%-11s %-10s succès %5.1f %% [%4.1f-%4.1f]  xy méd %.2f  viol %.2f  (%.0f s)' % (
            bat, nom, 100 * r['succes'][0], 100 * r['succes'][1], 100 * r['succes'][2], r['xy_med'][0],
            r['violations']['au_moins_une'], r['duree_calcul_s']), flush=True)
        for ref in ('mpc', 'cascade', 'lqr', 'guidage'):
            fr = os.path.join(BRUT_D, '%s__%s.npz' % (bat, ref))
            if os.path.exists(fr):
                sr = Ev.succes(dict(np.load(fr)))
                b, c, pv = Ev.mcnemar(s, sr)
                sortie['mcnemar']['%s__%s_vs_%s' % (bat, nom, ref)] = dict(politique_seule=b, reference_seule=c, p=pv)
                print('     McNemar contre %-8s : %s seule %4d, %s seul %4d, p = %.2g' % (ref, nom, b, ref, c, pv))
        json.dump(sortie, open(chemin, 'w'), indent=1, ensure_ascii=False, default=float)
print('écrit', chemin)
