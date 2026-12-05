#!/usr/bin/env python3
"""Volet borne a posteriori — cascade PID réglée par CMA-ES (réglage équitable : graines d'entraînement 4242 + g, sélection sur la
validation 777 ; les graines de test 20261203 + k ne servent qu'à l'évaluation finale).

Variantes : --variante gains (7 gains en log) ou gains_ref (7 gains + 8 références de la tâche propres à la cascade).
Sorties : experiences/resultats_f/cmaes_<variante>.json, brut/<batterie>__cascade_cmaes_<variante>.npz
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import jax
import jax.numpy as jnp
import numpy as np

from fusee_rl import params
from fusee_rl.controle import evaluation as Ev
from fusee_rl.controle import reglage as Rg

RAC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(RAC, 'experiences', 'resultats_f')
BRUT = os.path.join(RES, 'brut')
os.makedirs(BRUT, exist_ok=True)
ap = argparse.ArgumentParser()
ap.add_argument('--variante', default='gains')
ap.add_argument('--gen', type=int, default=30)
ap.add_argument('--n_train', type=int, default=192)
ap.add_argument('--n_val', type=int, default=500)
ap.add_argument('--test', action='store_true', help='évaluer le meilleur sur les batteries de test')
args = ap.parse_args()
P, PL, _ = params.charger()
ref = args.variante == 'gains_ref'
fab = Rg.fab_cascade(P, avec_references=ref)
chemin = os.path.join(RES, 'cmaes_%s.json' % args.variante)
journal = json.load(open(chemin)) if os.path.exists(chemin) else {}

sc_val = Ev.tirer_scenarios(jax.random.PRNGKey(Rg.GRAINE_VALIDATION), args.n_val, 'V', P, PL)


def valider(theta):
    m = Rg.simuler_theta(fab, theta[None], sc_val, P, PL)
    return Rg.score(m)[0]


if 'meilleur' not in journal:
    x0 = Rg.theta0_cascade(ref)
    es = Rg.CMAES(x0, 0.3, popsize=16 if ref else 12, graine=1)
    hist = []
    best = (valider(x0), x0.copy())
    print('départ (gains de D) : validation J %.1f succès %.3f' % tuple(best[0]), flush=True)
    t0 = time.time()
    for g in range(args.gen):
        sc = Ev.tirer_scenarios(jax.random.PRNGKey(Rg.GRAINE_ENTRAINEMENT + g), args.n_train, 'V', P, PL)
        X = es.demander()
        sco = Rg.score(Rg.simuler_theta(fab, X, sc, P, PL))
        es.dire(X, sco[:, 0])
        ligne = dict(gen=g, J_min=float(sco[:, 0].min()), succ_max=float(sco[:, 1].max()), sigma=es.sigma, t=time.time() - t0)
        if g % 5 == 4 or g == args.gen - 1:
            v = valider(es.m)
            ligne.update(val_J=float(v[0]), val_succ=float(v[1]))
            if v[0] < best[0][0]:
                best = (v, es.m.copy())
        hist.append(ligne)
        print(ligne, flush=True)
    journal = dict(variante=args.variante, historique=hist, meilleur=best[1].tolist(), val=list(map(float, best[0])),
                   noms=Rg.NOMS_GAINS + (Rg.NOMS_REF if ref else []))
    th = np.asarray(best[1])
    journal['valeurs'] = dict(zip(Rg.NOMS_GAINS, np.exp(th[0:7]).tolist()))
    if ref:
        r = np.clip(Rg.REF0 + th[7:15] * Rg.REF_ECHELLE, Rg.REF_BORNES[:, 0], Rg.REF_BORNES[:, 1])
        journal['valeurs'].update(dict(zip(Rg.NOMS_REF, r.tolist())))
    json.dump(journal, open(chemin, 'w'), indent=1, ensure_ascii=False)
    print('meilleur (validation) :', journal['val'], journal['valeurs'], flush=True)

if args.test:
    th = jnp.asarray(journal['meilleur'], jnp.float32)
    ctrl = fab(th)
    journal.setdefault('test', {})
    for k, bat in enumerate(Ev.BATTERIES):
        sc = Ev.tirer_scenarios(jax.random.PRNGKey(20261203 + k), 1000, bat, P, PL)
        m, _ = Ev.simuler(ctrl, sc, P, PL)
        np.savez_compressed(os.path.join(BRUT, '%s__cascade_cmaes_%s.npz' % (bat, args.variante)), **m)
        r = Ev.resumer(m)
        journal['test'][bat] = r
        print(bat, 'succès %.3f' % r['succes'][0], flush=True)
        json.dump(journal, open(chemin, 'w'), indent=1, ensure_ascii=False, default=float)
