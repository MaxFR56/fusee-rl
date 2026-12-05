#!/usr/bin/env python3
"""Volet information — politique amortie du MPC (clonage puis DAgger), variantes « information » et « robuste ».

Procédure et budgets IDENTIQUES aux 3 graines de G (`g_graines.sh` : 48×48, 2 048 épisodes par collecte, 5 itérations
DAgger, 40 puis 15 époques, bruit DART 0,05 à l'itération 0, même expert MPC de D à 6 itérations, mêmes graines
d'entraînement 1000 + 50 g + …, sélection sur V de VALIDATION graine 777). Seules différences :
  --enrichi : observation enrichie (32 entrées, fusee_rl/rl/information.py) ;
  --mtf01   : épisodes d'entraînement ET de validation avec le télémètre MTF-01 réaliste (bruit max(4 cm, 2 % d)) ;
  --dr      : paramètres des épisodes d'ENTRAÎNEMENT tirés dans les plages du banc (information.PLAGES_BANC) ;
              la validation reste V (plages de V) : aucune sélection sur U-*.
Collecte par moitiés et jeu de données gardé sur le GPU (mémoire de l'hôte ≤ 6 Go) : même nombre d'épisodes,
mêmes calculs (I.entrainer = amortissement.entrainer sans copie des données dans l'exécutable).

  XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.22 \
      .venv/bin/python experiences/i_amortie.py --nom enrichie_g10 --enrichi --mtf01 --graine 10
Sorties : experiences/resultats_i/<nom>/ (politique.npz, journal.json).
"""
import argparse
import json
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import jax
import jax.numpy as jnp
import numpy as np

from fusee_rl import params
from fusee_rl.controle import evaluation as Ev
from fusee_rl.controle import mpc as M
from fusee_rl.rl import amortissement as A
from fusee_rl.rl import information as I
from fusee_rl.rl import politique as Pol

ap = argparse.ArgumentParser()
ap.add_argument('--nom', required=True)
ap.add_argument('--enrichi', action='store_true')
ap.add_argument('--mtf01', action='store_true')
ap.add_argument('--dr', action='store_true')
ap.add_argument('--graine', type=int, default=10)
ap.add_argument('--n_ep', type=int, default=2048)
ap.add_argument('--iters', type=int, default=5)
ap.add_argument('--cache', default='48,48')
ap.add_argument('--bruit', type=float, default=0.05)
ap.add_argument('--epochs0', type=int, default=40)
ap.add_argument('--epochs', type=int, default=15)
ap.add_argument('--n_val', type=int, default=1000)
args = ap.parse_args()

RAC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SORTIE = os.path.join(RAC, 'experiences', 'resultats_i', args.nom)
os.makedirs(SORTIE, exist_ok=True)
P, PL, SOURCE = params.charger()
PL_ENT = I.plages_banc(PL) if args.dr else PL
cache = tuple(int(c) for c in args.cache.split(','))
expert = M.MPC(P, n_iter=6)
GRAINE_VAL = 777
n_in = I.N_ENTREES_ENR if args.enrichi else Pol.N_ENTREES
journal = dict(args=vars(args), params=SOURCE, n_entrees=n_in, iterations=[],
               plages_entrainement={k: PL_ENT[k] for k in I.PLAGES_BANC} if args.dr else None)


def scen(graine, n, plages):
    sc = Ev.tirer_scenarios(jax.random.PRNGKey(graine), n, 'V', P, plages)
    return I.avec_mtf01(sc) if args.mtf01 else sc


def valider(pp):
    t0 = time.time()
    m, _ = I.simuler(I.politique(P, pp, args.enrichi), scen(GRAINE_VAL, args.n_val, PL), P, PL)
    r = Ev.resumer(m)
    print('   validation V (graine %d) : succès %.1f %% [%.1f-%.1f] (%.0f s)' % (
        GRAINE_VAL, 100 * r['succes'][0], 100 * r['succes'][1], 100 * r['succes'][2], time.time() - t0), flush=True)
    return r


def melange(**kw):
    return (I.MelangeEnrichi if args.enrichi else A.Melange)(P, expert, **kw)


t_debut = time.time()
g = args.graine
Fs, Ys = [], []
for b, bruit in enumerate((0.0, args.bruit)):
    t0 = time.time()
    F, Y, m = I.collecter(melange(bruit=bruit, graine=g * 100 + b), scen(1000 + 50 * g + b, args.n_ep // 2, PL_ENT),
                          P, PL, args.enrichi)
    print('it 0 expert (bruit %.2f) : %d échantillons, succès expert %.1f %% (%.0f s)' % (
        bruit, len(F), 100 * Ev.succes(m).mean(), time.time() - t0), flush=True)
    Fs.append(F)
    Ys.append(Y)
# données gardées sur le GPU (jnp) : la mémoire de l'hôte ne contient que la dernière collecte (limite de 6 Go)
F, Y = jnp.asarray(np.concatenate(Fs)), jnp.asarray(np.concatenate(Ys))
del Fs, Ys
mu, sig = A.normalisation(F)
pp = dict(couches=Pol.init_mlp(jax.random.PRNGKey(g), cache, n_in=n_in), mu=mu, sigma=sig)
pp, hist = I.entrainer(pp, F, Y, epochs=args.epochs0, graine=g)
jax.clear_caches()
r = valider(pp)
Pol.sauver(os.path.join(SORTIE, 'politique_it0.npz'), pp, dict(iteration=0, cache=cache, n_entrees=n_in))
journal['iterations'].append(dict(it=0, n=int(len(F)), perte=hist, validation=r, t=time.time() - t_debut))
meilleur = (r['succes'][0], 0)
for it in range(1, args.iters + 1):
    t0 = time.time()
    Fn, Yn, m = I.collecter(melange(params=pp, eleve=True, bruit=0.0, graine=g * 100 + it),
                            scen(1000 + 50 * g + 10 + it, args.n_ep, PL_ENT), P, PL, args.enrichi)
    s_el = 100 * Ev.succes(m).mean()
    F, Y = jnp.concatenate([F, jnp.asarray(Fn)]), jnp.concatenate([Y, jnp.asarray(Yn)])
    del Fn, Yn
    print('it %d : élève %.1f %% sur ses épisodes d entraînement -> %d échantillons (%.0f s)' % (
        it, s_el, len(F), time.time() - t0), flush=True)
    pp, hist = I.entrainer(pp, F, Y, epochs=args.epochs, graine=g + it, lr=5e-4)
    jax.clear_caches()
    r = valider(pp)
    Pol.sauver(os.path.join(SORTIE, 'politique_it%d.npz' % it), pp, dict(iteration=it, cache=cache, n_entrees=n_in))
    journal['iterations'].append(dict(it=it, n=int(len(F)), succes_eleve_entrainement=s_el, perte=hist,
                                      validation=r, t=time.time() - t_debut))
    if r['succes'][0] >= meilleur[0]:
        meilleur = (r['succes'][0], it)
    json.dump(journal, open(os.path.join(SORTIE, 'journal.json'), 'w'), indent=1, ensure_ascii=False, default=float)
journal['retenue'] = dict(iteration=meilleur[1], succes_validation=meilleur[0])
shutil.copy(os.path.join(SORTIE, 'politique_it%d.npz' % meilleur[1]), os.path.join(SORTIE, 'politique.npz'))
json.dump(journal, open(os.path.join(SORTIE, 'journal.json'), 'w'), indent=1, ensure_ascii=False, default=float)
print('retenue : itération %d (validation %.1f %%), total %.0f s' % (meilleur[1], 100 * meilleur[0], time.time() - t_debut))
