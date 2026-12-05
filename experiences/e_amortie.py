#!/usr/bin/env python3
"""Volet apprentissage — politique amortie du MPC : clonage de comportement (itération 0) puis DAgger.

Données : batterie V (distribution vue) tirée avec des graines d'ENTRAÎNEMENT (1000 + itération), jamais la graine de
test 20261203 + indice. Sélection de l\'itération retenue : succès sur une batterie V de VALIDATION (graine 777).
Sorties : experiences/resultats_e/<nom>/ (politique_itK.npz, journal.json), politique retenue politique.npz.

  XLA_PYTHON_CLIENT_PREALLOCATE=false \
      .venv/bin/python experiences/e_amortie.py --nom amortie64 --n_ep 2048 --iters 8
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
from fusee_rl.controle import mpc as M
from fusee_rl.rl import amortissement as A
from fusee_rl.rl import politique as Pol

ap = argparse.ArgumentParser()
ap.add_argument('--nom', default='amortie')
ap.add_argument('--n_ep', type=int, default=2048, help='épisodes par itération de collecte')
ap.add_argument('--iters', type=int, default=8, help='itérations DAgger après le clonage')
ap.add_argument('--cache', default='64,64')
ap.add_argument('--bruit', type=float, default=0.05, help='bruit DART (fraction de course / de m g) à l\'itération 0')
ap.add_argument('--bruit_dagger', type=float, default=0.0, help='bruit DART sur la commande de l\'élève aux itérations DAgger')
ap.add_argument('--epochs0', type=int, default=40)
ap.add_argument('--epochs', type=int, default=15)
ap.add_argument('--n_val', type=int, default=1000)
ap.add_argument('--graine', type=int, default=0)
ap.add_argument('--n_iter_mpc', type=int, default=6)
ap.add_argument('--donnees', default=None, help='npz (F, Y) d\'un run précédent : remplace la collecte de l\'itération 0')
ap.add_argument('--sous_ech', type=int, default=1, help='sous-échantillonnage des données reprises (--donnees)')
ap.add_argument('--etats', default='V', help='batterie d\'entraînement (V)')
args = ap.parse_args()

RAC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SORTIE = os.path.join(RAC, 'experiences', 'resultats_e', args.nom)
os.makedirs(SORTIE, exist_ok=True)
P, PL, SOURCE = params.charger()
cache = tuple(int(c) for c in args.cache.split(','))
expert = M.MPC(P, n_iter=args.n_iter_mpc)
GRAINE_VAL = 777
journal = dict(args=vars(args), params=SOURCE, iterations=[])


def scen(graine, n, bat='V'):
    return Ev.tirer_scenarios(jax.random.PRNGKey(graine), n, bat, P, PL)


def valider(pp, k):
    t0 = time.time()
    m, _ = Ev.simuler(Pol.Politique(P, pp), scen(GRAINE_VAL, args.n_val), P, PL)
    r = Ev.resumer(m)
    print('   validation V (graine %d) : succès %.1f %% [%.1f-%.1f], xy méd %.2f m, viol %.2f (%.0f s)' % (
        GRAINE_VAL, 100 * r['succes'][0], 100 * r['succes'][1], 100 * r['succes'][2], r['xy_med'][0],
        r['violations']['au_moins_une'], time.time() - t0), flush=True)
    return r


t_debut = time.time()
# ---------------------------------------------------------------- itération 0 : démonstrations de l'expert (bruitées)
t0 = time.time()
Fs, Ys = [], []
if args.donnees:
    d0 = np.load(os.path.join(RAC, args.donnees))
    Fs, Ys = [d0['F'][::args.sous_ech]], [d0['Y'][::args.sous_ech]]
    print('it 0 : %d échantillons repris de %s' % (len(Fs[0]), args.donnees), flush=True)
for b, bruit in enumerate(() if args.donnees else (0.0, args.bruit)):
    ctrl = A.Melange(P, expert, bruit=bruit, graine=args.graine * 100 + b)
    F, Y, m = A.collecter(ctrl, scen(1000 + 50 * args.graine + b, args.n_ep // 2), P, PL)
    print('it 0 expert (bruit %.2f) : %d échantillons, succès expert %.1f %% (%.0f s)' % (
        bruit, len(F), 100 * Ev.succes(m).mean(), time.time() - t0), flush=True)
    Fs.append(F)
    Ys.append(Y)
F, Y = np.concatenate(Fs), np.concatenate(Ys)
mu, sig = A.normalisation(F)
pp = dict(couches=Pol.init_mlp(jax.random.PRNGKey(args.graine), cache), mu=mu, sigma=sig)
pp, hist = A.entrainer(pp, F, Y, epochs=args.epochs0, graine=args.graine)
rmse = A.erreur_imitation(pp, F[::50], Y[::50])
r = valider(pp, 0)
Pol.sauver(os.path.join(SORTIE, 'politique_it0.npz'), pp, dict(iteration=0, cache=cache))
journal['iterations'].append(dict(it=0, n=int(len(F)), perte=hist, rmse=rmse.tolist(), validation=r, t=time.time() - t_debut))
json.dump(journal, open(os.path.join(SORTIE, 'journal.json'), 'w'), indent=1, ensure_ascii=False, default=float)
meilleur = (r['succes'][0], 0)

# ---------------------------------------------------------------- DAgger : l'élève pilote, l'expert étiquette
for it in range(1, args.iters + 1):
    t0 = time.time()
    ctrl = A.Melange(P, expert, params=pp, eleve=True, bruit=args.bruit_dagger, graine=args.graine * 100 + it)
    Fn, Yn, m = A.collecter(ctrl, scen(1000 + 50 * args.graine + 10 + it, args.n_ep, 'V'), P, PL)
    s_eleve = 100 * Ev.succes(m).mean()
    F, Y = np.concatenate([F, Fn]), np.concatenate([Y, Yn])
    print('it %d : élève %.1f %% sur ses épisodes d\'entraînement, +%d échantillons -> %d (%.0f s)' % (
        it, s_eleve, len(Fn), len(F), time.time() - t0), flush=True)
    pp, hist = A.entrainer(pp, F, Y, epochs=args.epochs, graine=args.graine + it, lr=5e-4)
    rmse = A.erreur_imitation(pp, Fn[::20], Yn[::20])
    r = valider(pp, it)
    Pol.sauver(os.path.join(SORTIE, 'politique_it%d.npz' % it), pp, dict(iteration=it, cache=cache))
    journal['iterations'].append(dict(it=it, n=int(len(F)), succes_eleve_entrainement=s_eleve, perte=hist,
                                      rmse_nouveaux=rmse.tolist(), validation=r, t=time.time() - t_debut))
    if r['succes'][0] >= meilleur[0]:
        meilleur = (r['succes'][0], it)
    json.dump(journal, open(os.path.join(SORTIE, 'journal.json'), 'w'), indent=1, ensure_ascii=False, default=float)

journal['retenue'] = dict(iteration=meilleur[1], succes_validation=meilleur[0])
import shutil
shutil.copy(os.path.join(SORTIE, 'politique_it%d.npz' % meilleur[1]), os.path.join(SORTIE, 'politique.npz'))
np.savez_compressed(os.path.join(SORTIE, 'donnees.npz'), F=F.astype(np.float32), Y=Y.astype(np.float32))
json.dump(journal, open(os.path.join(SORTIE, 'journal.json'), 'w'), indent=1, ensure_ascii=False, default=float)
print('retenue : itération %d (validation %.1f %%), total %.0f s' % (meilleur[1], 100 * meilleur[0], time.time() - t_debut))
