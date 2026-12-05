#!/usr/bin/env python3
"""Volet apprentissage — PPO JAX sur GPU (randomisation de domaine = batterie V, graines d'entraînement), départ de zéro ou
affinage de la politique amortie avec régularisation KL vers elle. Sélection : succès sur la batterie V de VALIDATION
(graine 777, jamais la graine de test).

  XLA_PYTHON_CLIENT_PREALLOCATE=false \
      .venv/bin/python experiences/e_ppo.py --nom ppo_affine --depart experiences/resultats_e/amortie64/politique.npz --pas 2e9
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
from fusee_rl.rl import env_rl as R
from fusee_rl.rl import politique as Pol
from fusee_rl.rl import ppo

ap = argparse.ArgumentParser()
ap.add_argument('--nom', required=True)
ap.add_argument('--depart', default=None, help='politique amortie (npz) ; sinon départ de zéro')
ap.add_argument('--normalisation', default=None, help='npz dont on prend mu/sigma (départ de zéro)')
ap.add_argument('--pas', type=float, default=2e9)
ap.add_argument('--envs', type=int, default=4096)
ap.add_argument('--n_pas', type=int, default=128)
ap.add_argument('--lr', type=float, default=1e-4)
ap.add_argument('--kl', type=float, default=1.0, help='lambda KL vers la politique de départ (0 : aucun)')
ap.add_argument('--log_std', type=float, default=-2.3)
ap.add_argument('--gel', type=int, default=20, help='mises à jour du critique seul au départ')
ap.add_argument('--gamma', type=float, default=0.995)
ap.add_argument('--chunk', type=int, default=10)
ap.add_argument('--eval_tous', type=int, default=40)
ap.add_argument('--n_val', type=int, default=1000)
ap.add_argument('--graine', type=int, default=0)
ap.add_argument('--cache', default='64,64')
args = ap.parse_args()

RAC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SORTIE = os.path.join(RAC, 'experiences', 'resultats_e', args.nom)
os.makedirs(SORTIE, exist_ok=True)
P, PL, SOURCE = params.charger()
key = jax.random.PRNGKey(10_000 + args.graine)
if args.depart:
    pp0 = Pol.charger(args.depart)
else:
    norm = Pol.charger(args.normalisation)
    pp0 = dict(couches=Pol.init_mlp(key, tuple(int(c) for c in args.cache.split(','))), mu=norm['mu'], sigma=norm['sigma'])
bc = pp0 if (args.depart and args.kl > 0) else None
cfg = ppo.Config(n_env=args.envs, n_pas=args.n_pas, lr=args.lr, lam_kl=args.kl if bc is not None else 0.0,
                 log_std0=args.log_std, gamma=args.gamma)
init, bloc, opt = ppo.creer(P, PL, pp0, cfg, bc=bc)
prm = ppo.init_params(jax.random.fold_in(key, 1), pp0, cfg)
runner = init(jax.random.fold_in(key, 2), prm)
GRAINE_VAL = 777
sc_val = Ev.tirer_scenarios(jax.random.PRNGKey(GRAINE_VAL), args.n_val, 'V', P, PL)
journal = dict(args=vars(args), params=SOURCE, courbe=[], evals=[])


def evaluer(prm, n_fait):
    t0 = time.time()
    pp = ppo.politique_moyenne(prm, pp0)
    m, _ = Ev.simuler(Pol.Politique(P, pp), sc_val, P, PL)
    r = Ev.resumer(m)
    ev = dict(pas=n_fait, succes=r['succes'], xy_med=r['xy_med'][0], viol=r['violations']['au_moins_une'],
              classes=r['classes_echec'])
    print('   éval V-validation : succès %.1f %% [%.1f-%.1f]  xy méd %.2f  viol %.2f  (%.0f s)' % (
        100 * r['succes'][0], 100 * r['succes'][1], 100 * r['succes'][2], ev['xy_med'], ev['viol'], time.time() - t0), flush=True)
    return ev, pp


n_par_maj = args.envs * args.n_pas
n_maj = int(args.pas // n_par_maj)
t0 = time.time()
n_fait = 0
meilleur = -1.0
if args.depart:
    ev, pp = evaluer(runner[0], 0)
    journal['evals'].append(ev)
    meilleur = ev['succes'][0]
    Pol.sauver(os.path.join(SORTIE, 'politique.npz'), pp, dict(pas=0))
# phase de gel : critique seul (lr acteur = 0)
if args.gel > 0:
    init_g, bloc_g, opt_g = ppo.creer(P, PL, pp0, cfg._replace(lr=0.0), bc=bc)
    prm_, _, s_, k_ = runner
    r_g = (prm_, opt_g.init(prm_), s_, k_)
    r_g, met = bloc_g(r_g, args.gel)
    prm_, _, s_, k_ = r_g
    runner = (prm_, opt.init(prm_), s_, k_)
    n_fait += args.gel * n_par_maj
    print('gel du critique : %d mises à jour, pv %.3f, r %.4f (%.0f s)' % (args.gel, float(met['pv'][-1]), float(met['r'][-1]), time.time() - t0), flush=True)
print('%d mises à jour de %d pas' % (n_maj, n_par_maj), flush=True)
i = 0
while i < n_maj:
    runner, met = bloc(runner, args.chunk)
    met = {k: np.asarray(v) for k, v in met.items()}
    i += args.chunk
    n_fait += args.chunk * n_par_maj
    dt = time.time() - t0
    c = {k: float(v[-1]) for k, v in met.items()}
    c.update(pas=n_fait, t=dt)
    journal['courbe'].append(c)
    print('%6.3f G pas  %5.0f s  %4.1f M pas/s  r %.4f  succès/fin %.3f  pv %.3f  kl %.4f  std %.3f' % (
        n_fait / 1e9, dt, n_fait / dt / 1e6, c['r'], c['succes_par_fin'], c['pv'], c['kl'], c['std']), flush=True)
    if (i // args.chunk) % max(args.eval_tous // args.chunk, 1) == 0 or i >= n_maj:
        ev, pp = evaluer(runner[0], n_fait)
        journal['evals'].append(ev)
        Pol.sauver(os.path.join(SORTIE, 'politique_dernier.npz'), pp, dict(pas=n_fait))
        if ev['succes'][0] >= meilleur:
            meilleur = ev['succes'][0]
            Pol.sauver(os.path.join(SORTIE, 'politique.npz'), pp, dict(pas=n_fait))
    json.dump(journal, open(os.path.join(SORTIE, 'journal.json'), 'w'), indent=1, ensure_ascii=False, default=float)
print('fini en %.0f s, meilleur succès de validation %.1f %%' % (time.time() - t0, 100 * meilleur))
