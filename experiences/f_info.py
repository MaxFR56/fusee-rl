#!/usr/bin/env python3
"""Volet borne a posteriori — ablations d'information pour attribuer les échecs : contrôleurs de D avec l'ÉTAT VRAI (sans estimateur,
paramètres nominaux) sur toutes les batteries de test. Avec l'oracle « paramètres vrais + perturbation exacte »
(f_oracle.py, étape 1), on sépare : estimation / capteurs, modèle et perturbations, structure du contrôleur.
Sortie : experiences/resultats_f/brut_info/<batterie>__<ctrl>__etat_vrai.npz"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import jax, numpy as np
from fusee_rl import params
from fusee_rl.controle import evaluation as Ev, baselines as B, mpc as M
RAC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(RAC, 'experiences', 'resultats_f', 'brut_info'); os.makedirs(D, exist_ok=True)
P, PL, _ = params.charger()
ctrls = sys.argv[1].split(',') if len(sys.argv) > 1 else ['mpc', 'cascade']
for k, bat in enumerate(Ev.BATTERIES):
    sc = Ev.tirer_scenarios(jax.random.PRNGKey(20261203 + k), 1000, bat, P, PL)
    for c in ctrls:
        f = os.path.join(D, '%s__%s__etat_vrai.npz' % (bat, c))
        if os.path.exists(f):
            continue
        t0 = time.time()
        m, _ = Ev.simuler(M.MPC(P) if c == 'mpc' else B.Cascade(P), sc, P, PL, oracle=True)
        np.savez_compressed(f, **m)
        print(bat, c, 'état vrai : succès %.3f (%.0f s)' % (Ev.succes(m).mean(), time.time() - t0), flush=True)
