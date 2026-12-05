#!/usr/bin/env python3
"""Volet borne a posteriori — évaluation des nouveaux contrôleurs de contrôle optimal (mêmes estimateur, contraintes, métriques que D).
  f_controleurs.py validation mpc_tlqr_N20,mpc_tlqr_N30,...   (graine 777, n = 500 : SÉLECTION)
  f_controleurs.py test mpc_tlqr_N30,...                      (graines de test 20261203 + k, n = 1000, 7 batteries)
Sorties : experiences/resultats_f/controleurs.json ; brut/<batterie>__<nom>.npz (test) ; brut_val/V__<nom>.npz.
"""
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
from fusee_rl.controle import mpc_plus as MP
from fusee_rl.controle import reglage as Rg

RAC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(RAC, 'experiences', 'resultats_f')
P, PL, _ = params.charger()


def fab(nom):
    if nom == 'mpc_D':
        from fusee_rl.controle import mpc as M
        return M.MPC(P)
    if nom in ('cascade_D', 'lqr_D'):
        from fusee_rl.controle import baselines as B
        return B.Cascade(P) if nom == 'cascade_D' else B.LQR(P)
    if nom.startswith('mpc_refcmaes'):
        j = json.load(open(os.path.join(RES, 'cmaes_gains_ref.json')))['valeurs']
        tache = Rg.TacheParam(**{k: j[k] for k in Rg.NOMS_REF})
        return MP.MPCReferences(P, tache, k_pos=j['k_pos'])
    if nom.startswith('mpc_tlqr_N'):
        return MP.MPCTerminalLQR(P, N=int(nom.split('N')[1]))
    if nom.startswith('mppi'):
        K = int(nom.split('_K')[1].split('_')[0]) if '_K' in nom else 256
        N = int(nom.split('_N')[1].split('_')[0]) if '_N' in nom else 25
        sg = float(nom.split('_s')[1]) if '_s' in nom else 1.0
        return MP.MPPI(P, N=N, K=K, sigma=tuple(sg * np.array([0.06, 0.06, 1.5, 0.004])))
    if nom.startswith('lqr_i'):
        from fusee_rl.controle import lqr_integral as LI
        f = float(nom.split('_q')[1]) if '_q' in nom else 1.0
        return LI.LQRIntegral(P, qi=tuple(f * np.array([0.3, 0.3, 0.6])))
    if nom.startswith('cascade_cmaes_'):
        v = nom[len('cascade_cmaes_'):]
        j = json.load(open(os.path.join(RES, 'cmaes_%s.json' % v)))
        return Rg.fab_cascade(P, avec_references=(v == 'gains_ref'))(jnp.asarray(j['meilleur'], jnp.float32))
    raise KeyError(nom)


mode, noms = sys.argv[1], sys.argv[2].split(',')
bats = sys.argv[3].split(',') if len(sys.argv) > 3 else list(Ev.BATTERIES)
chemin = os.path.join(RES, 'controleurs.json')
for nom in noms:
    ctrl = fab(nom)
    if mode == 'validation':
        sc = Ev.tirer_scenarios(jax.random.PRNGKey(Rg.GRAINE_VALIDATION), 500, 'V', P, PL)
        cas = [('V-val', sc, os.path.join(RES, 'brut_val', 'V__%s.npz' % nom))]
    else:
        cas = [(b, Ev.tirer_scenarios(jax.random.PRNGKey(20261203 + Ev.BATTERIES.index(b)), 1000, b, P, PL),
                os.path.join(RES, 'brut', '%s__%s.npz' % (b, nom))) for b in bats]
    for bat, sc, f in cas:
        os.makedirs(os.path.dirname(f), exist_ok=True)
        t0 = time.time()
        m, _ = Ev.simuler(ctrl, sc, P, PL)
        np.savez_compressed(f, **m)
        r = Ev.resumer(m)
        r['duree_calcul_s'] = time.time() - t0
        J = json.load(open(chemin)) if os.path.exists(chemin) else {}
        J['%s__%s' % (bat, nom)] = r
        json.dump(J, open(chemin, 'w'), indent=1, ensure_ascii=False, default=float)
        print('%-10s %-22s succès %.3f [%.3f-%.3f]  J %.1f  (%.0f s)' % (bat, nom, r['succes'][0], r['succes'][1], r['succes'][2],
                                                                     r['J_moy'][0], r['duree_calcul_s']), flush=True)
