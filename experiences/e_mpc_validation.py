#!/usr/bin/env python3
"""Volet apprentissage — référence : MPC de D et baselines sur la batterie V de VALIDATION (graine 777) utilisée pour choisir les
itérations des politiques apprises (aucune graine de test). Sortie : experiences/resultats_e/validation_references.json"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import jax
from fusee_rl import params
from fusee_rl.controle import baselines as B
from fusee_rl.controle import evaluation as Ev
from fusee_rl.controle import mpc as M
P, PL, _ = params.charger()
RAC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sc = Ev.tirer_scenarios(jax.random.PRNGKey(777), 1000, 'V', P, PL)
out = {}
for nom, c in (('mpc', M.MPC(P)), ('cascade', B.Cascade(P)), ('lqr', B.LQR(P)), ('guidage', B.Guidage(P))):
    t0 = time.time()
    m, _ = Ev.simuler(c, sc, P, PL)
    out[nom] = Ev.resumer(m)
    print(nom, '%.1f %%' % (100 * out[nom]['succes'][0]), '%.0f s' % (time.time() - t0), flush=True)
json.dump(out, open(os.path.join(RAC, 'experiences', 'resultats_e', 'validation_references.json'), 'w'), indent=1, ensure_ascii=False, default=float)
