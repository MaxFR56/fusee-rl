#!/usr/bin/env python3
"""Volet commande optimale — logique de modes : vol en mode drone (consigne de position) puis bouton -> atterrissage localisé.

Scénario inspiré de l'essai extérieur d'EmboRockETH (Spannagl et al. 2021 : montée à 10 m, translation, descente,
v_max = 3 m/s, GPS ; erreur d'atterrissage < 0,5 m) : départ en stationnaire à 2 m, 6 m à côté de la cible ; mode drone
vers (-6, 0, 10) m ; bouton à t = 6 s ; atterrissage sur la cible (origine). Conditions de la batterie V (paramètres
tirés, vent 0-4 m/s, capteurs bruités, estimateur commun). N = 200 par contrôleur, mêmes tirages.
Sorties : experiences/resultats_d/mode_drone.json, traces (un épisode) dans mode_drone_traces.npz.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import jax
import jax.numpy as jnp
import numpy as np

from fusee_rl import params
from fusee_rl.controle import baselines as B
from fusee_rl.controle import evaluation as Ev
from fusee_rl.controle import mpc as M

RAC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(RAC, 'experiences', 'resultats_d')
os.makedirs(RES, exist_ok=True)
P, PL, _ = params.charger()
N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
P0 = jnp.array([-6.0, 0.0, 2.0])
P_REF = jnp.array([-6.0, 0.0, 10.0])
T_BOUTON = 6.0

sc = Ev.tirer_scenarios(jax.random.PRNGKey(424242), N, 'V', P, PL)
sc['pos'] = jnp.tile(P0[None], (N, 1))
sc['vel'] = jnp.zeros((N, 3))
sc['q'] = jnp.tile(jnp.array([1.0, 0.0, 0.0, 0.0])[None], (N, 1))
sc['om'] = jnp.zeros((N, 3))
out = dict(scenario=dict(depart=P0.tolist(), consigne_drone=P_REF.tolist(), t_bouton_s=T_BOUTON, n=N, conditions='V'))
traces = {}
for nom, c in (('cascade', B.Cascade(P)), ('lqr', B.LQR(P)), ('guidage', B.Guidage(P)), ('mpc', M.MPC(P))):
    m, tr = Ev.simuler(c, sc, P, PL, t_bouton=T_BOUTON, p_ref=P_REF, trace=True, pas_trace=5)
    r = Ev.resumer(m)
    xy = Ev.grandeurs_contact(m)[0]
    ok = m['contact'] & ~m['perte']
    out[nom] = dict(succes=r['succes'], xy_med=r['xy_med'], xy_p95=r['xy_p95'], xy_max=float(np.max(xy[ok])) if ok.any() else None,
                    part_sous_50cm=float(np.mean((xy <= 0.5) & ok)), vz_moy=r['vz_moy'], vxy_moy=r['vxy_moy'],
                    classes=r['classes_echec'], violations=r['violations'], duree_moy_s=r['duree_moy_s'])
    traces[nom + '_x'] = tr['x'][:4]
    traces[nom + '_a'] = tr['a'][:4]
    traces[nom + '_xy_toucher'] = xy
    print('%-8s succès %.1f %% [%.1f-%.1f]  xy med %.2f m  p95 %.2f  < 0,5 m : %.1f %%' % (
        nom, 100 * r['succes'][0], 100 * r['succes'][1], 100 * r['succes'][2], r['xy_med'][0], r['xy_p95'] or np.nan,
        100 * out[nom]['part_sous_50cm']), flush=True)
np.savez_compressed(os.path.join(RES, 'mode_drone_traces.npz'), **traces)
json.dump(out, open(os.path.join(RES, 'mode_drone.json'), 'w'), indent=1, ensure_ascii=False, default=float)
