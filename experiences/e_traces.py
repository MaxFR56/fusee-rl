#!/usr/bin/env python3
"""Volet apprentissage — traces précalculées (JSON) pour la figure interactive du site : quelques épisodes représentatifs par
batterie (mêmes tirages de test pour toutes les méthodes), toutes les méthodes (cascade, LQR, guidage, MPC, politiques
apprises). Épisodes : les 4 premiers de la batterie + 2 où le MPC échoue (s'il y en a), d'après resultats_d/brut.

  .venv/bin/python experiences/e_traces.py --pol amortie=...npz,ppo=...npz
Sortie : resultats/traces_<batterie>.json (20 Hz) + resultats/traces_index.json
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import jax
import numpy as np
from fusee_rl import params
from fusee_rl.controle import baselines as B
from fusee_rl.controle import evaluation as Ev
from fusee_rl.controle import mpc as M
from fusee_rl.rl import politique as Pol

ap = argparse.ArgumentParser()
ap.add_argument('--pol', required=True)
ap.add_argument('--batteries', default='N,V,U-etats,U-vent,U-modele,U-capteurs')
ap.add_argument('--n_premiers', type=int, default=4)
ap.add_argument('--n_echecs', type=int, default=2)
args = ap.parse_args()
RAC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(RAC, 'resultats')
os.makedirs(OUT, exist_ok=True)
P, PL, SOURCE = params.charger()
GRAINE_TEST, N_TEST = 20261203, 1000
methodes = {'cascade': lambda: B.Cascade(P), 'lqr': lambda: B.LQR(P), 'guidage': lambda: B.Guidage(P), 'mpc': lambda: M.MPC(P)}
for nom, f in (kv.split('=') for kv in args.pol.split(',')):
    methodes[nom] = (lambda f=f, nom=nom: Pol.Politique(P, Pol.charger(os.path.join(RAC, f)), nom=nom))
CLASSES = ('perte_de_controle', 'ecrase', 'bascule', 'delai', 'hors_cible', 'trop_dur', 'incline_ou_rotation')


def classe(m, i):
    s = Ev.succes(m)
    if s[i]:
        return 'succes'
    xy, vz, vxy, incl, om = Ev.grandeurs_contact(m)
    if m['perte'][i]: return 'perte_de_controle'
    if m['ecrase'][i]: return 'ecrase'
    if m['bascule'][i]: return 'bascule'
    if not m['contact'][i]: return 'delai'
    if xy[i] > Ev.SEUILS['xy']: return 'hors_cible'
    if abs(vz[i]) > Ev.SEUILS['vz'] or vxy[i] > Ev.SEUILS['vxy']: return 'trop_dur'
    return 'incline_ou_rotation'


index = dict(meta=dict(params=SOURCE, graine_test=GRAINE_TEST, frequence_Hz=20, seuils=Ev.SEUILS,
                       unites=dict(t='s', x='m', y='m', z='m', vz='m/s', incl='deg', cardan='deg', gaz='0-1'),
                       methodes=list(methodes), date=time.strftime('%Y-%m-%d %H:%M')), batteries={})
for bat in args.batteries.split(','):
    sc_all = Ev.tirer_scenarios(jax.random.PRNGKey(GRAINE_TEST + Ev.BATTERIES.index(bat)), N_TEST, bat, P, PL)
    idx = list(range(args.n_premiers))
    fm = os.path.join(RAC, 'experiences', 'resultats_d', 'brut', '%s__mpc.npz' % bat)
    if os.path.exists(fm):
        ech = np.where(~Ev.succes(dict(np.load(fm))))[0]
        idx += [int(i) for i in ech if i not in idx][:args.n_echecs]
    idx = np.array(idx)
    sc = jax.tree_util.tree_map(lambda a: a[idx], sc_all)
    eps = []
    for k, i in enumerate(idx):
        p = jax.tree_util.tree_map(lambda a: np.asarray(a[k]), sc['p'])
        eps.append(dict(indice=int(i), depart=dict(pos=np.round(np.asarray(sc['pos'][k]), 3).tolist(),
                                                    vel=np.round(np.asarray(sc['vel'][k]), 3).tolist()),
                        vent_moyen=np.round(np.asarray(sc['vent_moyen'][k]), 2).tolist(),
                        masse_kg=round(float(p['masse']), 4), methodes={}))
    for nom, fab in methodes.items():
        t0 = time.time()
        m, tr = Ev.simuler(fab(), sc, P, PL, trace=True, pas_trace=5)
        for k in range(len(idx)):
            x = tr['x'][k]
            a = tr['a'][k]
            t = 0.05 * (np.arange(len(x)) + 1)
            q = x[:, 6:10]
            incl = np.degrees(np.arccos(np.clip(1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2), -1, 1)))
            fin = len(x)
            if m['contact'][k]:
                fin = min(fin, int((m['t_contact'][k] + 1.0) / 0.05))
            perdu = np.where((incl > 60) | ~np.all(np.isfinite(x), 1))[0]
            if len(perdu):
                fin = min(fin, int(perdu[0]) + 1)
            sl = slice(0, max(fin, 2))
            r3 = lambda v: np.round(np.nan_to_num(v[sl]), 3).tolist()
            xy, vz, vxy, inc, om = Ev.grandeurs_contact(m)
            eps[k]['methodes'][nom] = dict(
                succes=bool(Ev.succes(m)[k]), classe=classe(m, k), t_contact=float(m['t_contact'][k]) if m['contact'][k] else None,
                toucher=dict(xy=round(float(xy[k]), 3), vz=round(float(vz[k]), 3), vxy=round(float(vxy[k]), 3), incl=round(float(inc[k]), 2)) if m['contact'][k] else None,
                t=np.round(t[sl], 2).tolist(), x=r3(x[:, 0]), y=r3(x[:, 1]), z=r3(x[:, 2]), vz=r3(x[:, 5]), incl=r3(incl),
                cardan_x=r3(np.degrees(x[:, 13])), cardan_y=r3(np.degrees(x[:, 14])), gaz_haut=r3(a[:, 2]), gaz_bas=r3(a[:, 3]),
                q=np.round(np.nan_to_num(q[sl]), 4).tolist())
        print('%-10s %-8s %d épisodes (%.0f s)' % (bat, nom, len(idx), time.time() - t0), flush=True)
    f = os.path.join(OUT, 'traces_%s.json' % bat)
    json.dump(dict(batterie=bat, episodes=eps), open(f, 'w'), separators=(',', ':'), ensure_ascii=False)
    index['batteries'][bat] = dict(fichier=os.path.basename(f), indices=idx.tolist(), taille_ko=round(os.path.getsize(f) / 1024))
json.dump(index, open(os.path.join(OUT, 'traces_index.json'), 'w'), indent=1, ensure_ascii=False)
print('écrit', OUT)
