#!/usr/bin/env python3
"""Site — traces précalculées réelles pour la page web interactive.

Trois parties (toutes sur les graines de test de D/E : graine 20261203 + indice de batterie, mêmes épisodes pour
toutes les méthodes) :
  batteries : les 7 batteries (N, V, U-etats, U-vent, U-modele, U-capteurs, U-tout), mêmes épisodes que
              resultats/traces_index.json (U-tout : 4 premiers + 2 succès du MPC s'il y en a), méthodes cascade, LQR,
              guidage ZEM/ZEV, MPC iLQR, politique amortie 48×48, PPO affiné ;
  horizon   : MPC iLQR à N = 10, 20, 30, 40, 60 pas de 40 ms (0,4 → 2,4 s) sur les épisodes de V ;
  grille    : vitesse maximale du cardan (4 valeurs) × vent moyen (4 valeurs) × méthodes (MPC, amortie 48×48, LQR)
              × 3 états initiaux de V. Seul le système simulé change : les contrôleurs gardent leur modèle nominal.

Champs enregistrés (20 Hz) : position, vitesse, inclinaison, angles et vitesses de cardan (état du simulateur),
commandes de gaz, poussée totale (N, recalculée par dynamique.derivee sur l'état enregistré), vent vu.

  XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.2 \
  .venv/bin/python experiences/s_grille_traces.py [--parties batteries,horizon,grille]
Sortie : experiences/resultats_s/{batteries_<bat>.json.gz, horizon.json.gz, grille.json.gz, meta.json}
Durée : ≈ 50 min sur une RTX 5090 partagée (dont MPC N = 60 ≈ 6 min).
"""
import argparse, gzip, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import jax
import jax.numpy as jnp
import numpy as np
from fusee_rl import params
from fusee_rl import dynamique as dy
from fusee_rl import env as E
from fusee_rl.controle import baselines as B
from fusee_rl.controle import evaluation as Ev
from fusee_rl.controle import mpc as M
from fusee_rl.rl import politique as Pol

ap = argparse.ArgumentParser()
ap.add_argument('--parties', default='batteries,horizon,grille')
ap.add_argument('--batteries', default=','.join(Ev.BATTERIES))
ap.add_argument('--vitesses_deg_s', default='45,90,180,364')
ap.add_argument('--vents', default='0,2.5,5,7.5')
ap.add_argument('--n_grille', type=int, default=3)
args = ap.parse_args()
RAC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(RAC, 'experiences', 'resultats_s')
os.makedirs(OUT, exist_ok=True)
E_ = os.path.join(RAC, 'experiences', 'resultats_e')
P, PL, SOURCE = params.charger()
GRAINE_TEST, N_TEST = 20261203, 1000
POL = dict(amortie48=os.path.join(E_, 'amortie48', 'politique.npz'), ppo=os.path.join(E_, 'ppo_affine', 'politique_dernier.npz'))
METHODES = {'cascade': lambda: B.Cascade(P), 'lqr': lambda: B.LQR(P), 'guidage': lambda: B.Guidage(P), 'mpc': lambda: M.MPC(P)}
for nom, f in POL.items():
    METHODES[nom] = (lambda f=f, nom=nom: Pol.Politique(P, Pol.charger(f), nom=nom))
CLASSES = ('perte_de_controle', 'ecrase', 'bascule', 'delai', 'hors_cible', 'trop_dur', 'incline_ou_rotation')


def classe(m, i):
    if Ev.succes(m)[i]:
        return 'succes'
    xy, vz, vxy, incl, om = Ev.grandeurs_contact(m)
    if m['perte'][i]: return 'perte_de_controle'
    if m['ecrase'][i]: return 'ecrase'
    if m['bascule'][i]: return 'bascule'
    if not m['contact'][i]: return 'delai'
    if xy[i] > Ev.SEUILS['xy']: return 'hors_cible'
    if abs(vz[i]) > Ev.SEUILS['vz'] or vxy[i] > Ev.SEUILS['vxy']: return 'trop_dur'
    return 'incline_ou_rotation'


_poussee = jax.jit(jax.vmap(lambda x, a, v, p: jnp.sum(dy.derivee(x, E.action_vers_commande(a, p), v, p, aux=True)[1]['T']),
                            in_axes=(0, 0, 0, None)))


def extraire(m, tr, sc, k):
    """Trace de l'épisode k (20 Hz), coupée 1 s après le contact ou à la perte de contrôle."""
    x, a, vent = tr['x'][k], tr['a'][k], tr['vent'][k]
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
    p = jax.tree_util.tree_map(lambda v: jnp.asarray(v[k]), sc['p'])
    xs = np.nan_to_num(x[sl])
    T = np.asarray(_poussee(jnp.asarray(xs), jnp.asarray(np.nan_to_num(a[sl])), jnp.asarray(np.nan_to_num(vent[sl])), p))
    r = lambda v, d=3: np.round(np.nan_to_num(np.asarray(v)), d).tolist()
    xy, vz, vxy, inc, om = Ev.grandeurs_contact(m)
    return dict(succes=bool(Ev.succes(m)[k]), classe=classe(m, k),
                t_contact=float(m['t_contact'][k]) if m['contact'][k] else None,
                toucher=dict(x=round(float(m['x_contact'][k][0]), 3), y=round(float(m['x_contact'][k][1]), 3),
                             xy=round(float(xy[k]), 3), vz=round(float(vz[k]), 3), vxy=round(float(vxy[k]), 3),
                             incl=round(float(inc[k]), 2)) if m['contact'][k] else None,
                t=r(t[sl], 2), x=r(xs[:, 0]), y=r(xs[:, 1]), z=r(xs[:, 2]), vx=r(xs[:, 3]), vy=r(xs[:, 4]), vz=r(xs[:, 5]),
                incl=r(incl[sl], 2), cardan_x=r(np.degrees(xs[:, 13]), 2), cardan_y=r(np.degrees(xs[:, 14]), 2),
                vcardan_x=r(np.degrees(xs[:, 15]), 1), vcardan_y=r(np.degrees(xs[:, 16]), 1),
                gaz_haut=r(a[sl, 2]), gaz_bas=r(a[sl, 3]), poussee=r(T, 2), vent_x=r(vent[sl, 0], 2), vent_y=r(vent[sl, 1], 2))


def tirer(bat):
    return Ev.tirer_scenarios(jax.random.PRNGKey(GRAINE_TEST + Ev.BATTERIES.index(bat)), N_TEST, bat, P, PL)


def sous(sc, idx):
    return jax.tree_util.tree_map(lambda v: v[np.asarray(idx)], sc)


def info_ep(sc, k, i):
    return dict(indice=int(i), depart=dict(pos=np.round(np.asarray(sc['pos'][k]), 3).tolist(), vel=np.round(np.asarray(sc['vel'][k]), 3).tolist()),
                vent_moyen=np.round(np.asarray(sc['vent_moyen'][k]), 2).tolist(), masse_kg=round(float(sc['p']['masse'][k]), 4))


def ecrire(nom, obj):
    f = os.path.join(OUT, nom + '.gz')
    with gzip.open(f, 'wt', encoding='utf-8', compresslevel=9) as fh:
        json.dump(obj, fh, separators=(',', ':'), ensure_ascii=False)
    print('écrit %s (%.0f ko)' % (f, os.path.getsize(f) / 1024), flush=True)


meta = dict(params=SOURCE, graine_test=GRAINE_TEST, frequence_Hz=20, seuils=Ev.SEUILS, politiques={k: os.path.relpath(v, RAC) for k, v in POL.items()}, date=time.strftime('%Y-%m-%d %H:%M'),
            servo_vitesse_max_nominale_deg_s=float(np.degrees(P['servo_vitesse_max'])),
            cardan_butee_deg=float(np.degrees(P['cardan_butee'])), cardan_course_cmd_deg=float(np.degrees(P['cardan_course_cmd'])))
fmeta = os.path.join(OUT, 'meta.json')
if os.path.exists(fmeta):
    meta = dict(json.load(open(fmeta)), **meta)
parties = args.parties.split(',')
idx_index = json.load(open(os.path.join(RAC, 'resultats', 'traces_index.json')))['batteries']

if 'batteries' in parties:
    for bat in args.batteries.split(','):
        sc_all = tirer(bat)
        if bat in idx_index:
            idx = list(idx_index[bat]['indices'])
        else:   # U-tout : 4 premiers + 2 succès du MPC (presque tout échoue)
            idx = list(range(4))
            fm = os.path.join(RAC, 'experiences', 'resultats_d', 'brut', '%s__mpc.npz' % bat)
            if os.path.exists(fm):
                ok = np.where(Ev.succes(dict(np.load(fm))))[0]
                idx += [int(i) for i in ok if i not in idx][:2]
        sc = sous(sc_all, idx)
        eps = [dict(info_ep(sc, k, i), methodes={}) for k, i in enumerate(idx)]
        for nom, fab in METHODES.items():
            t0 = time.time()
            m, tr = Ev.simuler(fab(), sc, P, PL, trace=True, pas_trace=5)
            for k in range(len(idx)):
                eps[k]['methodes'][nom] = extraire(m, tr, sc, k)
            print('%-10s %-9s %d épisodes, %d succès (%.0f s)' % (bat, nom, len(idx), int(Ev.succes(m).sum()), time.time() - t0), flush=True)
        ecrire('batteries_%s.json' % bat, dict(batterie=bat, episodes=eps))

if 'horizon' in parties:
    idx = list(idx_index['V']['indices'])
    sc = sous(tirer('V'), idx)
    eps = [dict(info_ep(sc, k, i), horizons={}) for k, i in enumerate(idx)]
    for N in (10, 20, 30, 40, 60):
        t0 = time.time()
        m, tr = Ev.simuler(M.MPC(P, N=N), sc, P, PL, trace=True, pas_trace=5)
        for k in range(len(idx)):
            eps[k]['horizons'][str(N)] = extraire(m, tr, sc, k)
        print('horizon N=%d : %d/%d succès (%.0f s)' % (N, int(Ev.succes(m).sum()), len(idx), time.time() - t0), flush=True)
    ecrire('horizon.json', dict(batterie='V', pas_s=0.04, episodes=eps))

if 'grille' in parties:
    vits = [float(v) for v in args.vitesses_deg_s.split(',')]
    vents = [float(v) for v in args.vents.split(',')]
    base = sous(tirer('V'), list(range(args.n_grille)))
    combos = [(iv, iw, ke) for iv in range(len(vits)) for iw in range(len(vents)) for ke in range(args.n_grille)]
    sc = sous(base, [c[2] for c in combos])
    vmax = jnp.radians(jnp.array([vits[c[0]] for c in combos]))
    vm = jnp.array([vents[c[1]] for c in combos])
    dirv = jnp.arctan2(base['vent_moyen'][:, 1], base['vent_moyen'][:, 0])[np.array([c[2] for c in combos])]
    p = dict(sc['p'])
    p['servo_vitesse_max'] = vmax.astype(p['servo_vitesse_max'].dtype)
    p['vent_sigma'] = (0.15 * vm).astype(p['vent_sigma'].dtype)
    sc = dict(sc, p=p, vent_moyen=jnp.stack([vm * jnp.cos(dirv), vm * jnp.sin(dirv), 0.0 * vm], 1).astype(sc['vent_moyen'].dtype))
    res = {}
    for nom in ('mpc', 'amortie48', 'lqr'):
        t0 = time.time()
        m, tr = Ev.simuler(METHODES[nom](), sc, P, PL, trace=True, pas_trace=5)
        res[nom] = [extraire(m, tr, sc, k) for k in range(len(combos))]
        print('grille %-9s %d/%d succès (%.0f s)' % (nom, int(Ev.succes(m).sum()), len(combos), time.time() - t0), flush=True)
    cases = []
    for k, (iv, iw, ke) in enumerate(combos):
        cases.append(dict(vitesse_deg_s=vits[iv], vent_m_s=vents[iw], episode=ke, depart=info_ep(sc, k, ke)['depart'],
                          direction_vent_deg=round(float(np.degrees(dirv[k])), 1), methodes={n: res[n][k] for n in res}))
    ecrire('grille.json', dict(batterie_de_base='V', vitesses_deg_s=vits, vents_m_s=vents, n_episodes=args.n_grille,
                               note='système simulé modifié (servo_vitesse_max, vent moyen, vent_sigma = 0,15 × vent) ; contrôleurs nominaux',
                               cases=cases))

json.dump(meta, open(fmeta, 'w'), indent=1, ensure_ascii=False)
print('fini', time.strftime('%H:%M'))
