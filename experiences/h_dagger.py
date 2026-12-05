#!/usr/bin/env python3
"""Volet étage — politique amortie de l'étage par DAgger sur la distribution élargie E (protocole : docs/etage.md §1.2).

Collecte : graines 9000 + itération (distribution E) ; sélection : meilleur succès sur la validation E (7878, 500 ép.),
la validation vu (7777) est rapportée sans servir au choix. Aucune batterie de test n'est tirée ici.
  --enseignant nominal | privilegie
Sorties : experiences/resultats_h/dagger_<enseignant>/ (journal.json, politique_it*.npz, politique.npz)
"""
import argparse, json, os, shutil, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import jax, jax.numpy as jnp, numpy as np
from fusee_rl.etage import modele as Mo, evaluation as Ev, batteries as Bt, simulation_h as Sh, politique as PE, dagger_h as Dh
from fusee_rl.rl import amortissement as A, politique as Pol

ap = argparse.ArgumentParser()
ap.add_argument('--enseignant', default='nominal', choices=['nominal', 'privilegie'])
ap.add_argument('--n_ep', type=int, default=2048)
ap.add_argument('--iters', type=int, default=6)
ap.add_argument('--n_val', type=int, default=500)
ap.add_argument('--lot', type=int, default=512)
ap.add_argument('--cache', default='64,64')
ap.add_argument('--expert', default='v2', choices=['v2', 'v3'])
args = ap.parse_args()
RAC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(RAC, 'experiences', 'resultats_h', 'dagger_%s%s' % (args.enseignant, '' if args.expert == 'v2' else '_v3'))
os.makedirs(OUT, exist_ok=True)
p = Mo.charger()
KW = None
if args.expert == 'v3':
    KW = Dh.kw_expert_v3(json.load(open(os.path.join(RAC, 'experiences', 'resultats_h', 'cmaes_expert_E.json')))['retenu']['theta'])


def collecter(fab, bruit, graine, n):
    sc = Bt.tirer(jax.random.PRNGKey(graine), n, 'E', p)
    keys = jax.random.split(jax.random.PRNGKey(graine), n)
    Fs, Ys, S = [], [], []
    for a in range(0, n, args.lot):
        scl = jax.tree_util.tree_map(lambda x: x[a:a + args.lot], sc)
        m, tr = Sh.simuler_gen(fab, scl, p, bruit=bruit, keys=keys[a:a + args.lot], enregistrer=Dh.enregistrer)
        act = tr['actif'].reshape(-1)
        F = tr['f'].reshape(-1, PE.N_ENTREES)[act][::2]
        Y = tr['y'].reshape(-1, PE.N_SORTIES)[act][::2]
        ok = np.all(np.isfinite(F), 1) & np.all(np.isfinite(Y), 1)
        Fs.append(F[ok]); Ys.append(Y[ok]); S.append(Ev.succes(m))
    return np.concatenate(Fs), np.concatenate(Ys), float(np.concatenate(S).mean())


fab_pol = {}


def valider(pp, nom):
    pol = PE.PolitiqueEtage(p, pp)
    fab = lambda ex, q, v, r: pol
    out = {}
    for dist, gv in (('E', Bt.GRAINE_VAL_E), ('vu', Bt.GRAINE_VAL_VU)):
        sc = Bt.tirer(jax.random.PRNGKey(gv), args.n_val, dist, p)
        m, _ = Sh.simuler_gen(fab, sc, p, graine=gv)
        r = Ev.resumer(m)
        out[dist] = r
        print('   %s validation %s (graine %d) : %.1f %% [%.1f-%.1f], ergols %.0f kg, classes %s' % (
            nom, dist, gv, 100 * r['succes'][0], 100 * r['succes'][1], 100 * r['succes'][2], r['ergols_kg'][0],
            {k: round(v, 3) for k, v in r['classes_echec'].items() if v}), flush=True)
    return out


t0 = time.time()
journal = dict(args=vars(args), iterations=[])
Fs, Ys = [], []
for b, bruit_a in enumerate((0.0, 0.1)):
    fab, bruit = Dh.fabrique(p, args.enseignant, bruit_action=bruit_a, graine=b, kw_expert=KW)
    F, Y, s = collecter(fab, bruit, Bt.GRAINE_DAGGER + 100 * b, args.n_ep // 2)
    print('it 0 enseignant (bruit d action %.1f) : %d échantillons, succès %.1f %% (%.0f s)' % (bruit_a, len(F), 100 * s, time.time() - t0), flush=True)
    journal.setdefault('succes_enseignant_E', []).append(s)
    Fs.append(F); Ys.append(Y)
F, Y = np.concatenate(Fs), np.concatenate(Ys)
mu, sig = A.normalisation(F)
cache = tuple(int(c) for c in args.cache.split(','))
pp = dict(couches=Pol.init_mlp(jax.random.PRNGKey(0), cache, n_in=PE.N_ENTREES, n_out=PE.N_SORTIES), mu=mu, sigma=sig)
pp, _ = A.entrainer(pp, F, Y, epochs=60, lot=2048, poids=(1.0, 1.0), verbeux=False)
r = valider(pp, 'it 0')
Pol.sauver(os.path.join(OUT, 'politique_it0.npz'), pp)
journal['iterations'].append(dict(it=0, n=int(len(F)), validation_E=r['E'], validation_vu=r['vu']))
best = (r['E']['succes'][0], 0)
for it in range(1, args.iters + 1):
    fab, bruit = Dh.fabrique(p, args.enseignant, params=pp, eleve=True, graine=10 + it, kw_expert=KW)
    Fn, Yn, s = collecter(fab, bruit, Bt.GRAINE_DAGGER + it, args.n_ep)
    F, Y = np.concatenate([F, Fn]), np.concatenate([Y, Yn])
    print('it %d : élève %.1f %% sur E (collecte), %d échantillons (%.0f s)' % (it, 100 * s, len(F), time.time() - t0), flush=True)
    pp, _ = A.entrainer(pp, F, Y, epochs=25, lot=2048, lr=5e-4, graine=it, poids=(1.0, 1.0), verbeux=False)
    r = valider(pp, 'it %d' % it)
    Pol.sauver(os.path.join(OUT, 'politique_it%d.npz' % it), pp)
    journal['iterations'].append(dict(it=it, n=int(len(F)), succes_eleve_collecte=s, validation_E=r['E'], validation_vu=r['vu']))
    if r['E']['succes'][0] >= best[0]:
        best = (r['E']['succes'][0], it)
    json.dump(journal, open(os.path.join(OUT, 'journal.json'), 'w'), indent=1, ensure_ascii=False, default=float)
journal['retenue'] = best[1]
journal['regle'] = 'meilleur succès sur la validation E (graine 7878), décidée avant toute évaluation (docs/etage.md §1.2)'
journal['duree_s'] = time.time() - t0
shutil.copy(os.path.join(OUT, 'politique_it%d.npz' % best[1]), os.path.join(OUT, 'politique.npz'))
json.dump(journal, open(os.path.join(OUT, 'journal.json'), 'w'), indent=1, ensure_ascii=False, default=float)
print('retenue : itération %d (validation E %.1f %%), %.0f s' % (best[1], 100 * best[0], time.time() - t0))
