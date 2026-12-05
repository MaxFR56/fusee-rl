#!/usr/bin/env python3
"""Volet étage — cascade PID de l'étage réglée par CMA-ES (comme le volet borne a posteriori).

Réglage sur la distribution --dist (vu ou E), graines 8500 + génération (nouveaux tirages à chaque génération) ;
sélection finale sur la validation de la MÊME distribution (7777 pour vu, 7878 pour E), parmi : moyenne finale de
CMA-ES et meilleur individu de chacune des 10 dernières générations. Aucune batterie de test n'est tirée ici.
Sortie : experiences/resultats_h/cmaes_cascade_<dist>.json
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import jax, jax.numpy as jnp, numpy as np
from fusee_rl.controle.reglage import CMAES
from fusee_rl.etage import modele as Mo, evaluation as Ev, batteries as Bt, simulation_h as Sh, cascade as Ca

ap = argparse.ArgumentParser()
ap.add_argument('--dist', default='vu', choices=['vu', 'E'])
ap.add_argument('--gen', type=int, default=40)
ap.add_argument('--pop', type=int, default=16)
ap.add_argument('--n_train', type=int, default=256)
ap.add_argument('--n_val', type=int, default=500)
ap.add_argument('--sigma0', type=float, default=0.5)
args = ap.parse_args()
RAC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(RAC, 'experiences', 'resultats_h')
os.makedirs(OUT, exist_ok=True)
p = Mo.charger()
fab = lambda ex, q, v, r: Ca.CascadeEtage(p, ex)
lth0 = np.log(Ca.THETA0)


def evaluer(X, sc, graine):
    """X : (P, 12) log-paramètres ; renvoie (P,) score moyen, (P,) taux de succès."""
    P, n = X.shape[0], sc[0].shape[0]
    th = jnp.asarray(np.exp(X), jnp.float32)
    ext = jnp.repeat(th, n, axis=0)
    scp = jax.tree_util.tree_map(lambda a: jnp.tile(a, (P,) + (1,) * (a.ndim - 1)), sc)
    m = Sh.simuler_par_lots(fab, scp, p, lot=4096, extra=ext, graine=graine)
    J, s = Ca.score_episodes(m)
    return J.reshape(P, n).mean(1), s.reshape(P, n).mean(1)


es = CMAES(np.zeros(len(lth0)), args.sigma0, popsize=args.pop, graine=1)
journal = dict(args=vars(args), noms=Ca.NOMS, theta0=Ca.THETA0.tolist(), generations=[])
candidats = []
t0 = time.time()
for g in range(args.gen):
    sc = Bt.tirer(jax.random.PRNGKey(Bt.GRAINE_REGLAGE + g), args.n_train, args.dist, p)
    X = es.demander()
    f, s = evaluer(lth0 + X, sc, Bt.GRAINE_REGLAGE + g)
    es.dire(X, f)
    i = int(np.argmin(f))
    if g >= args.gen - 10:
        candidats.append(('meilleur_gen%d' % g, lth0 + X[i]))
    journal['generations'].append(dict(g=g, score_min=float(f[i]), succes_meilleur=float(s[i]), succes_moyen=float(s.mean()),
                                       sigma=float(es.sigma)))
    print('gen %2d  score min %.2f  succès meilleur %.1f %%  moyen %.1f %%  σ %.3f  (%.0f s)' % (
        g, f[i], 100 * s[i], 100 * s.mean(), es.sigma, time.time() - t0), flush=True)
candidats.append(('moyenne_finale', lth0 + es.m))
GV = Bt.GRAINE_VAL_VU if args.dist == 'vu' else Bt.GRAINE_VAL_E
scv = Bt.tirer(jax.random.PRNGKey(GV), args.n_val, args.dist, p)
X = np.stack([c[1] for c in candidats])
fv, sv = evaluer(X, scv, GV)
k = int(np.argmin(fv))
journal['validation'] = [dict(nom=c[0], score=float(a), succes=float(b), theta=np.exp(c[1]).tolist()) for c, a, b in zip(candidats, fv, sv)]
journal['retenu'] = dict(nom=candidats[k][0], theta=np.exp(X[k]).tolist(), score_val=float(fv[k]), succes_val=float(sv[k]),
                         graine_val=GV, theta_noms=dict(zip(Ca.NOMS, np.exp(X[k]).round(4).tolist())))
journal['duree_s'] = time.time() - t0
print('retenu :', journal['retenu']['nom'], 'validation %s : %.1f %%' % (args.dist, 100 * sv[k]), journal['retenu']['theta_noms'])
json.dump(journal, open(os.path.join(OUT, 'cmaes_cascade_%s.json' % args.dist), 'w'), indent=1, ensure_ascii=False)
