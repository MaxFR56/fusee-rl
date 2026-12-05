#!/usr/bin/env python3
"""Volet étage — expert v3 : paramètres de la phase terminale et de l'attitude de l'expert v2 réglés par CMA-ES sur la
distribution d'entraînement élargie E (graines 8500 + 1000 + génération), sélection sur la validation E (7878).
Le guidage iLQR n'est pas touché. Aucune batterie de test n'est tirée ici (protocole docs/etage.md §1.2).
Sortie : experiences/resultats_h/cmaes_expert_E.json
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import jax, jax.numpy as jnp, numpy as np
from fusee_rl.controle.reglage import CMAES
from fusee_rl.etage import modele as Mo, guidage as Gd, evaluation as Ev, batteries as Bt, simulation_h as Sh, cascade as Ca

ap = argparse.ArgumentParser()
ap.add_argument('--gen', type=int, default=24)
ap.add_argument('--pop', type=int, default=10)
ap.add_argument('--n_train', type=int, default=128)
ap.add_argument('--n_val', type=int, default=500)
args = ap.parse_args()
RAC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(RAC, 'experiences', 'resultats_h')
p = Mo.charger()
NOMS = ('a_frein', 'h_term', 'k_term_x', 'k_term_v', 'phi_haut', 'phi_bas', 'h_vert', 'kp_att', 'kd_att', 'marge_T')
TH0 = np.array([5.0, 40.0, 0.1, 0.5, 6.0, 2.5, 3.0, 1.0, 1.6, 0.85])     # = expert v2


def expert_theta(th):
    return Gd.GuidageEtage(p, h_courbe=300.0, a_frein=th[0], h_term=th[1], k_term=(th[2], th[3]), phi_haut=th[4],
                           phi_bas=th[5], h_vert=th[6], att=(th[7], th[8]), marge_T=jnp.minimum(th[9], 0.98))


fab = lambda ex, q, v, r: expert_theta(ex)


def evaluer(X, sc, graine):
    P, n = X.shape[0], sc[0].shape[0]
    th = jnp.asarray(np.exp(X), jnp.float32)
    ext = jnp.repeat(th, n, axis=0)
    scp = jax.tree_util.tree_map(lambda a: jnp.tile(a, (P,) + (1,) * (a.ndim - 1)), sc)
    m = Sh.simuler_par_lots(fab, scp, p, lot=1280, extra=ext, graine=graine)
    J, s = Ca.score_episodes(m)
    return J.reshape(P, n).mean(1), s.reshape(P, n).mean(1)


es = CMAES(np.zeros(len(TH0)), 0.3, popsize=args.pop, graine=2)
journal = dict(args=vars(args), noms=NOMS, theta0=TH0.tolist(), generations=[])
cand = [('expert_v2', np.log(TH0))]
t0 = time.time()
for g in range(args.gen):
    sc = Bt.tirer(jax.random.PRNGKey(Bt.GRAINE_REGLAGE + 1000 + g), args.n_train, 'E', p)
    X = es.demander()
    f, s = evaluer(np.log(TH0) + X, sc, Bt.GRAINE_REGLAGE + 1000 + g)
    es.dire(X, f)
    i = int(np.argmin(f))
    if g >= args.gen - 6:
        cand.append(('meilleur_gen%d' % g, np.log(TH0) + X[i]))
    journal['generations'].append(dict(g=g, score_min=float(f[i]), succes_meilleur=float(s[i]), succes_moyen=float(s.mean()), sigma=float(es.sigma)))
    print('gen %2d  score min %.2f  succès meilleur %.1f %%  moyen %.1f %%  σ %.3f  (%.0f s)' % (g, f[i], 100 * s[i], 100 * s.mean(), es.sigma, time.time() - t0), flush=True)
    json.dump(journal, open(os.path.join(OUT, 'cmaes_expert_E.json'), 'w'), indent=1, ensure_ascii=False)
cand.append(('moyenne_finale', np.log(TH0) + es.m))
scv = Bt.tirer(jax.random.PRNGKey(Bt.GRAINE_VAL_E), args.n_val, 'E', p)
X = np.stack([c[1] for c in cand])
fv, sv = [], []
for x in X:                                   # un candidat à la fois (mémoire)
    a, b = evaluer(x[None], scv, Bt.GRAINE_VAL_E)
    fv.append(a[0]); sv.append(b[0])
fv, sv = np.array(fv), np.array(sv)
k = int(np.argmin(fv))
journal['validation'] = [dict(nom=c[0], score=float(a), succes=float(b), theta=np.exp(c[1]).tolist()) for c, a, b in zip(cand, fv, sv)]
journal['retenu'] = dict(nom=cand[k][0], theta=np.exp(X[k]).tolist(), score_val=float(fv[k]), succes_val=float(sv[k]),
                         theta_noms=dict(zip(NOMS, np.exp(X[k]).round(4).tolist())))
journal['duree_s'] = time.time() - t0
print('retenu :', journal['retenu']['nom'], 'validation E : %.1f %%' % (100 * sv[k]), journal['retenu']['theta_noms'])
json.dump(journal, open(os.path.join(OUT, 'cmaes_expert_E.json'), 'w'), indent=1, ensure_ascii=False)
