#!/usr/bin/env python3
"""Volet étage — oracle de faisabilité de l'étage sur les 7 batteries de test (protocole docs/etage.md §1.3).

Par épisode : FAISABLE si au moins un contrôleur à connaissance parfaite (paramètres vrais, état vrai sans bruit,
perturbation exacte pour l'expert) réussit dans le simulateur vrai ; IMPOSSIBLE si la borne de freinage vertical
optimiste arrive au sol à |v_z| > 2 m/s ; sinon INDÉTERMINÉ. Les oracles ne servent qu'à classer les épisodes ;
ils ne sont pas des contrôleurs réalisables et ne sont réglés sur rien.
Oracles essayés dans l'ordre (chacun seulement sur les épisodes encore non prouvés) :
  1. expert v2 privilégié ; 2-4. variantes du même (freinage terminal 4 et 6 m/s², marge de poussée 0,95) ;
  5-6. cascades réglées par CMA-ES (vu, E) avec paramètres et état vrais.
Sorties : experiences/resultats_h/oracle/<batterie>.npz (faisable, impossible, oracle_ok (n, k)), oracle.json
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import jax, jax.numpy as jnp, numpy as np
from fusee_rl.etage import modele as Mo, evaluation as Ev, batteries as Bt, simulation_h as Sh, oracle as Or, cascade as Ca

RAC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(RAC, 'experiences', 'resultats_h')
os.makedirs(os.path.join(OUT, 'oracle'), exist_ok=True)
ap = argparse.ArgumentParser()
ap.add_argument('--batteries', default=None)
ap.add_argument('--n', type=int, default=1000)
ap.add_argument('--lot', type=int, default=500)
args = ap.parse_args()
p = Mo.charger()


class CascadePriv:
    def __init__(self, q, theta):
        self.kT = q.get('k_T', 1.0)
        self.c = Ca.CascadeEtage(Or.params_vrais(q), theta)
        self.n_lent, self.dt_ctrl = 1, self.c.dt_ctrl

    def init(self, s):
        return self.c.init(s.at[7].set(self.kT * s[7]))

    def lent(self, e, s):
        return e

    def rapide(self, e, s):
        return self.c.rapide(e, s.at[7].set(self.kT * s[7]))


def theta(dist):
    return jnp.asarray(json.load(open(os.path.join(OUT, 'cmaes_cascade_%s.json' % dist)))['retenu']['theta'], jnp.float32)


ORACLES = [('expert_v2_priv', lambda ex, q, v, r: Or.ExpertPrivilegie(q, v, r, p, h_courbe=300.0)),
           ('expert_v2_priv_frein4', lambda ex, q, v, r: Or.ExpertPrivilegie(q, v, r, p, h_courbe=300.0, a_frein=4.0)),
           ('expert_v2_priv_frein6', lambda ex, q, v, r: Or.ExpertPrivilegie(q, v, r, p, h_courbe=300.0, a_frein=6.0)),
           ('expert_v2_priv_marge95', lambda ex, q, v, r: Or.ExpertPrivilegie(q, v, r, p, h_courbe=300.0, marge_T=0.95))]
for d in ('vu', 'E'):
    if os.path.exists(os.path.join(OUT, 'cmaes_cascade_%s.json' % d)):
        th = theta(d)
        ORACLES.append(('cascade_%s_priv' % d, lambda ex, q, v, r, th=th: CascadePriv(q, th)))

bats = args.batteries.split(',') if args.batteries else list(Bt.BATTERIES_H)
fj = os.path.join(OUT, 'oracle.json')
res = json.load(open(fj)) if os.path.exists(fj) else {}
for bat in bats:
    t0 = time.time()
    sc = Bt.tirer(jax.random.PRNGKey(Bt.GRAINE_TEST_H), args.n, bat, p)
    imp, vsol, hstop = Or.certificats_impossibilite(sc)
    faisable = np.zeros(args.n, bool)
    ok = np.zeros((args.n, len(ORACLES)), bool)
    for k, (nom, fab) in enumerate(ORACLES):
        idx = np.where(~faisable & ~imp)[0]
        if len(idx) == 0:
            break
        scs = jax.tree_util.tree_map(lambda a: a[idx], sc)
        m = Sh.simuler_par_lots(fab, scs, p, lot=args.lot, bruit=False, graine=Bt.GRAINE_TEST_H)
        s = Ev.succes(m)
        ok[idx, k] = s
        faisable[idx[s]] = True
        print('%-10s %-26s +%4d faisables (essayé sur %4d)  total %4d / %d  (%.0f s)' % (
            bat, nom, s.sum(), len(idx), faisable.sum(), args.n, time.time() - t0), flush=True)
    assert not np.any(faisable & imp), 'contradiction : épisode prouvé faisable ET impossible'
    np.savez_compressed(os.path.join(OUT, 'oracle', '%s.npz' % bat), faisable=faisable, impossible=imp, oracle_ok=ok,
                        v_sol_borne=vsol, h_arret_borne=hstop, oracles=np.array([o[0] for o in ORACLES]))
    res[bat] = dict(n=args.n, faisable=int(faisable.sum()), impossible=int(imp.sum()),
                    indetermine=int(args.n - faisable.sum() - imp.sum()),
                    par_oracle={o[0]: int(ok[:, k].sum()) for k, o in enumerate(ORACLES)},
                    h_arret_borne_min_m=float(hstop.min()), duree_s=time.time() - t0)
    json.dump(res, open(fj, 'w'), indent=1, ensure_ascii=False)
    print(bat, res[bat], flush=True)
