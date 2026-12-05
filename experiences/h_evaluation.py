#!/usr/bin/env python3
"""Volet étage — évaluation finale de l'étage sur les 7 batteries figées (fusee_rl/etage/batteries.py), N = 1 000
épisodes appariés, graine de test 20261303 (tirage et bruit de mesure). Aucun réglage ici.

  .venv/bin/python experiences/h_evaluation.py --methodes expert_v1,expert_v2,amortie_E,convexe,... [--batteries vu,U-vent]
Sorties : experiences/resultats_h/brut/<batterie>__<méthode>.npz, experiences/resultats_h/evaluation.json
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fusee_rl.etage import convexe as Cx

RAC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(RAC, 'experiences', 'resultats_h')
BRUT = os.path.join(OUT, 'brut')
POLITIQUES = dict(amortie_E=os.path.join(RAC, 'experiences', 'resultats_e', 'etage', 'politique.npz'),
                  amortie_elargie_nominal=os.path.join(OUT, 'dagger_nominal', 'politique.npz'),
                  amortie_elargie_privilegie=os.path.join(OUT, 'dagger_privilegie', 'politique.npz'),
                  amortie_elargie_nominal_v3=os.path.join(OUT, 'dagger_nominal_v3', 'politique.npz'),
                  amortie_elargie_privilegie_v3=os.path.join(OUT, 'dagger_privilegie_v3', 'politique.npz'))


def fabrique(nom, p):
    import json as js
    from fusee_rl.etage import guidage as Gd, politique as PE, cascade as Ca
    from fusee_rl.rl import politique as Pol
    import jax.numpy as jnp
    if nom == 'expert_v1':
        return Gd.GuidageEtage(p)
    if nom == 'expert_v2':
        return Gd.GuidageEtage(p, h_courbe=300.0)
    if nom == 'expert_v3':
        from fusee_rl.etage import dagger_h as Dh
        return Gd.GuidageEtage(p, **Dh.kw_expert_v3(js.load(open(os.path.join(OUT, 'cmaes_expert_E.json')))['retenu']['theta']))
    if nom == 'convexe':
        return Cx.GuidageConvexe(p)
    if nom.startswith('cascade_'):
        th = js.load(open(os.path.join(OUT, 'cmaes_cascade_%s.json' % nom.split('_', 1)[1])))['retenu']['theta']
        return Ca.CascadeEtage(p, jnp.asarray(th, jnp.float32))
    if nom in POLITIQUES:
        return PE.PolitiqueEtage(p, Pol.charger(POLITIQUES[nom]))
    raise ValueError(nom)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--methodes', required=True)
    ap.add_argument('--batteries', default=None)
    ap.add_argument('--n', type=int, default=1000)
    ap.add_argument('--refaire', action='store_true')
    ap.add_argument('--lot', type=int, default=1000)
    args = ap.parse_args()
    meth = args.methodes.split(',')
    if 'convexe' in meth:
        Cx.demarrer_pool()                     # avant tout calcul JAX (fork)
    import jax
    import numpy as np
    from fusee_rl.etage import modele as Mo, evaluation as Ev, batteries as Bt, simulation_h as Sh
    os.makedirs(BRUT, exist_ok=True)
    p = Mo.charger()
    bats = args.batteries.split(',') if args.batteries else list(Bt.BATTERIES_H)
    fj = os.path.join(OUT, 'evaluation.json')
    for nom in meth:
        ctrl = fabrique(nom, p)
        fab = lambda ex, q, v, r, c=ctrl: c
        for bat in bats:
            f = os.path.join(BRUT, '%s__%s.npz' % (bat, nom))
            if os.path.exists(f) and not args.refaire:
                print('déjà fait :', f)
                continue
            t0 = time.time()
            sc = Bt.tirer(jax.random.PRNGKey(Bt.GRAINE_TEST_H), args.n, bat, p)
            m = Sh.simuler_par_lots(fab, sc, p, lot=args.lot, graine=Bt.GRAINE_TEST_H)
            np.savez_compressed(f, **m)
            r = Ev.resumer(m)
            r['duree_calcul_s'] = time.time() - t0
            res = json.load(open(fj)) if os.path.exists(fj) else dict(resultats={})
            res['meta'] = dict(graine_test=Bt.GRAINE_TEST_H, n=args.n, seuils=Mo.SEUILS, batteries='fusee_rl/etage/batteries.py',
                               date=time.strftime('%Y-%m-%d %H:%M'))
            res['resultats']['%s__%s' % (bat, nom)] = r
            json.dump(res, open(fj, 'w'), indent=1, ensure_ascii=False, default=float)
            print('%-10s %-28s succès %5.1f %% [%4.1f-%4.1f]  ergols %.0f kg  |x| %.2f m  (%.0f s)  %s' % (
                bat, nom, 100 * r['succes'][0], 100 * r['succes'][1], 100 * r['succes'][2], r['ergols_kg'][0],
                r['x_abs_moy'][0], r['duree_calcul_s'], {k: round(v, 3) for k, v in r['classes_echec'].items() if v}), flush=True)
    if 'convexe' in meth:
        Cx.fermer_pool()


if __name__ == '__main__':
    main()
