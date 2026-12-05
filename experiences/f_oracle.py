#!/usr/bin/env python3
"""Borne a posteriori (perfect foresight) : pour CHAQUE épisode de test (mêmes graines que D/E),
un atterrissage réussi existe-t-il ? Classement : faisable (preuve : une trajectoire réussie rejouée dans le simulateur),
impossible (preuve : relaxation convexe infaisable), indéterminé (ni l'un ni l'autre).

Étapes (reprenables, cache par batterie dans experiences/resultats_f/oracle/<batterie>.npz) :
 0. succès de N'IMPORTE QUELLE méthode déjà évaluée sur le même épisode (D, E, F) = preuve d'existence ;
 1. oracles privilégiés bon marché : cascade (paramètres vrais, état vrai), MPC (paramètres vrais, état vrai,
    perturbation exacte) ;
 2. certificat d'impossibilité (relaxation.py) sur les épisodes non encore prouvés faisables ;
 3. MPPI à modèle exact (oracle.PolMPPIExact) sur ceux qui restent.
Usage : f_oracle.py [batteries] [--etapes 0,1,2,3] [--n 1000]
NB : l'analyse porte sur les graines de TEST (c'est le but : dire si chaque épisode de test est faisable) ; aucun
contrôleur n'est réglé avec ces résultats.
"""
import argparse
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import jax
import numpy as np

from fusee_rl import params
from fusee_rl.controle import evaluation as Ev
from fusee_rl.controle import oracle as O
from fusee_rl.controle import relaxation as Rx

RAC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(RAC, 'experiences', 'resultats_f', 'oracle')
os.makedirs(RES, exist_ok=True)
GRAINE_TEST = 20261203

ap = argparse.ArgumentParser()
ap.add_argument('batteries', nargs='?', default=','.join(Ev.BATTERIES))
ap.add_argument('--etapes', default='0,1,2,3')
ap.add_argument('--n', type=int, default=1000)
ap.add_argument('--lot', type=int, default=96, help='épisodes par lot MPPI')
ap.add_argument('--max_mppi', type=int, default=0, help='si > 0 : MPPI sur un sous-échantillon aléatoire (graine 0) de cette taille')
args = ap.parse_args()
P, PL, _ = params.charger()
etapes = set(int(e) for e in args.etapes.split(','))


def brut_methodes(bat):
    """Succès par épisode de toutes les méthodes déjà évaluées (npz de D, E, F) sur cette batterie."""
    out = {}
    for d in ('resultats_d', 'resultats_e', 'resultats_f'):
        for f in sorted(glob.glob(os.path.join(RAC, 'experiences', d, 'brut', bat + '__*.npz'))):
            nom = os.path.basename(f)[len(bat) + 2:-4]
            if 'oracle' in nom:
                continue
            m = dict(np.load(f))
            if len(m['contact']) == args.n:
                out[d[-1] + ':' + nom] = Ev.succes(m)
    return out


for bat in args.batteries.split(','):
    chemin = os.path.join(RES, bat + '.npz')
    C = dict(np.load(chemin, allow_pickle=True)) if os.path.exists(chemin) else {}
    sc = Ev.tirer_scenarios(jax.random.PRNGKey(GRAINE_TEST + Ev.BATTERIES.index(bat)), args.n, bat, P, PL)
    t0 = time.time()
    if 0 in etapes:
        bm = brut_methodes(bat)
        C['methodes_noms'] = np.array(list(bm.keys()))
        C['methodes_succes'] = np.stack(list(bm.values())) if bm else np.zeros((0, args.n), bool)
        C['f_methodes'] = C['methodes_succes'].any(0) if bm else np.zeros(args.n, bool)
        print(bat, 'étape 0 : %d méthodes, faisables prouvés %d' % (len(bm), C['f_methodes'].sum()), flush=True)
    if 1 in etapes:
        m = O.simuler_pol(O.PolCascadePriv(anticipation=False), sc, P, PL)
        C['f_casc'] = Ev.succes(m)
        m = O.simuler_pol(O.PolMPCPriv(), sc, P, PL, n_lent=4)
        C['f_mpc'] = Ev.succes(m)
        C['mpc_priv_x_contact'] = m['x_contact']
        print(bat, 'étape 1 : cascade priv %d, MPC priv %d (%.0f s)' % (C['f_casc'].sum(), C['f_mpc'].sum(), time.time() - t0),
              flush=True)
    faisable = np.zeros(args.n, bool)
    for k in ('f_methodes', 'f_casc', 'f_mpc', 'f_mppi'):
        if k in C:
            faisable |= C[k]
    if 2 in etapes:
        t1 = time.time()
        b = Rx.preparer(sc, P, PL)
        C['relax_s'] = np.full(args.n, np.nan)
        pb = Rx.Probleme()
        a_faire = np.where(~faisable & np.isnan(C['relax_s']))[0]
        C['vz_min_contact'] = np.array([Rx.certificat_vertical(b, i) for i in range(args.n)])
        imp_v = C['vz_min_contact'] > Ev.SEUILS['vz'] * 1.02
        print(bat, '   certificat vertical : %d impossibles (|v_z| min au contact > 1,02 m/s) ; parmi eux déjà prouvés faisables : %d'
              % (imp_v.sum(), (imp_v & faisable).sum()), flush=True)
        for i in a_faire:
            if imp_v[i]:
                C['relax_s'][i] = np.inf
                continue
            C['relax_s'][i] = Rx.relachement_min(b, i, pb, arret=0.0)
        # revérification fine des épisodes déclarés impossibles (N = 200 nœuds)
        imp = np.where((C['relax_s'] > 0.05) & np.isfinite(C['relax_s']))[0]
        pb2 = Rx.Probleme(N=200)
        for i in imp:
            C['relax_s'][i] = min(C['relax_s'][i], Rx.relachement_min(b, i, pb2, arret=0.05))
        C['impossible_vertical'] = imp_v
        C['impossible'] = (C['relax_s'] > 0.05) | imp_v
        # contrôle de validité du certificat : des épisodes PROUVÉS faisables doivent être faisables pour la relaxation
        rng = np.random.default_rng(0)
        fz = np.where(faisable)[0]
        ctl = rng.choice(fz, min(40, len(fz)), replace=False) if len(fz) else []
        s_ctl = np.array([Rx.relachement_min(b, i, pb, arret=0.0) for i in ctl])
        C['controle_relax_idx'], C['controle_relax_s'] = np.asarray(ctl), s_ctl
        print(bat, '   contrôle : %d épisodes faisables, relâchement max %.3f (doit être ~0)' % (len(ctl), s_ctl.max() if len(ctl) else 0))
        for k in ('Dmax', 'alpha', 'm'):
            C['borne_' + k] = b[k]
        C['borne_Tup_max'] = b['Tup'].max(1)
        print(bat, 'étape 2 : %d épisodes testés, %d impossibles prouvés (%.0f s)' % (len(a_faire), C['impossible'].sum(),
                                                                                      time.time() - t1), flush=True)
    if 3 in etapes:
        t1 = time.time()
        imp = C.get('impossible', np.zeros(args.n, bool))
        C['f_mppi'] = C.get('f_mppi', np.zeros(args.n, bool))
        C['mppi_fait'] = C.get('mppi_fait', np.zeros(args.n, bool))
        a_faire = np.where(~faisable & ~imp & ~C['mppi_fait'])[0]
        if args.max_mppi and len(a_faire) > args.max_mppi:
            a_faire = np.sort(np.random.default_rng(0).choice(a_faire, args.max_mppi, replace=False))
        pol = O.PolMPPIExact()
        for k0 in range(0, len(a_faire), args.lot):
            idx = a_faire[k0:k0 + args.lot]
            # lots de taille fixe (une seule compilation) : on complète en répétant le dernier épisode
            idx_p = np.concatenate([idx, np.full(args.lot - len(idx), idx[-1])])
            sub = jax.tree_util.tree_map(lambda a: a[idx_p], sc)
            m = O.simuler_pol(pol, sub, P, PL, n_lent=pol.n_lent)
            s = Ev.succes(m)[:len(idx)]
            C['f_mppi'][idx] = s
            C['mppi_fait'][idx] = True
            np.savez_compressed(chemin, **C)
            print(bat, '   MPPI lot %d-%d : %d/%d réussis (%.0f s)' % (k0, k0 + len(idx), s.sum(), len(idx), time.time() - t1),
                  flush=True)
    faisable = np.zeros(args.n, bool)
    for k in ('f_methodes', 'f_casc', 'f_mpc', 'f_mppi'):
        if k in C:
            faisable |= C[k]
    C['faisable'] = faisable
    imp = C.get('impossible', np.zeros(args.n, bool)) & ~faisable
    C['impossible'] = imp
    np.savez_compressed(chemin, **C)
    print('%s : faisables %d, impossibles %d, indéterminés %d (%.0f s)' % (bat, faisable.sum(), imp.sum(),
                                                                         args.n - faisable.sum() - imp.sum(), time.time() - t0), flush=True)
