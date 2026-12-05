#!/usr/bin/env python3
"""Volet information — évaluation FINALE (une seule fois, politiques gelées) sur les batteries de test de D/E (graine 20261203 +
indice de la batterie de base, N = 1 000 épisodes appariés) et sur les variantes « +T » (même tirage, télémètre MTF-01
présent avec son bruit réaliste ; « +T5 » : portée 5 m, plein soleil).

Contrôleurs : MPC de D, politiques 48×48 de G (amortie48_g10-12, référence), enrichie_g10-12, robuste_g10-12.
Les résultats déjà calculés par D (MPC) et E/G (amortie48_g*) sur les batteries standard sont relus, pas recalculés.
Statistiques : Wilson 95 % par case ; McNemar exact apparié (par graine contre la même graine de référence, et contre
le MPC) ; McNemar sur les 3 graines regroupées (3 000 paires, indicatif : contre le MPC, les 1 000 issues du MPC
sont répétées 3 fois, ce qui surestime la significativité ; se fier aux p par graine).

Sorties : experiences/resultats_i/evaluation.json, brut/<batterie>__<nom>.npz, tableau.md
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import jax
import numpy as np

from fusee_rl import params
from fusee_rl.controle import evaluation as Ev
from fusee_rl.controle import mpc as M
from fusee_rl.rl import information as I
from fusee_rl.rl import politique as Pol

RAC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(RAC, 'experiences', 'resultats_i')
BRUT = os.path.join(RES, 'brut')
os.makedirs(BRUT, exist_ok=True)
BRUT_D = os.path.join(RAC, 'experiences', 'resultats_d', 'brut')
BRUT_E = os.path.join(RAC, 'experiences', 'resultats_e', 'brut')
GRAINE_TEST = 20261203
N = 1000
P, PL, SOURCE = params.charger()

GRAINES = (10, 11, 12)
STD = list(Ev.BATTERIES)
INFO = ['V+T', 'U-capteurs+T', 'U-tout+T', 'U-capteurs+T5']
FAMILLES = dict(
    amortie48=dict(enrichi=False, chemin='experiences/resultats_e/amortie48_g%d/politique.npz'),
    enrichie=dict(enrichi=True, chemin='experiences/resultats_i/enrichie_g%d/politique.npz'),
    robuste=dict(enrichi=False, chemin='experiences/resultats_i/robuste_g%d/politique.npz'),
)
# quelles batteries pour quels contrôleurs
PLAN = dict(mpc=STD + INFO, amortie48=STD + INFO, enrichie=STD + INFO, robuste=STD)


def fichier(bat, nom):
    return os.path.join(BRUT, '%s__%s.npz' % (bat, nom))


def existant(bat, nom):
    """Résultat déjà calculé (volet information, sinon D pour le MPC, E/G pour amortie48_g*)."""
    for f in (fichier(bat, nom), os.path.join(BRUT_D, '%s__%s.npz' % (bat, nom)),
              os.path.join(BRUT_E, '%s__%s.npz' % (bat, nom))):
        if os.path.exists(f):
            return dict(np.load(f)), f
    return None, None


def evaluer(bat, nom, ctrl):
    m, src = existant(bat, nom)
    if m is not None:
        return m, os.path.relpath(src, RAC)
    sc = I.scenarios(jax.random.PRNGKey(GRAINE_TEST + I.indice_batterie(bat)), N, bat, P, PL)
    t0 = time.time()
    m, _ = I.simuler(ctrl(), sc, P, PL)
    np.savez_compressed(fichier(bat, nom), **m)
    print('%-15s %-15s succès %5.1f %% (%.0f s)' % (bat, nom, 100 * Ev.succes(m).mean(), time.time() - t0), flush=True)
    return m, os.path.relpath(fichier(bat, nom), RAC)


def main():
    succ = {}      # (bat, nom) -> bool array
    sortie = dict(meta=dict(params=SOURCE, n=N, graine_test=GRAINE_TEST, date=time.strftime('%Y-%m-%d %H:%M'),
                            gpu=str(jax.devices()[0]), mtf01=I.MTF01), resultats={}, mcnemar={})
    for bat in PLAN['mpc']:
        m, src = evaluer(bat, 'mpc', lambda: M.MPC(P))
        succ[(bat, 'mpc')] = Ev.succes(m)
        r = Ev.resumer(m)
        sortie['resultats']['%s__mpc' % bat] = dict(succes=r['succes'], source=src, classes_echec=r['classes_echec'])
    for fam, d in FAMILLES.items():
        for g in GRAINES:
            nom = '%s_g%d' % (fam, g)
            chemin = d['chemin'] % g
            if not os.path.exists(os.path.join(RAC, chemin)):
                print('absent :', chemin)
                continue
            pp = Pol.charger(os.path.join(RAC, chemin))
            for bat in PLAN[fam]:
                m, src = evaluer(bat, nom, lambda: I.politique(P, pp, d['enrichi'], nom=nom))
                succ[(bat, nom)] = Ev.succes(m)
                r = Ev.resumer(m)
                sortie['resultats']['%s__%s' % (bat, nom)] = dict(succes=r['succes'], source=src,
                                                                  classes_echec=r['classes_echec'],
                                                                  violations=r['violations']['au_moins_une'])
        json.dump(sortie, open(os.path.join(RES, 'evaluation.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    # McNemar
    for (bat, nom), s in list(succ.items()):
        if nom == 'mpc':
            continue
        fam, g = nom.rsplit('_g', 1)
        refs = ['mpc'] + (['amortie48_g' + g] if fam != 'amortie48' else [])
        for ref in refs:
            if (bat, ref) in succ:
                b, c, p = Ev.mcnemar(s, succ[(bat, ref)])
                sortie['mcnemar']['%s__%s_vs_%s' % (bat, nom, ref)] = dict(politique_seule=b, reference_seule=c, p=p)
    # agrégats sur 3 graines
    agr = {}
    for fam in FAMILLES:
        for bat in PLAN[fam]:
            ss = [succ[(bat, '%s_g%d' % (fam, g))] for g in GRAINES if (bat, '%s_g%d' % (fam, g)) in succ]
            if len(ss) < len(GRAINES):
                continue
            taux = [100 * s.mean() for s in ss]
            e = dict(moyenne=float(np.mean(taux)), ecart_type=float(np.std(taux, ddof=1)), graines=taux,
                     wilson_regroupe=Ev.wilson(int(sum(s.sum() for s in ss)), N * len(ss)))
            for ref in ('mpc', 'amortie48'):
                if ref == fam:
                    continue
                if ref == 'mpc':
                    rr = [succ.get((bat, 'mpc'))] * len(ss)
                else:
                    rr = [succ.get((bat, 'amortie48_g%d' % g)) for g in GRAINES]
                if any(r is None for r in rr):
                    continue
                b, c, p = Ev.mcnemar(np.concatenate(ss), np.concatenate(rr))
                e['mcnemar_regroupe_vs_' + ref] = dict(politique_seule=b, reference_seule=c, p=p)
            agr['%s__%s' % (bat, fam)] = e
    sortie['agregats'] = agr
    # gain d'information : même contrôleur, même tirage, avec ou sans télémètre (paires appariées)
    gain = {}
    for nom in sorted({n for (_, n) in succ}):
        for b0, b1 in (('U-capteurs', 'U-capteurs+T'), ('U-capteurs', 'U-capteurs+T5'), ('U-tout', 'U-tout+T'),
                       ('V', 'V+T')):
            if (b0, nom) in succ and (b1, nom) in succ:
                b, c, p = Ev.mcnemar(succ[(b1, nom)], succ[(b0, nom)])
                gain['%s__%s_vs_%s' % (nom, b1, b0)] = dict(
                    avec=100 * float(succ[(b1, nom)].mean()), sans=100 * float(succ[(b0, nom)].mean()),
                    seul_avec=b, seul_sans=c, p=p)
    sortie['gain_information'] = gain
    json.dump(sortie, open(os.path.join(RES, 'evaluation.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    ecrire_tableau(sortie)
    print('écrit', os.path.join(RES, 'evaluation.json'))


def ecrire_tableau(s):
    R, A, Mc = s['resultats'], s['agregats'], s['mcnemar']
    pct = lambda w: '%.1f [%.1f-%.1f]' % tuple(100 * x for x in w)
    L = ['# Volet I (information) — succès (%) sur les batteries de test (N = 1 000 appariés, graine 20261203 + indice)', '',
         'MPC : une valeur [Wilson 95 %]. Politiques : moyenne ± écart-type sur 3 graines (10, 11, 12) ; entre '
         'parenthèses, p de McNemar regroupé (3 000 paires) contre la 48×48 de G (amortie48) et contre le MPC '
         '(indicatif ; contre le MPC, ses 1 000 issues sont répétées 3 fois : voir les p par graine plus bas). '
         '« +T » : télémètre MTF-01 présent, bruit max(4 cm, 2 % d), portée 8 m ; « +T5 » : portée 5 m (soleil).', '',
         '| batterie | MPC (D) | amortie48 (G, réf.) | enrichie (obs. + MTF-01) | robuste (DR banc) |',
         '|---|---|---|---|---|']
    for bat in STD + INFO:
        lig = ['%s' % bat, pct(R['%s__mpc' % bat]['succes']) if '%s__mpc' % bat in R else '—']
        for fam in ('amortie48', 'enrichie', 'robuste'):
            e = A.get('%s__%s' % (bat, fam))
            if e is None:
                lig.append('—')
                continue
            t = '%.1f ± %.1f' % (e['moyenne'], e['ecart_type'])
            ps = []
            for ref in ('amortie48', 'mpc'):
                k = 'mcnemar_regroupe_vs_' + ref
                if k in e:
                    ps.append('%s p=%.2g' % ('G' if ref == 'amortie48' else 'MPC', e[k]['p']))
            lig.append(t + (' (%s)' % ', '.join(ps) if ps else ''))
        L.append('| ' + ' | '.join(lig) + ' |')
    L += ['', '## McNemar par graine (politique seule / référence seule, p)', '',
          '| batterie | contrôleur | contre la même graine de G | contre le MPC |', '|---|---|---|---|']
    for bat in STD + INFO:
        for fam in ('enrichie', 'robuste', 'amortie48'):
            for g in GRAINES:
                nom = '%s_g%d' % (fam, g)
                a = Mc.get('%s__%s_vs_amortie48_g%d' % (bat, nom, g))
                b = Mc.get('%s__%s_vs_mpc' % (bat, nom))
                if a is None and b is None:
                    continue
                f = lambda x: '%d / %d, p = %.2g' % (x['politique_seule'], x['reference_seule'], x['p']) if x else '—'
                L.append('| %s | %s | %s | %s |' % (bat, nom, f(a), f(b)))
    open(os.path.join(RES, 'tableau.md'), 'w').write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
