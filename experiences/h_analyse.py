#!/usr/bin/env python3
"""Volet étage — tableaux et figures de l'étage depuis les npz bruts (aucune simulation ; CPU, < 1 min).

Lit experiences/resultats_h/{brut,oracle}/*.npz, evaluation.json, dagger_*/journal.json, benchmark.json.
Sorties : experiences/resultats_h/tableau.md / tableau.json ; docs/figures/h_*.png
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from fusee_rl.controle.evaluation import wilson, mcnemar, bootstrap
from fusee_rl.etage import evaluation as Ev, batteries as Bt

RAC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(RAC, 'experiences', 'resultats_h')
FIG = os.path.join(RAC, 'docs', 'figures')
BATS = list(Bt.BATTERIES_H)
VARIANTES = ['nominal', 'privilegie', 'nominal_v3', 'privilegie_v3']


def variante_retenue():
    """Règle figée (docs/etage.md §1.2) : meilleur succès sur la validation E (7878) parmi variantes et itérations."""
    best = None
    for v in VARIANTES:
        f = os.path.join(OUT, 'dagger_%s' % v, 'journal.json')
        if not os.path.exists(f):
            continue
        j = json.load(open(f))
        if 'retenue' not in j:
            continue
        it = j['iterations'][j['retenue']]
        sE = it['validation_E']['succes'][0]
        if best is None or sE > best[1]:
            best = (v, sE, j['retenue'], it['validation_vu']['succes'][0])
    return best


RET = variante_retenue()
NOM_RET = 'amortie_elargie_%s' % RET[0] if RET else None
METH = [('expert_v1', 'expert E v1 (iLQR + attitude)', '#adb5bd'),
        ('expert_v2', 'expert E v2', '#868e96'),
        ('expert_v3', 'expert v3 (terminal réglé sur E)', '#495057'),
        ('convexe', 'guidage convexe 2 Hz + PD (publié)', '#c8b273'),
        ('cascade_vu', 'cascade PID CMA-ES (vu)', '#748ffc'),
        ('cascade_E', 'cascade PID CMA-ES (E)', '#364fc7'),
        ('amortie_E', 'politique amortie E', '#f08c00'),
        ('amortie_elargie_nominal', 'amortie élargie (expert v2)', '#ffa94d'),
        ('amortie_elargie_privilegie', 'amortie élargie (enseignant privilégié v2)', '#fd7e14'),
        ('amortie_elargie_nominal_v3', 'amortie élargie (expert v3)', '#e8590c'),
        ('amortie_elargie_privilegie_v3', 'amortie élargie (enseignant privilégié v3)', '#d9480f')]
LIB = {m[0]: m[1] for m in METH}
COUL = {m[0]: m[2] for m in METH}


def charger(bat, nom):
    f = os.path.join(OUT, 'brut', '%s__%s.npz' % (bat, nom))
    return dict(np.load(f)) if os.path.exists(f) else None


M = {(b, n): charger(b, n) for b in BATS for n, _, _ in METH}
M = {k: v for k, v in M.items() if v is not None}
S = {k: Ev.succes(v) for k, v in M.items()}
OR = {}
for b in BATS:
    f = os.path.join(OUT, 'oracle', b + '.npz')
    if os.path.exists(f):
        OR[b] = dict(np.load(f, allow_pickle=True))
meths = [n for n, _, _ in METH if any((b, n) in S for b in BATS)]


def pc(k, n):
    p, lo, hi = wilson(int(k), int(n))
    return 100 * p, 100 * lo, 100 * hi


tab = dict(succes={}, faisabilite={}, succes_parmi_faisables={}, mcnemar={}, ergols={}, classes={}, retenue=RET)
for (b, n), s in S.items():
    tab['succes']['%s__%s' % (b, n)] = pc(s.sum(), len(s))
    m = M[(b, n)]
    tab['ergols']['%s__%s' % (b, n)] = bootstrap(m['ergols'][s]) if s.any() else None
    tab['classes']['%s__%s' % (b, n)] = Ev.resumer(m)['classes_echec']
    if b in OR:
        F = OR[b]['faisable']
        tab['succes_parmi_faisables']['%s__%s' % (b, n)] = pc((s & F).sum(), F.sum()) if F.sum() else None
        assert not np.any(s & OR[b]['impossible']), 'succès sur un épisode certifié impossible : %s %s' % (b, n)
for b, o in OR.items():
    n = len(o['faisable'])
    tab['faisabilite'][b] = dict(faisable=pc(o['faisable'].sum(), n), impossible=int(o['impossible'].sum()),
                                 indetermine=int(n - o['faisable'].sum() - o['impossible'].sum()))
PAIRES = [(NOM_RET, 'amortie_E'), (NOM_RET, 'expert_v2'), (NOM_RET, 'expert_v3'), (NOM_RET, 'convexe'), (NOM_RET, 'cascade_E'),
          (NOM_RET, 'cascade_vu'), ('expert_v3', 'expert_v2'), ('convexe', 'expert_v2'), ('cascade_E', 'convexe'),
          ('cascade_E', 'expert_v3'), ('cascade_vu', 'cascade_E')]
for a, c in PAIRES:
    for b in BATS:
        if (b, a) in S and (b, c) in S:
            x, y, p = mcnemar(S[(b, a)], S[(b, c)])
            tab['mcnemar']['%s__%s_vs_%s' % (b, a, c)] = dict(premier_seul=x, second_seul=y, p=p)
json.dump(tab, open(os.path.join(OUT, 'tableau.json'), 'w'), indent=1, ensure_ascii=False, default=float)

# ---------------------------------------------------------------- tableau.md
L = ['# Volet H (étage) — résultats (N = 1 000 épisodes appariés par batterie, graine 20261303)', '',
     'Succès en % [IC de Wilson 95 %]. Batteries : `fusee_rl/etage/batteries.py` (figées avant toute évaluation).', '']
if RET:
    L += ['Politique élargie retenue par la règle figée (meilleure validation E) : **%s** (itération %d, validation E %.1f %%, '
          'validation vu %.1f %%).' % (RET[0], RET[2], 100 * RET[1], 100 * RET[3]), '']
L += ['| méthode | ' + ' | '.join(BATS) + ' |', '|---|' + '---|' * len(BATS)]
for n in meths:
    row = []
    for b in BATS:
        v = tab['succes'].get('%s__%s' % (b, n))
        row.append('%.1f [%.1f-%.1f]' % tuple(v) if v else '—')
    L.append('| %s%s | %s |' % (LIB[n], ' (retenue)' if n == NOM_RET else '', ' | '.join(row)))
if OR:
    L += ['', '## Faisabilité (oracle à connaissance parfaite ; borne de freinage)', '',
          '| | ' + ' | '.join(BATS) + ' |', '|---|' + '---|' * len(BATS)]
    L.append('| faisables (prouvés) | ' + ' | '.join('%.1f %%' % tab['faisabilite'][b]['faisable'][0] if b in OR else '—' for b in BATS) + ' |')
    L.append('| impossibles (prouvés) | ' + ' | '.join(str(tab['faisabilite'][b]['impossible']) if b in OR else '—' for b in BATS) + ' |')
    L.append('| indéterminés | ' + ' | '.join(str(tab['faisabilite'][b]['indetermine']) if b in OR else '—' for b in BATS) + ' |')
    L += ['', '### Succès parmi les épisodes prouvés faisables (%)', '', '| méthode | ' + ' | '.join(BATS) + ' |', '|---|' + '---|' * len(BATS)]
    for n in meths:
        row = []
        for b in BATS:
            v = tab['succes_parmi_faisables'].get('%s__%s' % (b, n))
            row.append('%.1f' % v[0] if v else '—')
        L.append('| %s | %s |' % (LIB[n], ' | '.join(row)))
L += ['', '## McNemar (exact, bilatéral) : « premier seul / second seul », p', '', '| comparaison | ' + ' | '.join(BATS) + ' |',
      '|---|' + '---|' * len(BATS)]
for a, c in PAIRES:
    if a is None:
        continue
    row = []
    for b in BATS:
        v = tab['mcnemar'].get('%s__%s_vs_%s' % (b, a, c))
        row.append('%d / %d, p = %.2g' % (v['premier_seul'], v['second_seul'], v['p']) if v else '—')
    L.append('| %s contre %s | %s |' % (LIB.get(a, a), LIB.get(c, c), ' | '.join(row)))
L += ['', '## Ergols des succès (kg, moyenne)', '', '| méthode | ' + ' | '.join(BATS) + ' |', '|---|' + '---|' * len(BATS)]
for n in meths:
    L.append('| %s | %s |' % (LIB[n], ' | '.join(('%.0f' % tab['ergols'][k][0]) if tab['ergols'].get(k) else '—'
                                                 for k in ['%s__%s' % (b, n) for b in BATS])))
L += ['', '## Classes d\'échec (% des épisodes)', '']
for b in BATS:
    L.append('**%s** : ' % b + ' ; '.join('%s : %s' % (LIB[n], ', '.join('%s %.1f' % (k, 100 * v) for k, v in tab['classes'][
        '%s__%s' % (b, n)].items() if v > 0) or '—') for n in meths if '%s__%s' % (b, n) in tab['classes']))
    L.append('')
fb = os.path.join(OUT, 'benchmark.json')
if os.path.exists(fb):
    B = json.load(open(fb))
    L += ['## Cas benchmark de Lee & Lee (2023) rejoué en boucle fermée', '',
          'Publié (6 DDL, chiffres rapportés par Carradori 2024) : **247,40 kg, 12,12 s**. ' + B.get('note', ''), '',
          '| méthode | succès | ergols (kg) | durée (s) | état moyen au toucher | échecs |', '|---|---|---|---|---|---|']
    for k, v in B['resultats'].items():
        L.append('| %s | %s | %s | %s | %s | %s |' % (LIB.get(k, k), v['succes'], v['ergols'], v['duree'], v.get('toucher', ''),
                                                  ', '.join('%s %.0f %%' % (a, 100 * b) for a, b in v.get('classes_echec', {}).items())))
open(os.path.join(OUT, 'tableau.md'), 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))

# ---------------------------------------------------------------- figures
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
FIGM = [n for n in ['expert_v2', 'expert_v3', 'convexe', 'cascade_vu', 'cascade_E', 'amortie_E', NOM_RET] if n in meths]
if FIGM:
    fig, ax = plt.subplots(figsize=(10, 3.8))
    w = 0.8 / len(FIGM)
    for i, n in enumerate(FIGM):
        xs, ys, lo, hi = [], [], [], []
        for j, b in enumerate(BATS):
            v = tab['succes'].get('%s__%s' % (b, n))
            if v:
                xs.append(j + (i - (len(FIGM) - 1) / 2) * w); ys.append(v[0]); lo.append(v[0] - v[1]); hi.append(v[2] - v[0])
        ax.bar(xs, ys, w, yerr=[lo, hi], color=COUL[n], label=LIB[n] + (' (retenue)' if n == NOM_RET else ''), capsize=1.5,
               error_kw=dict(lw=0.7))
    for j, b in enumerate(BATS):
        if b in OR:
            f = tab['faisabilite'][b]['faisable'][0]
            ax.plot([j - 0.42, j + 0.42], [f, f], color='k', lw=1.2, ls=(0, (2, 1)), label='faisable (oracle)' if j == 0 else None)
    ax.set_xticks(range(len(BATS))); ax.set_xticklabels(BATS)
    ax.set_ylabel('succès (%)'); ax.set_ylim(0, 105)
    ax.legend(fontsize=7, ncol=4, loc='lower left', bbox_to_anchor=(0, 1.0), frameon=False)
    ax.set_title('Étage : la politique amortie élargie (enseignant privilégié) passe de 7 à 78 % sur le non vu combiné (U-tout)\n'
                 'succès par batterie, N = 1 000 épisodes appariés, IC de Wilson 95 % ; tirets : épisodes prouvés faisables', fontsize=9, pad=38)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'h_succes_batteries.png'), dpi=160); plt.close(fig)
if OR:
    fig, ax = plt.subplots(figsize=(8, 3.2))
    bs = [b for b in BATS if b in OR]
    fa = np.array([tab['faisabilite'][b]['faisable'][0] for b in bs])
    im = np.array([tab['faisabilite'][b]['impossible'] / 10 for b in bs])
    ax.bar(range(len(bs)), fa, color='#d3f9d8', edgecolor='#2b8a3e', label='faisable (prouvé)')
    ax.bar(range(len(bs)), im, bottom=fa, color='#ffc9c9', edgecolor='#c92a2a', label='impossible (prouvé)')
    ax.bar(range(len(bs)), 100 - fa - im, bottom=fa + im, color='#f1f3f5', edgecolor='#adb5bd', label='indéterminé')
    for n, mk in [(NOM_RET, 'o'), ('cascade_E', 's'), ('expert_v3', 'D'), ('convexe', '^')]:
        if n is None:
            continue
        ys = [tab['succes'].get('%s__%s' % (b, n), [np.nan])[0] for b in bs]
        ax.plot(range(len(bs)), ys, mk, color=COUL[n], label=LIB[n], ms=5)
    ax.set_xticks(range(len(bs))); ax.set_xticklabels(bs); ax.set_ylabel('% des épisodes'); ax.set_ylim(0, 105)
    ax.legend(fontsize=7, ncol=2, loc='lower left', frameon=False)
    ax.set_title('Presque tout le non vu est faisable (oracle) : les échecs viennent des contrôleurs, pas de la physique', fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'h_faisabilite.png'), dpi=160); plt.close(fig)
fig, axs = plt.subplots(1, 2, figsize=(9, 3), sharey=True)
trace = False
for v in VARIANTES:
    f = os.path.join(OUT, 'dagger_%s' % v, 'journal.json')
    if not os.path.exists(f):
        continue
    j = json.load(open(f))
    its = [i['it'] for i in j['iterations']]
    for a, d in zip(axs, ('E', 'vu')):
        a.plot(its, [100 * i['validation_%s' % d]['succes'][0] for i in j['iterations']], 'o-', ms=3,
               color=COUL['amortie_elargie_' + v], label=LIB['amortie_elargie_' + v])
    trace = True
if trace:
    for a, d in zip(axs, ('validation E (7878) : sert au choix', 'validation vu (7777) : rapportée')):
        a.set_title(d, fontsize=9); a.set_xlabel('itération DAgger (0 = clonage)')
    axs[0].set_ylabel('succès (%)'); axs[0].legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'h_dagger.png'), dpi=160)
plt.close(fig)
print('figures écrites dans docs/figures/h_*.png')
