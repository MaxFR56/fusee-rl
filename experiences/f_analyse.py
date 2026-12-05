#!/usr/bin/env python3
"""Volet borne a posteriori — tableau final et figures : borne a posteriori (faisable / impossible / indéterminé), taux de succès
bruts et RAPPORTÉS AUX ÉPISODES FAISABLES pour chaque méthode, décomposition des échecs, McNemar, reproduction Gaudet.
Rien n'est recalculé : lit les npz de D, E, F et experiences/resultats_f/oracle/*.npz.
Sorties : experiences/resultats_f/tableau.md / tableau.json ; docs/figures/f_*.png
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from fusee_rl.controle import evaluation as Ev

RAC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(RAC, 'experiences')
RF = os.path.join(EXP, 'resultats_f')
FIG = os.path.join(RAC, 'docs', 'figures')
BATS = list(Ev.BATTERIES)
LQRI = os.environ.get('LQRI', 'lqr_i_q0.1')
MPPI = os.environ.get('MPPI', 'mppi_K1024_N15_s0.4')
METH = [('d', 'cascade', 'cascade PID (D)', '#9aa5b1'),
        ('f', 'cascade_cmaes_gains', 'cascade PID réglée CMA-ES', '#5c7cfa'),
        ('f', 'cascade_cmaes_gains_ref', 'cascade CMA-ES + références', '#364fc7'),
        ('d', 'lqr', 'LQR (D)', '#6c7a89'),
        ('f', LQRI, 'LQR + intégrale', '#495057'),
        ('d', 'guidage', 'guidage ZEM/ZEV (D)', '#c8b273'),
        ('d', 'mpc', 'MPC iLQR (D)', '#2b6cb0'),
        ('f', 'mpc_tlqr_N20', 'MPC + coût terminal LQR', '#1864ab'),
        ('f', 'mpc_refcmaes', 'MPC + références réglées (transfert)', '#0b7285'),
        ('f', MPPI, 'MPPI (échantillonnage)', '#66a80f'),
        ('e', 'amortie48', 'politique amortie 48×48 (E)', '#f08c00'),
        ('e', 'ppo', 'PPO affinage (E)', '#2f9e44'),
        ('e', 'ppo_zero', 'PPO de zéro (E)', '#8e44ad')]


def charger(src, nom, bat):
    d = dict(d=os.path.join(EXP, 'resultats_d', 'brut'), e=os.path.join(EXP, 'resultats_e', 'brut'),
             f=os.path.join(RF, 'brut'))[src]
    f = os.path.join(d, '%s__%s.npz' % (bat, nom))
    return dict(np.load(f)) if os.path.exists(f) else None


def wil(k, n):
    p, lo, hi = Ev.wilson(int(k), int(n))
    return 100 * p, 100 * lo, 100 * hi


S, M_, OR = {}, {}, {}
for bat in BATS:
    o = os.path.join(RF, 'oracle', bat + '.npz')
    OR[bat] = dict(np.load(o, allow_pickle=True)) if os.path.exists(o) else None
    for src, nom, lib, c in METH:
        m = charger(src, nom, bat)
        if m is not None:
            M_[(bat, nom)] = m
            S[(bat, nom)] = Ev.succes(m)
METH = [x for x in METH if any((b, x[1]) in S for b in BATS)]

# ------------------------------------------------------------------ borne a posteriori (avec les succès de F)
B = {}
alerte = []
for bat in BATS:
    o = OR[bat]
    if o is None:
        continue
    n = len(o['faisable'])
    fz = o['faisable'].copy()
    for src, nom, lib, c in METH:
        if (bat, nom) in S:
            fz |= S[(bat, nom)]
    imp = o['impossible'].astype(bool)
    conflit = int((imp & fz).sum())
    if conflit:
        alerte.append('%s : %d épisodes certifiés impossibles mais réussis !' % (bat, conflit))
    imp = imp & ~fz
    preuve = dict(methodes=int(o['f_methodes'].sum()), cascade_priv=int(o['f_casc'].sum()), mpc_priv=int(o['f_mpc'].sum()),
                  mppi_exact=int(o['f_mppi'].sum()) if 'f_mppi' in o else 0,
                  mppi_tentes=int(o['mppi_fait'].sum()) if 'mppi_fait' in o else 0)
    B[bat] = dict(n=n, faisable=fz, impossible=imp, indetermine=~fz & ~imp, preuve=preuve,
                  imp_vertical=int((o.get('impossible_vertical', np.zeros(n, bool)) & imp).sum()))

# ------------------------------------------------------------------ tableau
T = dict(borne={}, methodes={}, decomposition={}, mcnemar={}, alertes=alerte)
L = ['# Volet F (borne a posteriori) — tableau final : borne a posteriori et taux de succès rapportés aux épisodes faisables', '',
     'Mêmes 1 000 épisodes appariés par batterie que D/E (graine de test 20261203 + indice). **Faisable** : une trajectoire '
     'réussie a été exécutée dans le simulateur sur cet épisode (n\'importe quelle méthode, oracle privilégié ou MPPI à '
     'modèle exact). **Impossible** : certificat physique (freinage vertical maximal insuffisant, ou relaxation convexe '
     'infaisable). **Indéterminé** : ni l\'un ni l\'autre. Sources : `experiences/resultats_f/oracle/*.npz`, npz de D, E, F.', '']
if alerte:
    L += ['> **ALERTE** : ' + ' ; '.join(alerte), '']
L += ['## 1. Borne a posteriori (perfect foresight) par batterie', '',
      '| batterie | faisables | impossibles | indéterminés | preuves : méthodes D/E | cascade priv. | MPC priv. | MPPI exact (réussis / tentés) |',
      '|---|---|---|---|---|---|---|---|']
for bat in BATS:
    if bat not in B:
        continue
    b = B[bat]
    pr = b['preuve']
    L.append('| %s | %d | %d | %d | %d | %d | %d | %d / %d |' % (bat, b['faisable'].sum(), b['impossible'].sum(), b['indetermine'].sum(),
                                                             pr['methodes'], pr['cascade_priv'], pr['mpc_priv'], pr['mppi_exact'], pr['mppi_tentes']))
    T['borne'][bat] = dict(faisables=int(b['faisable'].sum()), impossibles=int(b['impossible'].sum()),
                           indetermines=int(b['indetermine'].sum()), preuves=pr)
L += ['', '## 2. Taux de succès : brut et rapporté aux épisodes faisables', '',
      'Cellule : **succès / faisables** en % [IC de Wilson 95 %] ; entre parenthèses le taux brut sur 1 000. Si tous les '
      'indéterminés étaient faisables, le taux / faisables serait plus bas : borne basse = succès / (1 000 − impossibles), '
      'donnée dans `tableau.json`.', '',
      '| batterie (faisables) | ' + ' | '.join(x[2] for x in METH) + ' |', '|---|' + '---|' * len(METH)]
for bat in BATS:
    if bat not in B:
        continue
    b = B[bat]
    F = b['faisable']
    cel = []
    for src, nom, lib, c in METH:
        if (bat, nom) not in S:
            cel.append('—')
            continue
        s = S[(bat, nom)]
        p, lo, hi = wil((s & F).sum(), F.sum())
        cel.append('**%.1f** [%.1f-%.1f] (%.1f)' % (p, lo, hi, 100 * s.mean()))
        T['methodes'].setdefault(nom, {})[bat] = dict(brut=float(s.mean()), sur_faisables=p / 100, ic=[lo / 100, hi / 100],
                                                      borne_basse=float(s.sum() / max(b['n'] - b['impossible'].sum(), 1)),
                                                      echecs_impossibles=int((~s & b['impossible']).sum()),
                                                      echecs_faisables=int((~s & F).sum()),
                                                      echecs_indetermines=int((~s & b['indetermine']).sum()))
    L.append('| %s (%d) | %s |' % (bat, F.sum(), ' | '.join(cel)))

# ------------------------------------------------------------------ décomposition des échecs (MPC et cascade de D)
L += ['', '## 3. Pourquoi les échecs : décomposition (MPC iLQR et cascade de D)', '',
      'Échecs faisables attribués par ablation d\'information sur les MÊMES épisodes : **estimation/capteurs** = réussi avec '
      'l\'état vrai (paramètres nominaux) ; **modèle/perturbations** = raté avec l\'état vrai mais réussi avec état vrai + '
      'paramètres vrais + perturbation exacte À L\'INSTANT (oracle privilégié) ; **structure / anticipation** (horizon, '
      'saturations, références, logique de toucher, réglage, et connaissance des rafales FUTURES que seul le MPPI à modèle '
      'exact possède) = raté même avec l\'état, les paramètres et la perturbation présente exacts. En % des 1 000 épisodes.', '',
      '| batterie | contrôleur | succès | impossible | indéterminé | faisable : estimation | faisable : modèle/pert. | faisable : structure / anticipation |',
      '|---|---|---|---|---|---|---|---|']
DEC = {}
for bat in BATS:
    if bat not in B:
        continue
    b = B[bat]
    for nom, cle_priv in (('mpc', 'f_mpc'), ('cascade', 'f_casc')):
        if (bat, nom) not in S:
            continue
        s = S[(bat, nom)]
        fi = os.path.join(RF, 'brut_info', '%s__%s__etat_vrai.npz' % (bat, nom))
        if not os.path.exists(fi):
            continue
        sv = Ev.succes(dict(np.load(fi)))
        sp = OR[bat][cle_priv]
        ech = ~s & b['faisable']
        d = dict(succes=s.mean(), impossible=(~s & b['impossible']).mean(), indetermine=(~s & b['indetermine']).mean(),
                 estimation=(ech & sv).mean(), modele=(ech & ~sv & sp).mean(), structure=(ech & ~sv & ~sp).mean())
        DEC[(bat, nom)] = d
        T['decomposition']['%s__%s' % (bat, nom)] = {k: float(v) for k, v in d.items()}
        L.append('| %s | %s | %.1f | %.1f | %.1f | %.1f | %.1f | %.1f |' % (bat, 'MPC' if nom == 'mpc' else 'cascade', *(100 * d[k] for k in (
            'succes', 'impossible', 'indetermine', 'estimation', 'modele', 'structure'))))

# ------------------------------------------------------------------ McNemar
L += ['', '## 4. McNemar apparié (nouvelles méthodes de F contre D)', '',
      '| batterie | méthode | contre | méthode seule réussit | référence seule réussit | p |', '|---|---|---|---|---|---|']
PAIRES = [('mpc_refcmaes', 'mpc'), ('cascade_cmaes_gains', 'cascade'), ('cascade_cmaes_gains_ref', 'cascade'), (LQRI, 'lqr'), ('mpc_tlqr_N20', 'mpc'),
          (MPPI, 'mpc'), ('cascade_cmaes_gains', 'mpc'), ('cascade_cmaes_gains_ref', 'mpc'), (LQRI, 'mpc')]
lib = {x[1]: x[2] for x in METH}
for bat in BATS:
    for a, r in PAIRES:
        if (bat, a) in S and (bat, r) in S:
            bb, cc, pv = Ev.mcnemar(S[(bat, a)], S[(bat, r)])
            T['mcnemar']['%s__%s_vs_%s' % (bat, a, r)] = dict(methode_seule=bb, reference_seule=cc, p=pv)
            L.append('| %s | %s | %s | %d | %d | %.2g |' % (bat, lib.get(a, a), lib.get(r, r), bb, cc, pv))

# ------------------------------------------------------------------ Gaudet
g = os.path.join(RF, 'gaudet_drdv.json')
if os.path.exists(g):
    G = json.load(open(g))
    L += ['', '## 5. Reproduction d\'un chiffre publié sur son propre banc : Gaudet, Linares & Furfaro 2020 (DR/DV 3 DDL)', '',
          '| variante | carburant moyen ± σ (kg) | min - max (kg) | succès (‖r‖ < 5 m, ‖v‖ < 2 m/s) | ‖r‖ au sol (m) |', '|---|---|---|---|---|',
          '| **publié (tableau 7, 10 000 épisodes)** | **279 ± 14** | **251 - 335** | — | — |']
    for k, v in G['variantes'].items():
        L.append('| %s (n = %d) | %.1f ± %.1f | %.0f - %.0f | %.1f %% | %.2f ± %.2f |' % (k, v['n'], v['carburant_moy'], v['carburant_std'],
                                                                                  v['carburant_min'], v['carburant_max'], 100 * v['succes'], v['r_moy'], v['r_std']))
    T['gaudet'] = G

open(os.path.join(RF, 'tableau.md'), 'w').write('\n'.join(L) + '\n')
json.dump(T, open(os.path.join(RF, 'tableau.json'), 'w'), indent=1, ensure_ascii=False, default=float)
print('\n'.join(L))

# ------------------------------------------------------------------ figures
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
bats = [b for b in BATS if b in B]

# (1) borne : faisable / indéterminé / impossible par batterie
fig, ax = plt.subplots(figsize=(7.5, 3.6))
x = np.arange(len(bats))
fz = np.array([B[b]['faisable'].mean() for b in bats]) * 100
ind = np.array([B[b]['indetermine'].mean() for b in bats]) * 100
imp = np.array([B[b]['impossible'].mean() for b in bats]) * 100
ax.bar(x, fz, color='#2f9e44', label='faisable (trajectoire réussie exécutée)')
ax.bar(x, ind, bottom=fz, color='#ced4da', label='indéterminé')
ax.bar(x, imp, bottom=fz + ind, color='#e03131', label='impossible (certificat physique)')
for i in range(len(bats)):
    ax.text(x[i], fz[i] / 2, '%.0f' % fz[i], ha='center', va='center', color='white', fontsize=8)
ax.set_xticks(x, bats)
ax.set_ylabel('% des 1 000 épisodes')
_nv = [(b, f) for b, f in zip(bats, fz) if b.startswith('U-') and b != 'U-tout']
_t = ('Avec connaissance parfaite, un atterrissage réussi existe dans %.0f %% des cas vus (V)' % fz[bats.index('V')]
      + (' et %.0f à %.0f %% des non vus' % (min(f for _, f in _nv), max(f for _, f in _nv)) if _nv else ''))
if 'U-tout' in bats:
    _t += '\n(U-tout : ≥ %.0f %%) ; impossibilité prouvée au plus pour %.1f %% d\'une batterie' % (fz[bats.index('U-tout')], imp.max())
ax.set_title(_t, fontsize=9)
ax.legend(fontsize=7, loc='upper center', bbox_to_anchor=(0.5, -0.1), frameon=False, ncol=3)
fig.tight_layout()
fig.savefig(os.path.join(FIG, 'f_borne_a_posteriori.png'), dpi=160)
plt.close(fig)

# (2) succès / faisables par méthode et par batterie
meths = [x for x in METH if x[1] not in ('ppo_zero',)]
fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
for ax, rel in zip(axs, (False, True)):
    w = 0.8 / len(meths)
    for j, (src, nom, lb, c) in enumerate(meths):
        v = []
        for b in bats:
            if (b, nom) not in S:
                v.append(np.nan)
                continue
            s = S[(b, nom)]
            v.append(100 * ((s & B[b]['faisable']).sum() / B[b]['faisable'].sum() if rel else s.mean()))
        ax.bar(np.arange(len(bats)) + (j - len(meths) / 2 + 0.5) * w, v, w, color=c, label=lb)
    if rel:
        ax.axhline(100, color='k', lw=0.8, ls='--')
    ax.set_xticks(np.arange(len(bats)), bats, fontsize=8)
    ax.set_title('succès / faisables (%)' if rel else 'succès brut (% des 1 000)')
axs[0].set_ylabel('%')
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, fontsize=7, loc='lower center', frameon=False, ncol=4)


def _rel_max(b):
    v = [100 * (S[(b, nom)] & B[b]['faisable']).sum() / B[b]['faisable'].sum() for _, nom, _, _ in meths if (b, nom) in S]
    return max(v) if v else np.nan


if 'U-capteurs' in bats and 'U-vent' in bats:
    fig.suptitle('Même rapportés aux seuls cas faisables, les contrôleurs restent loin de 100 %% hors du vu :\n'
                 'au mieux %.0f %% sans télémètre (U-capteurs), %.0f %% en vent fort (U-vent)' % (_rel_max('U-capteurs'), _rel_max('U-vent')),
                 fontsize=10)
    fig.tight_layout(rect=(0, 0.14, 1, 0.92))
else:
    fig.tight_layout(rect=(0, 0.14, 1, 1))
fig.savefig(os.path.join(FIG, 'f_succes_faisables.png'), dpi=160)
plt.close(fig)

# (3) décomposition des échecs (MPC de D)
for nom, titre in (('mpc', 'MPC iLQR (D)'), ('cascade', 'cascade PID (D)')):
    bb = [b for b in bats if (b, nom) in DEC]
    if not bb:
        continue
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    cats = [('succes', 'succès', '#2f9e44'), ('estimation', 'faisable raté : estimation / capteurs', '#f08c00'),
            ('modele', 'faisable raté : modèle / perturbations', '#fab005'), ('structure', 'faisable raté : structure / anticipation (horizon, saturation, réglage, rafales futures)', '#1971c2'),
            ('indetermine', 'indéterminé', '#ced4da'), ('impossible', 'impossible (physique)', '#e03131')]
    bas = np.zeros(len(bb))
    for k, lb, c in cats:
        v = np.array([100 * DEC[(b, nom)][k] for b in bb])
        ax.bar(np.arange(len(bb)), v, bottom=bas, color=c, label=lb)
        bas += v
    ax.set_xticks(np.arange(len(bb)), bb, fontsize=7.5, rotation=20)
    ax.set_ylabel('% des 1 000 épisodes')
    _imp = max(100 * DEC[(b, nom)]['impossible'] for b in bb)
    if nom == 'mpc':
        ax.set_title('%s : les échecs sont surtout des cas faisables ratés\n(capteurs, modèle, anticipation des rafales) ; '
                     'l\'impossibilité physique\nn\'en explique au plus que %.1f %% d\'une batterie' % (titre, _imp), fontsize=8.5, loc='left')
    else:
        ax.set_title('%s : sur V, la structure et le réglage coûtent %.1f points (MPC : %.1f)'
                     % (titre, 100 * DEC[('V', nom)]['structure'], 100 * DEC[('V', 'mpc')]['structure']) if ('V', 'mpc') in DEC else titre,
                     fontsize=8.5, loc='left')
    ax.legend(fontsize=6.5, loc='center left', bbox_to_anchor=(1.0, 0.5), frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'f_decomposition_echecs%s.png' % ('' if nom == 'mpc' else '_cascade')), dpi=160)
    plt.close(fig)

# (4) Gaudet
if os.path.exists(g):
    fig, ax = plt.subplots(figsize=(6.8, 3.2))
    noms_g = list(G['variantes'].keys())
    y = np.arange(len(noms_g) + 1)
    ax.errorbar([279], [0], xerr=[[279 - 251], [335 - 279]], fmt='none', ecolor='#adb5bd', capsize=3)
    ax.errorbar([279], [0], xerr=[14], fmt='o', color='k', capsize=4, label='publié (moyenne ± σ, min-max)')
    for i, k in enumerate(noms_g):
        v = G['variantes'][k]
        ax.errorbar([v['carburant_moy']], [i + 1], xerr=[[v['carburant_moy'] - v['carburant_min']], [v['carburant_max'] - v['carburant_moy']]],
                    fmt='none', ecolor='#a5d8ff', capsize=3)
        ax.errorbar([v['carburant_moy']], [i + 1], xerr=[v['carburant_std']], fmt='o', color='#1971c2', capsize=4)
    ax.set_yticks(y, ['Gaudet 2020 (publié)'] + noms_g, fontsize=6.5)
    ax.invert_yaxis()
    ax.set_xlabel('carburant consommé (kg)')
    ax.axvline(279, color='k', lw=0.6, ls=':')
    _v0 = G['variantes'][noms_g[0]]
    ax.set_title('Gaudet 2020 (DR/DV 3 DDL) rejoué sur son banc de %d épisodes :\n%.0f ± %.0f kg contre 279 ± 14 kg publiés ;\n'
                 'même dispersion, moyenne plus basse (paramètre g_tgo non publié)' % (_v0['n'], _v0['carburant_moy'], _v0['carburant_std']),
                 fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'f_gaudet_drdv.png'), dpi=160)
    plt.close(fig)
print('figures écrites')
