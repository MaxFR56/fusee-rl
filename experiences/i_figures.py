#!/usr/bin/env python3
"""Volet information — figures (sans GPU, depuis experiences/resultats_i/evaluation.json).

  docs/figures/i_information.png : ce que rapporte le télémètre MTF-01 (MPC, politique de G, politique enrichie)
  docs/figures/i_robuste.png     : randomisation de domaine calibrée sur le banc, sur toutes les batteries
"""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

RAC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
E = json.load(open(os.path.join(RAC, 'experiences', 'resultats_i', 'evaluation.json')))
FIG = os.path.join(RAC, 'docs', 'figures')
R, A = E['resultats'], E['agregats']
COUL = dict(mpc='#5b6770', amortie48='#2a7fb8', enrichie='#e07b28', robuste='#3a9a5b')
NOMS = dict(mpc='MPC iLQR (D)', amortie48='politique amortie 48×48 (G)', enrichie='politique enrichie (+ télémètre brut, σ_z)',
            robuste='politique robuste (randomisation banc)')


def valeur(bat, fam):
    """(taux %, bas, haut) : MPC = Wilson ; politiques = moyenne des 3 graines, barre = min-max des graines."""
    if fam == 'mpc':
        r = R.get('%s__mpc' % bat)
        if r is None:
            return None
        s = [100 * x for x in r['succes']]
        return s[0], s[0] - s[1], s[2] - s[0]
    a = A.get('%s__%s' % (bat, fam))
    if a is None:
        return None
    g = a['graines']
    return a['moyenne'], a['moyenne'] - min(g), max(g) - a['moyenne']


def barres(ax, bats, fams, etiquettes):
    x = np.arange(len(bats))
    w = 0.8 / len(fams)
    for i, fam in enumerate(fams):
        for j, bat in enumerate(bats):
            v = valeur(bat, fam)
            if v is None:
                continue
            ax.bar(x[j] + (i - (len(fams) - 1) / 2) * w, v[0], w * 0.92, color=COUL[fam],
                   label=NOMS[fam] if j == 0 or (j == 1 and valeur(bats[0], fam) is None) else None)
            ax.errorbar(x[j] + (i - (len(fams) - 1) / 2) * w, v[0], yerr=[[v[1]], [v[2]]], color='k', lw=0.8,
                        capsize=2)
            ax.text(x[j] + (i - (len(fams) - 1) / 2) * w, v[0] + v[2] + 1.0, '%.0f' % v[0], ha='center', va='bottom',
                    fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(etiquettes, fontsize=8)
    ax.set_ylabel('succès (%)')
    ax.set_ylim(0, 108)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', alpha=0.3)


def fig_information():
    bats = ['U-capteurs', 'U-capteurs+T5', 'U-capteurs+T', 'U-tout', 'U-tout+T', 'V', 'V+T']
    et = ['U-capteurs\n(sans télémètre)', 'U-capteurs\n+ MTF-01 5 m', 'U-capteurs\n+ MTF-01 8 m', 'U-tout\n(sans)',
          'U-tout\n+ MTF-01', 'V\n(télémètre idéal)', 'V\n+ MTF-01 réaliste']
    fig, ax = plt.subplots(figsize=(10, 4.2))
    barres(ax, bats, ['mpc', 'amortie48', 'enrichie'], et)
    ax.axhline(95.2, xmin=0.0, xmax=0.42, color='#c0392b', ls='--', lw=1)
    ax.text(0.0, 97.0, 'MPC avec la hauteur vraie : 95 % (F)', color='#c0392b', fontsize=7.5)
    g = valeur('U-capteurs', 'amortie48')[0], valeur('U-capteurs+T', 'amortie48')[0]
    ax.set_title('Le télémètre MTF-01 fait passer la politique de %.0f à %.0f %% sur capteurs dégradés, comme le MPC ;\n'
                 "lui donner aussi la mesure brute n'ajoute rien" % g, fontsize=10)
    ax.legend(fontsize=7.5, loc='upper center', bbox_to_anchor=(0.62, 0.93), frameon=False)
    fig.text(0.01, 0.01, 'N = 1 000 épisodes appariés par barre ; MPC : IC de Wilson 95 % ; politiques : moyenne de 3 '
             'graines, barre = étendue. MTF-01 : bruit max(4 cm, 2 % d), portée 8 m (5 m en plein soleil).',
             fontsize=6.5, color='#555')
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(os.path.join(FIG, 'i_information.png'), dpi=160)


def fig_robuste():
    bats = ['N', 'V', 'U-etats', 'U-vent', 'U-modele', 'U-capteurs', 'U-tout']
    fig, ax = plt.subplots(figsize=(10, 4.0))
    barres(ax, bats, ['mpc', 'amortie48', 'robuste'], bats)
    a = A.get('U-modele__robuste'), A.get('U-modele__amortie48')
    titre = 'Randomisation de domaine calibrée sur le banc'
    if all(a):
        p = a[0].get('mcnemar_regroupe_vs_amortie48', {}).get('p', float('nan'))
        titre += (' : U-modèle %.1f %% contre %.1f %% pour le MPC ;\n+%.1f point sur la politique de G '
                  '(McNemar p = %.2g, non significatif)' % (a[0]['moyenne'], valeur('U-modele', 'mpc')[0],
                                                             a[0]['moyenne'] - a[1]['moyenne'], p))
    ax.set_title(titre, fontsize=10)
    ax.legend(fontsize=7.5, frameon=False, loc='upper right')
    fig.text(0.01, 0.01, 'N = 1 000 épisodes appariés ; MPC : Wilson 95 % ; politiques : moyenne de 3 graines, barre = '
             'étendue. Plages tirées des mesures du banc (donnees/), fixées avant toute évaluation sur U-*.',
             fontsize=6.5, color='#555')
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(os.path.join(FIG, 'i_robuste.png'), dpi=160)


if __name__ == '__main__':
    fig_information()
    fig_robuste()
    print('figures écrites dans', FIG)
