#!/usr/bin/env python3
"""Figures et tableaux des expériences G (budget de calcul égal, trois graines), sans GPU, à partir des npz bruts :

  docs/figures/g_budget_calcul.png      succès en fonction de la latence du MPC embarqué, contre la politique amortie
  experiences/resultats_g/tableau.md    MPC embarqué contre politique amortie, McNemar apparié
  experiences/resultats_g/graines.md    politique amortie 48×48 : trois graines d'entraînement, moyenne ± écart-type
  resultats/tableau_final.md            tableau final de l'affiche (toutes les méthodes, toutes les batteries de test),
                                        avec les sections F, H et I lues dans leurs JSON

Sources : experiences/resultats_d/brut (baselines, MPC), experiences/resultats_e/brut (politiques apprises),
experiences/resultats_g/brut (MPC avec latence), experiences/resultats_g/budget_calcul.json (FLOP),
experiences/resultats_f/tableau.json, experiences/resultats_h/tableau.json, experiences/resultats_i/evaluation.json.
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
DOS = dict(d=os.path.join(RAC, 'experiences', 'resultats_d', 'brut'), e=os.path.join(RAC, 'experiences', 'resultats_e', 'brut'),
           g=os.path.join(RAC, 'experiences', 'resultats_g', 'brut'))
FIG = os.path.join(RAC, 'docs', 'figures')
RG = os.path.join(RAC, 'experiences', 'resultats_g')
os.makedirs(FIG, exist_ok=True)
BUD = json.load(open(os.path.join(RG, 'budget_calcul.json')))['budget']
MFLOPS = BUD['hypothese_esp32_MFLOPS']
GRAINES = ['amortie48_g10', 'amortie48_g11', 'amortie48_g12']
TEST = ['V', 'U-etats', 'U-vent', 'U-modele', 'U-capteurs']
C_MPC, C_POL, C_GRIS = '#2b6cb0', '#f08c00', '#9aa5b1'


def charger(bat, nom):
    for d in ('d', 'e', 'g'):
        f = os.path.join(DOS[d], '%s__%s.npz' % (bat, nom))
        if os.path.exists(f):
            return Ev.succes(dict(np.load(f)))
    return None


def pct(s):
    k, n = int(s.sum()), len(s)
    p, lo, hi = Ev.wilson(k, n)
    return 100 * p, 100 * lo, 100 * hi


def cellule(s):
    if s is None:
        return '—'
    p, lo, hi = pct(s)
    return '%.1f [%.1f-%.1f]' % (p, lo, hi)


def graines(bat):
    v = [charger(bat, g) for g in GRAINES]
    v = [s for s in v if s is not None]
    if not v:
        return None
    t = np.array([100 * s.mean() for s in v])
    return t.mean(), (t.std(ddof=1) if len(t) > 1 else np.nan), t.min(), t.max(), len(t)


def ms(nom):
    """Durée estimée sur l'ESP32-S3 d'une résolution de la variante (ms)."""
    f = BUD['flop_par_resolution']
    cle = {'mpc': 'N20_it6', 'mpc_it2': 'N20_it2', 'mpc_reduit': 'N%d_it1' % BUD['N_reduit'], 'mpc_N7': 'N7_it1'}[nom]
    return f[cle]['esp32_ms']


# ------------------------------------------------------------------ 1. MPC embarqué contre politique amortie : tableau
VAR = [('mpc', 'MPC de D, latence nulle (idéal, non embarquable)'),
       ('mpc_lat320_c', 'MPC N = 20, 6 it., latence 320 ms (ESP32 : %.0f ms)' % ms('mpc')),
       ('mpc_it2_lat120_c', 'MPC N = 20, 2 it., latence 120 ms (ESP32 : %.0f ms)' % ms('mpc_it2')),
       ('mpc_reduit_lat40_c', 'MPC N = %d, 1 it., latence 40 ms (ESP32 : %.0f ms)' % (BUD['N_reduit'], ms('mpc_reduit'))),
       ('mpc_N7_it1_lat40_c', 'MPC N = 7, 1 it., latence 40 ms (tient en 40 ms à 25 MFLOP/s)'),
       ('amortie48', 'politique amortie 48×48 (ESP32 : 0,17 ms)')]
L = ['# Comparaison à budget de calcul égal (ESP32-S3) — MPC embarqué contre politique amortie', '',
     'Succès en %% [IC de Wilson 95 %%], N = 1 000 épisodes appariés par batterie (graine de test 20261203 + indice, les mêmes '
     'que D et E). Latence = durée estimée d\'une résolution sur l\'ESP32-S3 (%.0f MFLOP/s effectifs, hypothèse de D, '
     'FLOP comptés par XLA) arrondie à la période de 40 ms au-dessus ; plan appliqué avec ce retard, état prédit à '
     'l\'instant d\'application (latence compensée, `fusee_rl/latence.py`). McNemar : politique amortie seule / MPC seul, p.' % MFLOPS, '',
     '| batterie | ' + ' | '.join(v[1] for v in VAR) + ' |', '|---|' + '---|' * len(VAR)]
for bat in Ev.BATTERIES:
    L.append('| %s | ' % bat + ' | '.join(cellule(charger(bat, n)) for n, _ in VAR) + ' |')
L += ['', '## McNemar (politique amortie 48×48 contre chaque MPC embarqué)', '', '| batterie | ' +
      ' | '.join(v[0] for v in VAR[:-1]) + ' |', '|---|' + '---|' * (len(VAR) - 1)]
for bat in Ev.BATTERIES:
    sp = charger(bat, 'amortie48')
    cel = []
    for n, _ in VAR[:-1]:
        s = charger(bat, n)
        if s is None or sp is None:
            cel.append('—')
        else:
            b, c, p = Ev.mcnemar(sp, s)
            cel.append('%d / %d, p = %.2g' % (b, c, p))
    L.append('| %s | ' % bat + ' | '.join(cel) + ' |')
# balayage
L += ['', '## Balayage de la latence (MPC de D, N = 20, 6 itérations)', '',
      '| latence (ms) | V compensée | V non compensée | U-modele compensée | U-modele non compensée |', '|---|---|---|---|---|']
LAT = [0, 40, 80, 160, 320]
for lat in LAT:
    if lat == 0:
        cel = [cellule(charger(b, 'mpc')) for b in ('V', 'V', 'U-modele', 'U-modele')]
    else:
        cel = [cellule(charger(b, 'mpc_lat%d%s' % (lat, c))) for b in ('V', 'U-modele') for c in ('_c', '')]
    L.append('| %d | ' % lat + ' | '.join(cel) + ' |')
open(os.path.join(RG, 'tableau.md'), 'w').write('\n'.join(L) + '\n')

# ------------------------------------------------------------------ 2. trois graines
G = ['# Politique amortie 48×48 — trois graines d\'entraînement indépendantes', '',
     'Procédure DAgger de E (`experiences/e_amortie.py --cache 48,48 --n_ep 2048 --iters 5 --epochs0 40 --epochs 15`, 5 itérations au lieu de 8 pour tenir dans 8 Go de mémoire), '
     'graines 10, 11, 12 : chaque graine collecte ses propres démonstrations du MPC (graines d\'entraînement 1000 + 50 g + …), '
     'sélection de l\'itération sur V de validation (graine 777), évaluation sur les batteries de test de D. '
     'La 48×48 de E (graine 2) avait repris les données de la 64×64 : elle est rapportée à part.', '',
     '| batterie | MPC (D) | 48×48 de E (graine 2) | ' + ' | '.join('graine %s' % g[-2:] for g in GRAINES) +
     ' | moyenne ± écart-type (3 graines) | étendue |', '|---|---|---|' + '---|' * len(GRAINES) + '---|---|']
for bat in Ev.BATTERIES:
    st = graines(bat)
    cel = [cellule(charger(bat, 'mpc')), cellule(charger(bat, 'amortie48'))] + [cellule(charger(bat, g)) for g in GRAINES]
    cel += (['%.1f ± %.1f' % (st[0], st[1]), '%.1f-%.1f' % (st[2], st[3])] if st else ['—', '—'])
    G.append('| %s | ' % bat + ' | '.join(cel) + ' |')
G += ['', '## McNemar de chaque graine contre le MPC de D (graine seule / MPC seul, p)', '',
      '| batterie | ' + ' | '.join(GRAINES) + ' |', '|---|' + '---|' * len(GRAINES)]
for bat in Ev.BATTERIES:
    sm, cel = charger(bat, 'mpc'), []
    for g in GRAINES:
        s = charger(bat, g)
        if s is None or sm is None:
            cel.append('—')
        else:
            b, c, p = Ev.mcnemar(s, sm)
            cel.append('%d / %d, p = %.2g' % (b, c, p))
    G.append('| %s | ' % bat + ' | '.join(cel) + ' |')
open(os.path.join(RG, 'graines.md'), 'w').write('\n'.join(G) + '\n')

# ------------------------------------------------------------------ 3. tableau final de l'affiche
METH = [('cascade', 'cascade PID'), ('lqr', 'LQR'), ('guidage', 'guidage ZEM/ZEV'), ('mpc', 'MPC iLQR (idéal, ≈ 320 ms/décision)'),
        ('mpc_lat320_c', 'MPC embarqué, latence 320 ms'), ('mpc_it2_lat120_c', 'MPC embarqué 2 it., 120 ms'),
        ('mpc_reduit_lat40_c', 'MPC embarqué N = %d, 1 it., 40 ms' % BUD['N_reduit']),
        ('amortie48', 'amortie 48×48 (E, graine 2)'), ('graines', 'amortie 48×48, 3 graines (moy. ± é.-t.)'),
        ('ppo', 'PPO affiné'), ('ppo_zero', 'PPO de zéro')]
F = ['# Tableau final — atterrissage localisé du démonstrateur (succès en %)', '',
     'N = 1 000 épisodes appariés par batterie et par méthode (mêmes états initiaux, mêmes perturbations ; graine de test '
     '20261203 + indice). Crochets : IC de Wilson 95 %%. Mêmes estimateur, contraintes et logique de toucher pour toutes les '
     'méthodes. Coût ESP32-S3 estimé à %.0f MFLOP/s (non mesuré). Détails : `experiences/resultats_g/tableau.md`, '
     '`experiences/resultats_g/graines.md`, `experiences/resultats_e/tableau.md`. Régénéré par `make figures`.' % MFLOPS, '',
     '| batterie | ' + ' | '.join(m[1] for m in METH) + ' |', '|---|' + '---|' * len(METH)]
for bat in Ev.BATTERIES:
    cel = []
    for n, _ in METH:
        if n == 'graines':
            st = graines(bat)
            cel.append('%.1f ± %.1f' % (st[0], st[1]) if st else '—')
        else:
            cel.append(cellule(charger(bat, n)))
    F.append('| %s%s | ' % (bat, ' (vu)' if bat in ('N', 'V') else ' (non vu)') + ' | '.join(cel) + ' |')
# ------------------------------------------------------------------ 3bis. sections F, H, I du tableau final (lues dans leurs JSON)
def _f1(x):
    return '%.1f' % x


def _ic(p, lo, hi):
    return '%.1f [%.1f-%.1f]' % (p, lo, hi)


def _p(p):
    '''p de McNemar : « 0.39 », « 0.0009 », « 1.9·10⁻⁵ ».'''
    t = '%.2g' % p
    if 'e' not in t:
        return t
    m, e = t.split('e')
    return '%s·10%s' % (m, str(int(e)).translate(str.maketrans('-0123456789', '⁻⁰¹²³⁴⁵⁶⁷⁸⁹')))


def section_f():
    f = os.path.join(RAC, 'experiences', 'resultats_f', 'tableau.json')
    if not os.path.exists(f):
        return []
    T = json.load(open(f))
    M, B = T['methodes'], T['borne']
    nom = {'cascade': 'cascade PID', 'cascade_cmaes_gains': 'PID réglé CMA-ES', 'cascade_cmaes_gains_ref': 'cascade CMA-ES + réf.',
           'lqr': 'LQR', 'lqr_i_q0.1': 'LQR + intégrale', 'guidage': 'ZEM/ZEV', 'mpc': 'MPC', 'mpc_tlqr_N20': 'MPC + coût terminal LQR',
           'mpc_refcmaes': 'MPC + références réglées', 'mppi_K1024_N15_s0.4': 'MPPI', 'amortie48': 'amortie 48×48',
           'ppo': 'PPO affiné', 'ppo_zero': 'PPO de zéro'}
    L = ['', '## Volet F : borne a posteriori, contrôle optimal réglé équitablement, références reproduites', '',
         'Généré par `experiences/g_figures.py` depuis `experiences/resultats_f/tableau.json` (écrit par `experiences/f_analyse.py`). '
         'Détail : `docs/controle_optimal_v2.md`, `experiences/resultats_f/tableau.md`.', '',
         '### Borne a posteriori (connaissance parfaite du modèle, de l\'état et des perturbations futures)', '',
         '**Faisable** : une trajectoire réussie a été exécutée dans le simulateur sur l\'épisode (une méthode quelconque, oracle '
         'privilégié ou MPPI à modèle exact). **Impossible** : certificat physique (freinage vertical maximal insuffisant). '
         '**Indéterminé** : ni l\'un ni l\'autre. Borne « dans le modèle » : faisable dans le simulateur, pas forcément en réalité. '
         '« Meilleur contrôleur » : parmi les méthodes de D, E et F (`experiences/resultats_f/tableau.json`), sans les MPC embarqués de G ni les politiques de I.', '',
         '| batterie | faisables | impossibles | indéterminés | meilleur contrôleur réel (succès brut) | succès / faisables |',
         '|---|---|---|---|---|---|']
    for b in Ev.BATTERIES:
        if b not in B:
            continue
        v = {m: M[m][b]['brut'] for m in M if b in M[m]}
        top = max(v.values())
        best = [m for m in M if b in M[m] and abs(v[m] - top) < 1e-9]
        nf = B[b]['faisables']
        sf = M[best[0]][b]['sur_faisables']
        k = int(round(sf * nf))
        p, lo, hi = Ev.wilson(k, nf)
        L.append('| %s | %d | %d | %d | %.1f (%s) | %s |' % (b, nf, B[b]['impossibles'], B[b]['indetermines'], 100 * top,
                                                         ', '.join(nom.get(m, m) for m in best), _ic(100 * p, 100 * lo, 100 * hi)))
    AJ = ['cascade_cmaes_gains', 'cascade_cmaes_gains_ref', 'lqr_i_q0.1', 'mpc_tlqr_N20', 'mpc_refcmaes', 'mppi_K1024_N15_s0.4']
    L += ['', '### Contrôleurs ajoutés par F (succès brut en %, N = 1 000 appariés, IC de Wilson 95 % sur N et V)', '',
          'Réglés sur des tirages d\'entraînement et de validation (graine 777), jamais sur les graines de test. Mêmes estimateur, '
          'contraintes et logique de toucher que D/E.', '',
          '| batterie | ' + ' | '.join(nom[m] for m in AJ) + ' |', '|---|' + '---|' * len(AJ)]
    for b in Ev.BATTERIES:
        cel = []
        for m in AJ:
            r = M[m].get(b)
            if r is None:
                cel.append('—')
            elif b in ('N', 'V'):
                cel.append(_ic(100 * r['brut'], 100 * r['ic'][0], 100 * r['ic'][1]))
            else:
                cel.append(_f1(100 * r['brut']))
        L.append('| %s | ' % b + ' | '.join(cel) + ' |')
    mc = T['mcnemar']
    sel = [('V__cascade_cmaes_gains_ref_vs_mpc', 'cascade CMA-ES + réf. contre MPC, V'),
           ('U-etats__cascade_cmaes_gains_ref_vs_mpc', 'cascade CMA-ES + réf. contre MPC, U-etats'),
           ('V__mpc_refcmaes_vs_mpc', 'MPC + références contre MPC, V'),
           ('V__mpc_tlqr_N20_vs_mpc', 'MPC + coût terminal contre MPC, V'),
           ('V__mppi_K1024_N15_s0.4_vs_mpc', 'MPPI contre MPC, V')]
    L += ['', 'McNemar apparié (méthode seule / MPC seul, p) : ' + ' ; '.join(
        '%s : %d / %d, p = %s' % (lib, mc[k]['methode_seule'], mc[k]['reference_seule'], _p(mc[k]['p'])) for k, lib in sel if k in mc) + '.',
        '**Entorse documentée** : présenter « MPC + références » comme une ablation plutôt que comme la méthode principale a été '
        'décidé après avoir vu son test sur U-etats.']
    g = T.get('gaudet', {})
    ref = g.get('variantes', {}).get('reference : [2 ; 15] kN, passage 15 m, g_tgo = g')
    L += ['', '### Références publiées reproduites', '', '| grandeur reproduite | publié | ce dépôt | source |', '|---|---|---|---|',
          '| Açıkmeşe & Ploen 2007 (solveur convexe), ergols | 399,5 kg (lu sur la Fig. 7) | 398,9 kg | `tests/test_reproduction.py` |',
          '| Lee & Lee 2023, cas benchmark (chiffres rapportés par Carradori 2024) | 247,40 kg | 247,0 kg (3 DDL) | `tests/test_reproduction.py` |']
    if ref:
        pu = g['publie']
        L.append('| Gaudet, Linares & Furfaro 2020, guidage DR/DV 3 DDL, %d épisodes | %.0f ± %.0f kg | %.0f ± %.0f kg, %.0f %% de succès '
                 '(écart : g_tgo non publié, 0,5-0,7 g donne 261-284 kg) | `experiences/resultats_f/tableau.json` |'
                 % (ref['n'], pu['carburant_moy'], pu['carburant_std'], ref['carburant_moy'], ref['carburant_std'], 100 * ref['succes']))
    L += ['', 'Les deux premières lignes (reproductions R1 et R2 de `tests/test_reproduction.py`) testent le **solveur de guidage**, pas le simulateur en boucle fermée.']
    return L


def section_h():
    f = os.path.join(RAC, 'experiences', 'resultats_h', 'tableau.json')
    if not os.path.exists(f):
        return []
    H = json.load(open(f))
    S, FA, SF = H['succes'], H['faisabilite'], H['succes_parmi_faisables']
    BH = ['vu', 'U-cardan', 'U-vent', 'U-etats', 'U-poussee', 'U-modele', 'U-tout']
    ret = 'amortie_elargie_' + H['retenue'][0]
    MH = [('expert_v2', 'expert E v2 (iLQR)'), ('convexe', 'guidage convexe 2 Hz + PD (publié)'),
          ('cascade_vu', 'cascade PID CMA-ES (réglée sur vu)'), ('cascade_E', 'cascade PID CMA-ES (réglée sur E)'),
          ('expert_v3', 'expert v3 (terminal réglé sur E)'), ('amortie_E', 'politique amortie E (d\'origine)'),
          ('amortie_elargie_nominal_v3', 'amortie élargie (expert v3)'), (ret, 'amortie élargie retenue (enseignant privilégié v3)' if H['retenue'][0] == 'privilegie_v3' else 'amortie élargie retenue (%s)' % H['retenue'][0])]
    L = ['', '## Volet H : étage réutilisable de classe CALLISTO (modèle plan), non vu découpé, faisabilité', '',
         'Généré depuis `experiences/resultats_h/tableau.json` (écrit par `experiences/h_analyse.py`). Succès en % [IC de Wilson 95 %], '
         'N = 1 000 épisodes appariés par case (graine 20261303). Protocole figé avant évaluation : `docs/etage.md` §1 ; entorses : §8.', '',
         '| méthode | ' + ' | '.join(BH) + ' |', '|---|' + '---|' * len(BH)]
    for m, lib in MH:
        cel = [_ic(*S['%s__%s' % (b, m)]) if '%s__%s' % (b, m) in S else '—' for b in BH]
        L.append('| %s | ' % lib + ' | '.join(cel) + ' |')
    L.append('| épisodes prouvés faisables (oracle), % | ' + ' | '.join(_f1(FA[b]['faisable'][0]) for b in BH) + ' |')
    L.append('| prouvés impossibles / indéterminés | ' + ' | '.join('%d / %d' % (FA[b]['impossible'], FA[b]['indetermine']) for b in BH) + ' |')
    L.append('| retenue, % des faisables | ' + ' | '.join(_f1(SF['%s__%s' % (b, ret)][0]) for b in BH) + ' |')
    k = 'U-tout__%s_vs_amortie_E' % ret
    if k in H['mcnemar']:
        r = H['mcnemar'][k]
        L += ['', 'McNemar (retenue seule / politique d\'origine seule) sur U-tout : %d / %d, p = %s. Détail et benchmark de Lee & Lee en '
              'boucle fermée : `experiences/resultats_h/tableau.md`, `docs/etage.md`.' % (r['premier_seul'], r['second_seul'], _p(r['p']))]
    return L


def section_i():
    f = os.path.join(RAC, 'experiences', 'resultats_i', 'evaluation.json')
    if not os.path.exists(f):
        return []
    I = json.load(open(f))
    R, A, MC = I['resultats'], I['agregats'], I['mcnemar']

    def mpc(b):
        r = R.get('%s__mpc' % b)
        return _ic(*(100 * x for x in r['succes'])) if r else '—'

    def ag(b, m):
        r = A.get('%s__%s' % (b, m))
        return '%.1f ± %.1f' % (r['moyenne'], r['ecart_type']) if r else '—'

    L = ['', '## Volet I : information (télémètre MTF-01) et robustesse au modèle faux', '',
         'Généré depuis `experiences/resultats_i/evaluation.json`. Succès en %, N = 1 000 épisodes appariés par case. MPC : [Wilson 95 %] ; '
         'politiques : moyenne ± écart-type sur 3 graines (10, 11, 12). « +T » : même tirage que la batterie, avec le télémètre MTF-01 '
         'réaliste (portée 8 m ; « +T5 » : 5 m). Détail : `docs/apprentissage_v2.md`, `experiences/resultats_i/tableau.md`.', '',
         '### Information', '', '| batterie | MPC (D) | politique de G | enrichie (mesure brute + incertitude en entrée) |', '|---|---|---|---|']
    for b in ('U-capteurs', 'U-capteurs+T5', 'U-capteurs+T', 'U-tout', 'U-tout+T', 'V', 'V+T'):
        L.append('| %s | %s | %s | %s |' % (b, mpc(b), ag(b, 'amortie48'), ag(b, 'enrichie')))
    L += ['', '### Robustesse au modèle faux (randomisation calibrée sur les données du banc)', '',
          '| batterie | MPC (D) | politique de G | robuste | robuste contre MPC, McNemar p par graine |', '|---|---|---|---|---|']
    for b in ('N', 'V', 'U-etats', 'U-vent', 'U-modele', 'U-capteurs', 'U-tout'):
        ps = [MC.get('%s__robuste_g%d_vs_mpc' % (b, g)) for g in (10, 11, 12)]
        cp = ' / '.join(_p(x['p']) for x in ps) if all(ps) else '—'
        L.append('| %s | %s | %s | %s | %s |' % (b, mpc(b), ag(b, 'amortie48'), ag(b, 'robuste'), cp))
    L += ['', 'Banc ESP32-S3 (`esp32_bench/`) compilé, **non mesuré** : les temps embarqués restent des estimations à %.0f MFLOP/s.' % MFLOPS]
    return L


F += section_f() + section_h() + section_i()

os.makedirs(os.path.join(RAC, 'resultats'), exist_ok=True)
open(os.path.join(RAC, 'resultats', 'tableau_final.md'), 'w').write('\n'.join(F) + '\n')

# ------------------------------------------------------------------ 4. figure
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw=dict(width_ratios=[1, 1.25]))
for bat, ls, mk in (('V', '-', 'o'), ('U-modele', '--', 's')):
    for comp, coul, lib in (('_c', C_MPC, 'compensée'), ('', C_GRIS, 'non compensée')):
        xs, ys, lo, hi = [], [], [], []
        for lat in LAT:
            s = charger(bat, 'mpc') if lat == 0 else charger(bat, 'mpc_lat%d%s' % (lat, comp))
            if s is None:
                continue
            p, l_, h_ = pct(s)
            xs.append(lat); ys.append(p); lo.append(p - l_); hi.append(h_ - p)
        if xs:
            a1.errorbar(xs, ys, yerr=[lo, hi], color=coul, ls=ls, marker=mk, ms=5, capsize=2, lw=1.6,
                        label='MPC, %s (latence %s)' % (bat, lib))
    sp = charger(bat, 'amortie48')
    if sp is not None:
        st = graines(bat)
        a1.axhline(100 * sp.mean(), color=C_POL, ls=ls, lw=1.8, label='politique amortie, %s (0,17 ms)' % bat)
        if st:
            a1.axhspan(st[2], st[3], color=C_POL, alpha=0.12, lw=0)
a1.axvline(ms('mpc'), color='k', ls=':', lw=1)
a1.text(ms('mpc') + 3, 30, 'MPC de D sur ESP32-S3 : %.0f ms (estimé)' % ms('mpc'), fontsize=7, rotation=90, va='bottom', ha='left')
a1.set_xlim(-12, 340)
a1.axvspan(0, 40, color='#2f9e44', alpha=0.08, lw=0)
a1.text(20, 3, 'une\npériode', fontsize=7.5, ha='center', va='bottom', color='#2f9e44')
a1.set_xticks(LAT)
a1.set_xlabel('latence du MPC embarqué (ms) = durée d\'une résolution sur le calculateur')
a1.set_ylabel('succès (%) — IC de Wilson 95 %')
a1.set_ylim(0, 100)
a1.grid(alpha=0.3)
a1.legend(fontsize=7, loc='lower left', bbox_to_anchor=(0.0, 0.12))
a1.set_title('MPC de D (N = 20, 6 itérations) avec retard de calcul\n(bande orange : étendue des 3 graines de la politique)',
             fontsize=9)

BAR = [('mpc', 'MPC idéal (latence nulle)', '#c3d4ea'), ('mpc_lat320_c', 'MPC 6 it., 320 ms', '#6c8ebf'),
       ('mpc_it2_lat120_c', 'MPC 2 it., 120 ms', '#2b6cb0'),
       ('mpc_reduit_lat40_c', 'MPC N = %d, 1 it., 40 ms' % BUD['N_reduit'], '#163a63'),
       ('mpc_N7_it1_lat40_c', 'MPC N = 7, 1 it., 40 ms (débit ÷ 2)', '#7f8c8d'), ('amortie48', 'politique amortie, 0,17 ms', C_POL)]
w = 0.14
for i, (n, lib, coul) in enumerate(BAR):
    v, lo, hi = [], [], []
    for bat in TEST:
        s = charger(bat, n)
        p, l_, h_ = pct(s) if s is not None else (np.nan, np.nan, np.nan)
        v.append(p); lo.append(p - l_); hi.append(h_ - p)
    a2.bar(np.arange(len(TEST)) + (i - (len(BAR) - 1) / 2) * w, v, w, yerr=[lo, hi], capsize=2, color=coul, label=lib)
a2.set_xticks(np.arange(len(TEST)))
a2.set_xticklabels([b + ('\n(vu)' if b == 'V' else '\n(non vu)') for b in TEST])
a2.set_ylim(0, 100)
a2.grid(axis='y', alpha=0.3)
a2.legend(fontsize=7.5, ncol=2, loc='upper right')
a2.set_title('Toutes les batteries de test (N = 1 000 appariés)', fontsize=9)
# titre-conclusion calculé
sv = {n: charger('V', n) for n, _, _ in BAR}
emb = {n: 100 * s.mean() for n, s in sv.items() if s is not None and n not in ('mpc', 'amortie48', 'mpc_N7_it1_lat40_c')}
if emb and sv['amortie48'] is not None:
    best = max(emb, key=emb.get)
    b, c, p = Ev.mcnemar(sv['amortie48'], sv[best])
    ppol = 100 * sv['amortie48'].mean()
    lib = {'mpc_lat320_c': 'MPC complet retardé de 320 ms', 'mpc_it2_lat120_c': 'MPC à 2 itérations retardé de 120 ms',
           'mpc_reduit_lat40_c': 'MPC réduit (N = %d, 1 itération) qui tient en 40 ms' % BUD['N_reduit']}[best]
    if p < 0.05 and ppol > emb[best]:
        titre = ('À budget de calcul embarqué égal, la politique amortie fait mieux que le meilleur MPC embarqué : '
                 '%.1f contre %.1f %% des cas vus (McNemar p = %.2g)' % (ppol, emb[best], p))
    else:
        s7 = sv.get('mpc_N7_it1_lat40_c')
        titre = ('À budget embarqué égal, le %s égale la politique amortie (%.1f contre %.1f %% sur V, McNemar p = %.2g),\n'
                 'mais sans marge : si le débit réel est deux fois plus faible (N = 7), il tombe à %.0f %%.\n'
                 'Le MPC complet, retardé de 320 ms, atterrit %.1f %% des cas ; la politique demande %d fois moins de calcul.'
                 % (lib, emb[best], ppol, p, 100 * s7.mean() if s7 is not None else np.nan, emb.get('mpc_lat320_c', np.nan),
                    round(ms('mpc_reduit') / 0.17)))
    fig.suptitle(titre, fontsize=10, weight='bold')
fig.tight_layout()
fig.savefig(os.path.join(FIG, 'g_budget_calcul.png'), dpi=150)
plt.close(fig)
print('figures et tableaux G écrits')
