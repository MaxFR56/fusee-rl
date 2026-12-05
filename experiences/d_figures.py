#!/usr/bin/env python3
"""Volet commande optimale — figures et tableau à partir des résultats de d_campagne.py, d_mode_drone.py, d_temps_calcul.py.

Sorties : docs/figures/d_*.png, experiences/resultats_d/tableau.md
Les traces de la figure d_traces.png sont recalculées (mêmes tirages, simulation déterministe).
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import jax
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from fusee_rl import params
from fusee_rl.controle import baselines as B
from fusee_rl.controle import evaluation as Ev
from fusee_rl.controle import mpc as M

RAC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(RAC, 'experiences', 'resultats_d')
FIG = os.path.join(RAC, 'docs', 'figures')
os.makedirs(FIG, exist_ok=True)
camp = json.load(open(os.path.join(RES, 'campagne.json')))
R = camp['resultats']
CTRL = ['cascade', 'lqr', 'guidage', 'mpc']
NOMS = {'cascade': 'cascade PID', 'lqr': 'LQR', 'guidage': 'guidage ZEM/ZEV', 'mpc': 'MPC iLQR'}
COUL = {'cascade': '#4C78A8', 'lqr': '#72B7B2', 'guidage': '#F58518', 'mpc': '#E45756'}
BATS = [b for b in Ev.BATTERIES if '%s__mpc' % b in R]


def brut(bat, nom):
    return dict(np.load(os.path.join(RES, 'brut', '%s__%s.npz' % (bat, nom))))


# ------------------------------------------------------------------ 1. taux de succès par batterie
fig, ax = plt.subplots(figsize=(11, 4.2))
w = 0.2
for i, c in enumerate(CTRL):
    s = [R['%s__%s' % (b, c)]['succes'] for b in BATS]
    v = np.array([x[0] for x in s]) * 100
    lo = v - np.array([x[1] for x in s]) * 100
    hi = np.array([x[2] for x in s]) * 100 - v
    ax.bar(np.arange(len(BATS)) + (i - 1.5) * w, v, w, yerr=[lo, hi], capsize=2, color=COUL[c], label=NOMS[c])
ax.set_xticks(np.arange(len(BATS)))
ax.set_xticklabels([b + ('\n(vu)' if b in ('N', 'V') else '\n(non vu)') for b in BATS])
ax.set_ylabel('succès (%) — IC de Wilson 95 %')
ax.set_ylim(0, 105)
ax.grid(axis='y', alpha=0.3)
ax.legend(ncol=4, fontsize=8, loc='upper right')
def _titre_d():
    """Titre-conclusion calculé : batteries où le MPC bat les trois baselines (McNemar p < 0,05)."""
    gagne, pmax, reste = [], 0.0, []
    for b in BATS:
        sm = Ev.succes(brut(b, 'mpc'))
        ps = [Ev.mcnemar(sm, Ev.succes(brut(b, c)))[2] for c in CTRL if c != 'mpc']
        meilleur = all(sm.mean() > Ev.succes(brut(b, c)).mean() for c in CTRL if c != 'mpc')
        if meilleur and max(ps) < 0.05:
            gagne.append(b); pmax = max(pmax, max(ps))
        else:
            reste.append(b)
    t = 'Le MPC (horizon 0,8 s) bat les trois baselines sur %s (McNemar p ≤ %.2g)' % (', '.join(gagne), pmax)
    if reste:
        top = max(100 * R['%s__%s' % (b, c)]['succes'][0] for b in reste for c in CTRL)
        t += ' ;\nsur %s, aucun contrôleur ne dépasse %.0f %%' % (', '.join(reste), np.ceil(top))
    return t + ' (N = %d épisodes appariés, estimateur commun)' % camp['meta']['n']


ax.set_title(_titre_d(), fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(FIG, 'd_succes_batteries.png'), dpi=140)
plt.close(fig)

# ------------------------------------------------------------------ 2. points de toucher
bats_xy = [b for b in ('V', 'U-etats', 'U-modele') if b in BATS]
fig, ax = plt.subplots(len(bats_xy), 4, figsize=(13, 3.3 * len(bats_xy)), squeeze=False)
for i, b in enumerate(bats_xy):
    for j, c in enumerate(CTRL):
        m = brut(b, c)
        x = m['x_contact']
        ok = m['contact'] & ~m['perte']
        s = Ev.succes(m)
        a = ax[i, j]
        a.scatter(x[ok & ~s, 0], x[ok & ~s, 1], s=4, c='0.6', label='contact, échec')
        a.scatter(x[s, 0], x[s, 1], s=4, c=COUL[c], label='succès')
        a.add_patch(plt.Circle((0, 0), 0.5, fill=False, color='k', lw=0.8))
        a.set_xlim(-2, 2); a.set_ylim(-2, 2); a.set_aspect('equal')
        a.set_title('%s — %s : %.0f %% succès' % (b, NOMS[c], 100 * s.mean()), fontsize=8)
        a.grid(alpha=0.3)
        if i == 0 and j == 0:
            a.legend(fontsize=6, loc='upper left')
fig.suptitle('Points de toucher (m) ; cercle : 0,5 m (seuil, niveau EmboRockETH)', fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(FIG, 'd_toucher_xy.png'), dpi=130)
plt.close(fig)

# ------------------------------------------------------------------ 3. grandeurs au toucher et énergie (V)
fig, ax = plt.subplots(1, 5, figsize=(15, 3.4))
for k, (titre, f) in enumerate([
        ('erreur XY (m)', lambda m: Ev.grandeurs_contact(m)[0]),
        ('|v_z| au toucher (m/s)', lambda m: np.abs(Ev.grandeurs_contact(m)[1])),
        ('||v_xy|| au toucher (m/s)', lambda m: Ev.grandeurs_contact(m)[2]),
        ('inclinaison au toucher (°)', lambda m: Ev.grandeurs_contact(m)[3]),
        ('énergie batterie (kJ)', lambda m: m['energie'] / 1000)]):
    data = []
    for c in CTRL:
        m = brut('V', c)
        ok = m['contact'] & ~m['perte']
        data.append(f(m)[ok])
    ax[k].boxplot(data, showfliers=False)
    ax[k].set_xticks(range(1, 5)); ax[k].set_xticklabels([NOMS[c].split()[0] for c in CTRL], fontsize=7)
    ax[k].set_title(titre, fontsize=9); ax[k].grid(alpha=0.3)
fig.suptitle('Batterie V (conditions vues) : distributions au toucher (épisodes avec contact)', fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(FIG, 'd_grandeurs_toucher.png'), dpi=130)
plt.close(fig)

# ------------------------------------------------------------------ 4. traces d'un épisode difficile (U-etats)
P, PL, _ = params.charger()
b = 'U-etats' if 'U-etats' in BATS else 'V'
mc, mm = brut(b, 'cascade'), brut(b, 'mpc')
sc_ok = Ev.succes(mm) & ~Ev.succes(mc) & ~mm['viol_incl'] & ~mm['viol_vit'] & (mm['t_contact'] < 20)
idx = int(np.argmax(sc_ok)) if sc_ok.any() else 0
graine = camp['meta']['graine_test'] + Ev.BATTERIES.index(b)
sc = Ev.tirer_scenarios(jax.random.PRNGKey(graine), camp['meta']['n'], b, P, PL)
sc1 = jax.tree_util.tree_map(lambda a: a[idx:idx + 1], sc)
fig, ax = plt.subplots(2, 3, figsize=(14, 6.5))
for c, ctrl in (('cascade', B.Cascade(P)), ('mpc', M.MPC(P))):
    m, tr = Ev.simuler(ctrl, sc1, P, PL, trace=True, pas_trace=2)
    x, a = tr['x'][0], tr['a'][0]
    t = 0.02 * np.arange(1, len(x) + 1)
    tf = min(float(m['t_contact'][0]) + 1.0, t[-1])
    sel = t <= tf
    incl = np.degrees(np.arccos(np.clip(1 - 2 * (x[:, 7] ** 2 + x[:, 8] ** 2), -1, 1)))
    lab = NOMS[c]
    ax[0, 0].plot(t[sel], x[sel, 2], color=COUL[c], label=lab)
    ax[0, 1].plot(t[sel], np.linalg.norm(x[sel, 0:2], axis=1), color=COUL[c])
    ax[0, 2].plot(t[sel], incl[sel], color=COUL[c])
    ax[1, 0].plot(t[sel], x[sel, 5], color=COUL[c])
    ax[1, 1].plot(t[sel], np.degrees(x[sel, 13]), color=COUL[c], lw=0.8)
    ax[1, 1].plot(t[sel], np.degrees(x[sel, 14]), color=COUL[c], lw=0.8, ls='--')
    ax[1, 2].plot(t[sel], a[sel, 2], color=COUL[c], lw=0.8)
for a_, tt in zip(ax.ravel(), ['altitude du CdG (m)', 'distance horizontale à la cible (m)', 'inclinaison (°)',
                               'vitesse verticale (m/s)', 'cardan δx (—), δy (--) (°)', 'gaz moteur haut']):
    a_.set_title(tt, fontsize=9); a_.grid(alpha=0.3); a_.set_xlabel('t (s)', fontsize=8)
ax[0, 2].axhline(35, color='k', ls=':', lw=0.8)
ax[1, 1].axhline(15, color='k', ls=':', lw=0.8); ax[1, 1].axhline(-15, color='k', ls=':', lw=0.8)
ax[0, 0].legend(fontsize=8)
p0 = np.asarray(sc1['pos'][0]); v0 = np.asarray(sc1['vel'][0])
fig.suptitle('Épisode non vu (%s n° %d) : départ p = (%.1f, %.1f, %.1f) m, v = (%.1f, %.1f, %.1f) m/s — MPC réussi, cascade en échec'
             % (b, idx, *p0, *v0), fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(FIG, 'd_traces.png'), dpi=130)
plt.close(fig)

# ------------------------------------------------------------------ 5. ablations du MPC (V)
abl = [('mpc', 'référence\n0,8 s, 6 it.'), ('mpc_it2', '2 itérations'), ('mpc_sans_retour', 'sans retour\nd\'état 100 Hz'),
       ('mpc_sans_perturbation', 'sans d̂\n(perturbations)'), ('mpc__oracle', 'état vrai\n(sans estimateur)')]
abl = [(k, l) for k, l in abl if ('V__' + k) in R]
hor = [(k, h) for k, h in (('mpc_N10', 0.4), ('mpc', 0.8), ('mpc_N30', 1.2), ('mpc_N40', 1.6), ('mpc_N60', 2.4)) if ('V__' + k) in R]
if abl:
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.9))
    s_ = [R['V__' + k]['succes'] for k, _ in hor]
    v = np.array([x[0] for x in s_]) * 100
    ax[0].errorbar([h for _, h in hor], v, yerr=[v - np.array([x[1] for x in s_]) * 100, np.array([x[2] for x in s_]) * 100 - v],
                   marker='o', capsize=3, color=COUL['mpc'], label='MPC (6 itérations)')
    for c in ('cascade', 'lqr'):
        ax[0].axhline(100 * R['V__' + c]['succes'][0], color=COUL[c], ls='--', lw=1, label=NOMS[c] + ' (sans horizon)')
    ax[0].set_xlabel('horizon de prédiction (s), pas de 40 ms'); ax[0].set_ylabel('succès (%)'); ax[0].set_ylim(0, 100)
    ax[0].grid(alpha=0.3); ax[0].legend(fontsize=7, loc='lower left')
    ax[0].set_title('Horizon : trop court = myope, trop long = modèle faux\net problème mal conditionné (mode instable +2 s⁻¹)', fontsize=8)
    s_ = [R['V__' + k]['succes'] for k, _ in abl]
    v = np.array([x[0] for x in s_]) * 100
    ax[1].bar(range(len(abl)), v, yerr=[v - np.array([x[1] for x in s_]) * 100, np.array([x[2] for x in s_]) * 100 - v],
              capsize=3, color=COUL['mpc'])
    ax[1].set_xticks(range(len(abl))); ax[1].set_xticklabels([l for _, l in abl], fontsize=7)
    ax[1].set_ylabel('succès (%)'); ax[1].set_ylim(0, 100); ax[1].grid(axis='y', alpha=0.3)
    J = [R['V__' + k]['J_moy'] for k, _ in abl]
    ax[2].bar(range(len(abl)), [j[0] for j in J], yerr=[[j[0] - j[1] for j in J], [j[2] - j[0] for j in J]], capsize=3, color='0.5')
    ax[2].set_xticks(range(len(abl))); ax[2].set_xticklabels([l for _, l in abl], fontsize=7)
    ax[2].set_ylabel('coût sur l\'horizon J (moyenne, IC bootstrap)'); ax[2].grid(axis='y', alpha=0.3)
    _h = ', '.join('%s s : %.0f %%' % (('%.1f' % h).replace('.', ','), 100 * R['V__' + k]['succes'][0]) for k, h in hor)
    _t = 'L\'horizon compte : sur V, %s (MPC, mêmes 1 000 épisodes)' % _h
    if 'V__mpc__oracle' in R:
        _t += ' ; avec l\'état vrai, %.0f %%' % (100 * R['V__mpc__oracle']['succes'][0])
    fig.suptitle(_t, fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'd_ablations_mpc.png'), dpi=130)
    plt.close(fig)

# ------------------------------------------------------------------ 6. mode drone -> atterrissage
fd = os.path.join(RES, 'mode_drone.json')
if os.path.exists(fd):
    md = json.load(open(fd))
    trd = dict(np.load(os.path.join(RES, 'mode_drone_traces.npz')))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for c in CTRL:
        x = trd[c + '_x'][0]
        ax[0].plot(x[:, 0], x[:, 2], color=COUL[c], label='%s (%.0f %% succès)' % (NOMS[c], 100 * md[c]['succes'][0]))
        xy = trd[c + '_xy_toucher']
        ax[1].hist(np.clip(xy, 0, 1.5), bins=30, range=(0, 1.5), histtype='step', color=COUL[c], lw=1.5, label=NOMS[c])
    ax[0].plot([-6], [10], 'k+', ms=10); ax[0].text(-5.8, 10.2, 'consigne drone', fontsize=8)
    ax[0].plot([0], [0.25], 'kv', ms=8); ax[0].text(0.2, 0.4, 'cible', fontsize=8)
    ax[0].set_xlabel('x (m)'); ax[0].set_ylabel('altitude (m)'); ax[0].legend(fontsize=7); ax[0].grid(alpha=0.3)
    ax[0].set_title('Mode drone puis bouton à t = %.0f s (un épisode)' % md['scenario']['t_bouton_s'], fontsize=9)
    ax[1].axvline(0.5, color='k', ls=':', lw=0.8); ax[1].text(0.52, ax[1].get_ylim()[1] * 0.9, '0,5 m (EmboRockETH)', fontsize=8)
    ax[1].set_xlabel('erreur XY au toucher (m), N = %d' % md['scenario']['n']); ax[1].legend(fontsize=7); ax[1].grid(alpha=0.3)
    ax[1].set_title('Distribution des erreurs d\'atterrissage (conditions V)', fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'd_mode_drone.png'), dpi=130)
    plt.close(fig)

# ------------------------------------------------------------------ tableau markdown
L = ['# Volet D (commande optimale) — tableau complet (N = %s épisodes appariés par batterie, graine de test 20261203 + indice)' % format(camp['meta']['n'], ',').replace(',', ' '), '',
     '| batterie | contrôleur | succès % [IC 95 %] | XY méd. (m) | XY p95 (m) | \\|v_z\\| moy. (m/s) | v_xy moy. (m/s) | incl. moy. (°) | ≥ 1 violation % | sat. cardan (s) | énergie (kJ) | J moyen |',
     '|---|---|---|---|---|---|---|---|---|---|---|---|']
for b in BATS:
    for c in CTRL:
        r = R['%s__%s' % (b, c)]
        f = lambda v, d=2: ('%.*f' % (d, v)) if v is not None and np.isfinite(v) else '—'
        L.append('| %s | %s | %.1f [%.1f-%.1f] | %s | %s | %s | %s | %s | %.0f | %.2f | %s | %s |' % (
            b, NOMS[c], 100 * r['succes'][0], 100 * r['succes'][1], 100 * r['succes'][2], f(r['xy_med'][0]), f(r['xy_p95']),
            f(r['vz_moy'][0]), f(r['vxy_moy'][0]), f(r['incl_moy'][0], 1), 100 * r['violations']['au_moins_une'],
            r['violations']['t_sat_cardan_moy_s'], f(r['energie_moy_J'][0] / 1000, 1), f(r['J_moy'][0], 1)))
L.append('')
L.append('McNemar (succès appariés, MPC contre baseline) :')
L.append('')
L.append('| batterie | contre | MPC seul réussit | baseline seule réussit | p |')
L.append('|---|---|---|---|---|')
for k, v in camp.get('mcnemar', {}).items():
    b, rest = k.split('__')
    L.append('| %s | %s | %d | %d | %.2g |' % (b, NOMS[rest.replace('mpc_vs_', '')], v['mpc_seul'], v['baseline_seule'], v['p']))
L.append('')
L.append('Classes d\'échec (% des épisodes) :')
L.append('')
L.append('| batterie | contrôleur | perte de contrôle | écrasé | basculé | délai | hors cible | trop dur | incliné / rotation |')
L.append('|---|---|---|---|---|---|---|---|---|')
for b in BATS:
    for c in CTRL:
        k = R['%s__%s' % (b, c)]['classes_echec']
        L.append('| %s | %s | %s |' % (b, NOMS[c], ' | '.join('%.1f' % (100 * k[n]) for n in
                 ('perte_de_controle', 'ecrase', 'bascule', 'delai', 'hors_cible', 'trop_dur', 'incline_ou_rotation'))))
open(os.path.join(RES, 'tableau.md'), 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
