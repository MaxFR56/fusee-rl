#!/usr/bin/env python3
"""Volet apprentissage — figures docs/figures/e_*.png et tableau final experiences/resultats_e/tableau.md (toutes méthodes, toutes
batteries, IC de Wilson, McNemar contre le MPC, classes d'échec), à partir des JSON/npz de D et de E (rien n'est recalculé).

  .venv/bin/python experiences/e_figures.py --pol amortie,ppo
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from fusee_rl.controle import evaluation as Ev

ap = argparse.ArgumentParser()
ap.add_argument('--pol', default='amortie,amortie48,ppo,ppo_zero')
ap.add_argument('--noms', default='', help='libellés : amortie=politique amortie (DAgger),...')
ap.add_argument('--runs_dagger', default='amortie64,amortie64_dart,amortie48')
ap.add_argument('--runs_ppo', default='ppo_affine,ppo_zero')
args = ap.parse_args()
RAC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RD, RE = os.path.join(RAC, 'experiences', 'resultats_d'), os.path.join(RAC, 'experiences', 'resultats_e')
FIG = os.path.join(RAC, 'docs', 'figures')
os.makedirs(FIG, exist_ok=True)
POLS = [p for p in args.pol.split(',') if p]
LIB = dict(cascade='cascade PID', lqr='LQR', guidage='guidage ZEM/ZEV', mpc='MPC iLQR', amortie='amortie DAgger 64×64',
           amortie48='amortie DAgger 48×48 (embarquable)', amortie_dart='amortie DAgger + DART', ppo='PPO affinage (KL)',
           ppo_zero='PPO de zéro')
LIB.update(dict(kv.split('=') for kv in args.noms.split(',') if kv))
METH = ['cascade', 'lqr', 'guidage', 'mpc'] + POLS
COUL = dict(cascade='#9aa5b1', lqr='#6c7a89', guidage='#c8b273', mpc='#2b6cb0', amortie='#d9480f', amortie48='#f08c00',
            amortie_dart='#e8590c', ppo='#2f9e44', ppo_zero='#8e44ad', expert='#2b6cb0', expert_v2='#74c0fc')
BATS = list(Ev.BATTERIES)


def brut(bat, nom):
    f = os.path.join(RD if nom in ('cascade', 'lqr', 'guidage', 'mpc') else RE, 'brut', '%s__%s.npz' % (bat, nom))
    return dict(np.load(f)) if os.path.exists(f) else None


R = {}
for bat in BATS:
    for nom in METH:
        m = brut(bat, nom)
        if m is not None:
            R[(bat, nom)] = (m, Ev.resumer(m), Ev.succes(m))

# ------------------------------------------------------------------ tableau
L = ['# Volet E (apprentissage) — tableau final (toutes méthodes, mêmes 1 000 épisodes appariés par batterie, graine de test 20261203 + indice)', '',
     'Succès en % [IC de Wilson 95 %] ; grandeurs au toucher sur les épisodes avec contact ; violations : part des épisodes '
     'avec au moins une violation (θ > 35°, θ > 10° sous 1 m, cône, ‖v‖ > 8 m/s). Sources : `experiences/resultats_d/brut`, `experiences/resultats_e/brut`.', '',
     '| batterie | ' + ' | '.join(LIB.get(n, n) for n in METH) + ' |', '|---|' + '---|' * len(METH)]
for bat in BATS:
    cel = []
    for nom in METH:
        if (bat, nom) in R:
            s = R[(bat, nom)][1]['succes']
            cel.append('%.1f [%.1f-%.1f]' % (100 * s[0], 100 * s[1], 100 * s[2]))
        else:
            cel.append('—')
    L.append('| %s | %s |' % (bat, ' | '.join(cel)))
L += ['', '## Détail par batterie', '',
      '| batterie | méthode | succès % | XY méd. (m) | XY p95 (m) | \\|v_z\\| moy. (m/s) | v_xy moy. (m/s) | incl. moy. (°) | ≥ 1 violation % | J moyen |',
      '|---|---|---|---|---|---|---|---|---|---|']
for bat in BATS:
    for nom in METH:
        if (bat, nom) not in R:
            continue
        r = R[(bat, nom)][1]
        L.append('| %s | %s | %.1f | %.2f | %.2f | %.2f | %.2f | %.1f | %.0f | %.1f |' % (
            bat, LIB.get(nom, nom), 100 * r['succes'][0], r['xy_med'][0], r['xy_p95'] or np.nan, r['vz_moy'][0], r['vxy_moy'][0],
            r['incl_moy'][0], 100 * r['violations']['au_moins_une'], r['J_moy'][0]))
L += ['', '## McNemar apparié (politique apprise contre chaque référence)', '',
      '| batterie | politique | contre | politique seule réussit | référence seule réussit | p |', '|---|---|---|---|---|---|']
mcn = {}
for bat in BATS:
    for nom in POLS:
        for ref in ['mpc', 'cascade', 'lqr', 'guidage'] + [p for p in POLS if p != nom]:
            if (bat, nom) in R and (bat, ref) in R and not (ref in POLS and POLS.index(ref) < POLS.index(nom)):
                b, c, pv = Ev.mcnemar(R[(bat, nom)][2], R[(bat, ref)][2])
                mcn['%s__%s_vs_%s' % (bat, nom, ref)] = dict(b=b, c=c, p=pv)
                L.append('| %s | %s | %s | %d | %d | %.2g |' % (bat, LIB.get(nom, nom), LIB.get(ref, ref), b, c, pv))
L += ['', "## Classes d'échec (% des épisodes)", '',
      '| batterie | méthode | perte de contrôle | écrasé | basculé | délai | hors cible | trop dur | incliné / rotation |', '|---|---|---|---|---|---|---|---|---|']
for bat in BATS:
    for nom in METH:
        if (bat, nom) in R:
            c = R[(bat, nom)][1]['classes_echec']
            L.append('| %s | %s | %s |' % (bat, LIB.get(nom, nom), ' | '.join('%.1f' % (100 * c[k]) for k in (
                'perte_de_controle', 'ecrase', 'bascule', 'delai', 'hors_cible', 'trop_dur', 'incline_ou_rotation'))))
open(os.path.join(RE, 'tableau.md'), 'w').write('\n'.join(L) + '\n')
json.dump(dict(succes={'%s__%s' % k: v[1]['succes'] for k, v in R.items()}, mcnemar=mcn),
          open(os.path.join(RE, 'tableau.json'), 'w'), indent=1, ensure_ascii=False, default=float)

# ------------------------------------------------------------------ 1. succès par batterie
fig, ax = plt.subplots(figsize=(12, 4.6))
w = 0.8 / len(METH)
for j, nom in enumerate(METH):
    xs, ys, lo, hi = [], [], [], []
    for i, bat in enumerate(BATS):
        if (bat, nom) in R:
            s = R[(bat, nom)][1]['succes']
            xs.append(i + (j - (len(METH) - 1) / 2) * w)
            ys.append(100 * s[0]); lo.append(100 * (s[0] - s[1])); hi.append(100 * (s[2] - s[0]))
    ax.bar(xs, ys, w, yerr=[lo, hi], color=COUL.get(nom, None), label=LIB.get(nom, nom), capsize=1.5, error_kw=dict(lw=0.7))
ax.set_xticks(range(len(BATS)))
ax.set_xticklabels(['N\n(nominal)', 'V\n(vu)', 'U-etats', 'U-vent\n(5-8 m/s)', 'U-modele', 'U-capteurs\n(sans ToF)', 'U-tout'])
ax.axvspan(1.5, 6.5, color='0.95', zorder=-1)
ax.text(4, 103, 'conditions NON VUES (jamais utilisées pour entraîner ; 3 entorses de réglage documentées, README)', ha='center', fontsize=9, color='0.3')
ax.set_ylabel("succès d'atterrissage (%)")
ax.set_ylim(0, 110)
ax.legend(ncol=3, fontsize=8, loc='upper right', bbox_to_anchor=(1.0, 0.93))
def _titre_e():
    """Titre-conclusion calculé : politique amortie 48×48 contre le MPC qu'elle imite."""
    a, m = 'amortie48', 'mpc'
    if ('V', a) not in R or ('V', m) not in R:
        return 'Succès [IC de Wilson 95 %], N = 1 000 épisodes appariés par case'
    pv = Ev.mcnemar(R[('V', a)][2], R[('V', m)][2])[2]
    pire = [b for b in BATS if b not in ('N', 'V') and (b, a) in R and (b, m) in R
            and R[(b, a)][2].mean() < R[(b, m)][2].mean() and Ev.mcnemar(R[(b, a)][2], R[(b, m)][2])[2] < 0.05]
    t = ('La politique amortie 48×48 égale le MPC qu\'elle imite : %.1f contre %.1f %% sur V (McNemar p = %.2f), '
         % (100 * R[('V', a)][2].mean(), 100 * R[('V', m)][2].mean(), pv))
    t += ('moins bonne sur %s' % ', '.join(pire)) if pire else 'jamais significativement moins bonne sur le non vu'
    if ('V', 'ppo_zero') in R:
        t += ' ;\nPPO de zéro plafonne à %.0f %% sur V. N = 1 000 épisodes appariés par case, IC de Wilson 95 %%' % (100 * R[('V', 'ppo_zero')][2].mean())
    return t


ax.set_title(_titre_e(), fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(FIG, 'e_succes_batteries.png'), dpi=150)
plt.close(fig)

# ------------------------------------------------------------------ 2. apprentissage (DAgger + PPO)
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
ref = os.path.join(RE, 'validation_references.json')
refv = json.load(open(ref)) if os.path.exists(ref) else {}
for run in [r for r in args.runs_dagger.split(',') if r]:
    f = os.path.join(RE, run, 'journal.json')
    if os.path.exists(f):
        j = json.load(open(f))
        it = [d['it'] for d in j['iterations']]
        s = np.array([d['validation']['succes'] for d in j['iterations']]) * 100
        axs[0].errorbar(it, s[:, 0], yerr=[s[:, 0] - s[:, 1], s[:, 2] - s[:, 0]], marker='o', capsize=2, label=run)
for nom in ('mpc', 'lqr', 'cascade'):
    if nom in refv:
        axs[0].axhline(100 * refv[nom]['succes'][0], ls='--', color=COUL[nom], lw=1, label='%s (expert / référence)' % LIB[nom])
axs[0].set_xlabel('itération (0 = clonage de comportement, ≥ 1 = DAgger)')
axs[0].set_ylabel('succès, V de validation (%)')
axs[0].legend(fontsize=7)
axs[0].set_title('Politique amortie du MPC')
for run in [r for r in args.runs_ppo.split(',') if r]:
    f = os.path.join(RE, run, 'journal.json')
    if os.path.exists(f):
        j = json.load(open(f))
        ev = j['evals']
        axs[1].plot([e['pas'] / 1e9 for e in ev], [100 * e['succes'][0] for e in ev], marker='.', label=run)
if 'mpc' in refv:
    axs[1].axhline(100 * refv['mpc']['succes'][0], ls='--', color=COUL['mpc'], lw=1, label='MPC iLQR')
axs[1].set_xlabel('pas de simulation (milliards, 10 ms chacun)')
axs[1].set_ylabel('succès, V de validation (%)')
axs[1].legend(fontsize=7)
axs[1].set_title('PPO (GPU, randomisation de domaine)')
fig.tight_layout()
fig.savefig(os.path.join(FIG, 'e_apprentissage.png'), dpi=150)
plt.close(fig)

# ------------------------------------------------------------------ 3. points de toucher
bats3 = ['V', 'U-etats', 'U-modele']
meth3 = ['mpc'] + [p_ for p_ in POLS if p_ in ('amortie48', 'ppo_zero')]
fig, axs = plt.subplots(len(meth3), len(bats3), figsize=(3.2 * len(bats3), 3.0 * len(meth3)), squeeze=False)
for i, nom in enumerate(meth3):
    for j, bat in enumerate(bats3):
        a = axs[i, j]
        if (bat, nom) in R:
            m, r, s = R[(bat, nom)]
            x = m['x_contact']
            c = m['contact'] & ~m['perte']
            a.scatter(x[c & s, 0], x[c & s, 1], s=3, color=COUL.get(nom), alpha=0.6)
            a.scatter(x[c & ~s, 0], x[c & ~s, 1], s=5, color='k', marker='x', alpha=0.5)
            a.add_patch(plt.Circle((0, 0), 0.5, fill=False, ls='--', color='r'))
            a.set_title('%s — %s : %.1f %%' % (LIB.get(nom, nom), bat, 100 * r['succes'][0]), fontsize=8)
        a.set_xlim(-1.5, 1.5); a.set_ylim(-1.5, 1.5); a.set_aspect('equal'); a.tick_params(labelsize=7)
fig.suptitle('Points de toucher (m) ; cercle : 0,5 m ; × : échec', fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(FIG, 'e_toucher_xy.png'), dpi=150)
plt.close(fig)

# ------------------------------------------------------------------ 4. coût de calcul
ti = os.path.join(RE, 'temps_inference.json')
if os.path.exists(ti):
    T = json.load(open(ti))
    noms, ms = [], []
    d = T.get('reference_d', {}).get('cpu_une_instance', {})
    for k, v in d.items():
        if 'retour' in k or 'estimateur' in k:
            continue
        if isinstance(v, dict) and 'flop' in v:
            noms.append(k.replace('MPC : résolution', 'MPC').replace(' itérations iLQR', ' it.'))
            ms.append(v['flop'] / (T['hypothese_esp32_MFLOPS'] * 1e3))
    for nom, v in T['politiques'].items():
        noms.append('%s (%s)' % (LIB.get(nom, nom), v['architecture']))
        ms.append(v['esp32_decision_ms'])
    if noms:
        fig, ax = plt.subplots(figsize=(8, 0.35 * len(noms) + 1.2))
        ax.barh(range(len(noms)), ms, color=['#2b6cb0' if 'MPC' in n else ('#d9480f' if ('amortie' in n or 'PPO' in n) else '#9aa5b1') for n in noms])
        ax.set_yticks(range(len(noms))); ax.set_yticklabels(noms, fontsize=8)
        ax.set_xscale('log')
        ax.axvline(10.0, color='k', ls='--', lw=0.8); ax.text(10.5, len(noms) - 0.6, 'pas de 10 ms', fontsize=7)
        ax.axvline(40.0, color='b', ls='--', lw=0.8); ax.text(42, -0.4, 'budget MPC 25 Hz', fontsize=7, color='b')
        ax.axvline(0.2, color='g', ls=':', lw=0.8); ax.text(0.21, -0.4, 'cible 0,2 ms', fontsize=7, color='g')
        ax.set_xlabel('ms par décision, ESP32-S3 estimé (50 MFLOP/s, FLOP XLA)')
        _mpc = max(v for n, v in zip(noms, ms) if 'MPC' in n)
        _pol = T['politiques'].get('amortie48', {}).get('esp32_decision_ms')
        if _pol:
            ax.set_title('Une décision de la politique 48×48 coûte ≈ %s ms,\nune résolution du MPC jusqu\'à ≈ %.0f ms'
                         ' (ESP32-S3 estimé à %.0f MFLOP/s, non mesuré)' % (('%.2f' % _pol).replace('.', ','), _mpc,
                                                                            T['hypothese_esp32_MFLOPS']), fontsize=9, loc='right')
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, 'e_calcul.png'), dpi=150)
        plt.close(fig)

# ------------------------------------------------------------------ 5. traces d'un épisode (depuis resultats/traces_*.json)
tf = os.path.join(RAC, 'resultats', 'traces_U-etats.json')
if os.path.exists(tf):
    T = json.load(open(tf))
    ep = T['episodes'][0]
    for e in T['episodes']:
        ms_ = e['methodes']
        if not ms_.get('mpc', {}).get('succes', True) or not all(v['succes'] for v in ms_.values()):
            ep = e
            break
    fig, axs = plt.subplots(2, 2, figsize=(11, 6))
    for nom, tr in ep['methodes'].items():
        kw = dict(color=COUL.get(nom), lw=1.6 if nom in ['mpc'] + POLS else 0.8, label='%s (%s)' % (LIB.get(nom, nom), tr['classe']))
        axs[0, 0].plot(tr['t'], tr['z'], **kw)
        axs[0, 1].plot(tr['t'], np.hypot(tr['x'], tr['y']), **kw)
        axs[1, 0].plot(tr['t'], tr['incl'], **kw)
        axs[1, 1].plot(tr['t'], np.hypot(tr['cardan_x'], tr['cardan_y']), **kw)
    for a, yl in zip(axs.ravel(), ('altitude z (m)', 'distance à la cible (m)', 'inclinaison (°)', '|cardan| (°)')):
        a.set_ylabel(yl); a.set_xlabel('t (s)'); a.grid(alpha=0.3)
    axs[0, 0].legend(fontsize=7)
    fig.suptitle('Batterie U-etats, épisode de test %d (départ (%s) m, (%s) m/s)' % (ep['indice'], ', '.join('%.1f' % v for v in ep['depart']['pos']),
                 ', '.join('%.1f' % v for v in ep['depart']['vel'])), fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'e_traces.png'), dpi=150)
    plt.close(fig)

# ------------------------------------------------------------------ 6. étage (premier modèle)
RT = os.path.join(RE, 'etage')
fe = os.path.join(RT, 'evaluation.json')
if os.path.exists(fe):
    E_ = json.load(open(fe))
    fig, axs = plt.subplots(1, 3, figsize=(14, 4))
    noms = ['expert', 'expert_v2', 'amortie']
    lib = dict(expert='expert (guidage iLQR + attitude)', expert_v2='expert v2 (corrigé après non vu)', amortie='politique amortie (DAgger)')
    for j, nom in enumerate(noms):
        ys, lo, hi = [], [], []
        for bat in ('vu', 'non_vu'):
            r = E_['resultats'].get('%s__%s' % (bat, nom))
            s_ = r['succes'] if r else [np.nan] * 3
            ys.append(100 * s_[0]); lo.append(100 * (s_[0] - s_[1])); hi.append(100 * (s_[2] - s_[0]))
        axs[0].bar(np.arange(2) + (j - 1) * 0.27, ys, 0.27, yerr=[lo, hi], capsize=2, label=lib[nom],
                   color=dict(expert='#2b6cb0', expert_v2='#74c0fc', amortie='#d9480f')[nom])
    axs[0].set_xticks([0, 1]); axs[0].set_xticklabels(['vu', 'non vu'])
    axs[0].set_ylabel('succès (%) [Wilson 95 %], N = 1 000'); axs[0].legend(fontsize=7); axs[0].set_ylim(0, 105)
    axs[0].set_title('Étage CALLISTO (plan) : critères de Carradori', fontsize=9)
    jj = os.path.join(RT, 'journal.json')
    if os.path.exists(jj):
        J_ = json.load(open(jj))
        it = [d['it'] for d in J_['iterations']]
        sv = np.array([d['validation']['succes'] for d in J_['iterations']]) * 100
        axs[1].errorbar(it, sv[:, 0], yerr=[sv[:, 0] - sv[:, 1], sv[:, 2] - sv[:, 0]], marker='o', capsize=2, color='#d9480f')
        rx = E_['resultats'].get('vu__expert')
        if rx:
            axs[1].axhline(100 * rx['succes'][0], ls='--', color='#2b6cb0', label='expert (test vu)')
        axs[1].set_xlabel('itération (0 = clonage seul)'); axs[1].set_ylabel('succès, vu de validation (%)'); axs[1].legend(fontsize=7)
        axs[1].set_title('DAgger corrige la dérive du clonage', fontsize=9)
    tf_ = os.path.join(RAC, 'resultats', 'traces_etage_vu.json')
    if os.path.exists(tf_):
        T_ = json.load(open(tf_))
        ep = T_['episodes'][0]
        for nom, tr in ep['methodes'].items():
            axs[2].plot(tr['x'], tr['z'], label='%s (%s)' % (lib.get(nom, nom), 'succès' if tr['succes'] else 'échec'),
                        color=dict(expert='#2b6cb0', expert_v2='#74c0fc', amortie='#d9480f')[nom])
        axs[2].set_xlabel('x (m)'); axs[2].set_ylabel('z (m)'); axs[2].legend(fontsize=7)
        axs[2].set_title('Une descente « vu » (épisode de test 0)', fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'e_etage.png'), dpi=150)
    plt.close(fig)
print('figures et tableau écrits')
