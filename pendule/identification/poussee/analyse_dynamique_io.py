#!/usr/bin/env python3
"""Modèle empirique commande gaz -> poussée à partir des échelons 320 SPS."""
from collections import defaultdict
from pathlib import Path
import csv
import json
import numpy as np
from scipy.optimize import least_squares
from scipy.interpolate import LinearNDInterpolator
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RES = Path(__file__).parent / 'resultats'
FIG_DIR = Path('sorties/figures')
OLD_FILES = [RES / '20261021_162415_echelons_320sps.csv', RES / '20261021_174553_regen_echelons.csv']
# Fast pseudo-random files are held-out validation only; never refit on them.
NEW_FILES = sorted(p for p in RES.glob('20261026_*_dynamique_*.csv') if '_prbs_' not in p.name and not p.stem.endswith('_simulation'))
FILES = OLD_FILES + NEW_FILES


def load_steps(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    t = np.array([float(r['t_esp_s']) for r in rows])
    u = np.array([int(r['gaz_pm']) for r in rows])
    y = np.array([float(r['g']) for r in rows])
    edges = np.r_[0, np.where(np.diff(u) != 0)[0] + 1, len(u)]
    steps = []
    for n in range(1, len(edges)-1):
        i, j, prev = edges[n], edges[n+1], edges[n-1]
        dt = np.median(np.diff(t[max(prev, i-30):i]))
        t0 = t[i] - dt/2
        if t[j-1] - t0 < .3 or abs(u[i]-u[i-1]) < 100:
            continue
        y0 = float(np.mean(y[max(prev, i-35):i]))
        y1 = float(np.mean(y[max(i, j-35):j]))
        use = (t >= t0-.07) & (t < min(t[j-1], t0+.6))
        tt, yy = t[use]-t0, y[use]
        def residual(p):
            td, tau = p
            pred = np.where(tt < td, y0, y1 + (y0-y1)*np.exp(-(tt-td)/tau))
            return pred-yy
        fit = least_squares(residual, [.02, .04], bounds=([0, .005], [.2, 1.]))
        steps.append(dict(file=path.name, u0=int(round(u[i-1]/10)), u1=int(round(u[i]/10)),
                          td_ms=float(fit.x[0]*1000), tau_ms=float(fit.x[1]*1000),
                          rms_g=float(np.sqrt(np.mean(fit.fun**2))), t=tt, y=yy,
                          y0=y0, y1=y1))
    return steps


def regrouper(steps):
    grouped = defaultdict(list)
    for step in steps:
        grouped[(step['u0'], step['u1'])].append(step)
    return grouped


def resumer(grouped):
    rows = []
    for (u0, u1), ss in sorted(grouped.items()):
        rows.append(dict(u0_pct=u0, u1_pct=u1, n=len(ss),
                         td_mean_ms=float(np.mean([s['td_ms'] for s in ss])),
                         td_sd_ms=float(np.std([s['td_ms'] for s in ss], ddof=1)) if len(ss)>1 else None,
                         tau_mean_ms=float(np.mean([s['tau_ms'] for s in ss])),
                         tau_sd_ms=float(np.std([s['tau_ms'] for s in ss], ddof=1)) if len(ss)>1 else None,
                         fit_rms_mean_g=float(np.mean([s['rms_g'] for s in ss]))))
    return rows


all_steps = sum((load_steps(p) for p in FILES), [])
groups = regrouper(all_steps)
summary = resumer(groups)
new_steps = sum((load_steps(p) for p in NEW_FILES), [])
new_groups = regrouper(new_steps)
new_summary = resumer(new_groups)

# Lookup for the empirical simulator: linear interpolation over the measured
# (u0, u1) points, separately for rising and falling commands. No extrapolation.
def interpolateurs():
    result = {}
    for rising, key in ((True, 'up'), (False, 'down')):
        rows = [r for r in new_summary if (r['u1_pct'] > r['u0_pct']) == rising]
        points = np.array([[r['u0_pct'], r['u1_pct']] for r in rows], dtype=float)
        result[key] = (
            LinearNDInterpolator(points, [r['td_mean_ms'] / 1000 for r in rows]),
            LinearNDInterpolator(points, [r['tau_mean_ms'] / 1000 for r in rows]),
        )
    return result


def parametres_transition(u0_pct, u1_pct):
    """Return delay_s, tau_s; raise ValueError outside measured convex hull."""
    key = 'up' if u1_pct > u0_pct else 'down'
    td_i, tau_i = interpolateurs()[key]
    td, tau = float(td_i(u0_pct, u1_pct)), float(tau_i(u0_pct, u1_pct))
    if not np.isfinite(td) or not np.isfinite(tau):
        raise ValueError('Transition outside measured range; do not extrapolate')
    return td, tau


with (RES/'modele_dynamique_commande_poussee.json').open('w') as f:
    json.dump(summary, f, indent=2)
with (RES/'modele_dynamique_commande_poussee.csv').open('w', newline='') as f:
    w=csv.DictWriter(f, fieldnames=summary[0].keys()); w.writeheader(); w.writerows(summary)
with (RES/'modele_dynamique_cage_P2d_2026-10-26.csv').open('w', newline='') as f:
    w=csv.DictWriter(f, fieldnames=new_summary[0].keys()); w.writeheader(); w.writerows(new_summary)

# Keep each fitted repetition so a simulator can resample observed (td, tau)
# pairs and preserve their correlation instead of drawing two independent noises.
individual = [{k: s[k] for k in ('file', 'u0', 'u1', 'td_ms', 'tau_ms', 'rms_g')}
              for s in all_steps]
with (RES/'modele_dynamique_transitions_individuelles_2026-10-21-26.csv').open('w', newline='') as f:
    w=csv.DictWriter(f, fieldnames=individual[0].keys()); w.writeheader(); w.writerows(individual)
caged_individual = [{k: s[k] for k in ('file', 'u0', 'u1', 'td_ms', 'tau_ms', 'rms_g')}
                    for s in new_steps]
with (RES/'modele_dynamique_transitions_individuelles_cage_P2d_2026-10-26.csv').open('w', newline='') as f:
    w=csv.DictWriter(f, fieldnames=caged_individual[0].keys()); w.writeheader(); w.writerows(caged_individual)

# Representative command changes; measured repetitions are overlaid with the
# prediction using the mean fitted parameters for that exact transition.
show = [(0,30), (10,30), (20,40), (30,50), (55,75), (75,55)]
fig, axs = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
for ax, pair in zip(axs.flat, show):
    ss=new_groups[pair]
    td=np.mean([s['td_ms'] for s in ss])/1000
    tau=np.mean([s['tau_ms'] for s in ss])/1000
    # Average response on a common time axis from each test's recorded samples.
    grid=np.arange(-.06,.501,.003125)
    curves=[]
    for s in ss:
        curves.append(np.interp(grid, s['t'], s['y'], left=s['y'][0], right=np.nan))
    curves=np.array(curves)
    ax.plot(grid*1000, curves.T, color='0.55', alpha=.55, lw=.8)
    y0=np.mean([s['y0'] for s in ss]); y1=np.mean([s['y1'] for s in ss])
    model=np.where(grid<td,y0,y1+(y0-y1)*np.exp(-(grid-td)/tau))
    ax.plot(grid*1000,model,color='#d1495b',lw=2,label='simulation (td, τ moyens)')
    ax.axvline(0,color='k',lw=.7,alpha=.4)
    ax.set_title(f'{pair[0]} → {pair[1]} %   td={td*1000:.0f} ms, τ={tau*1000:.0f} ms, n={len(ss)}')
    ax.grid(alpha=.25); ax.set_xlim(-60,500)
for ax in axs.flat[len(show):]: ax.set_visible(False)
for ax in axs[-1]: ax.set_xlabel('Temps depuis changement de gaz (ms)')
for ax in axs[:,0]: ax.set_ylabel('Poussée (g)')
axs[0,0].legend(fontsize=8)
fig.suptitle('Moteur avec cage P2d : mesures répétées et simulation du modèle')
fig.tight_layout()
FIG_DIR.mkdir(parents=True,exist_ok=True)
fig.savefig(FIG_DIR/'moteur-dynamique-commande-poussee-v1.png',dpi=150)

# Empirical distributions for the repeatedly measured transitions.
dist_pairs = [(0,20),(0,30),(0,40),(0,50),(0,60),(0,70),(0,75),
              (10,30),(20,30),(20,40),(30,20),(30,50),(40,50),(50,40),
              (60,70),(70,60),(55,75),(75,55)]
fig, axs = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
x = np.arange(len(dist_pairs))
rng = np.random.default_rng(2601026)
for ax, key, label in ((axs[0], 'td_ms', 'Délai $t_d$ (ms)'),
                       (axs[1], 'tau_ms', 'Constante $\\tau$ (ms)')):
    for xi, pair in zip(x, dist_pairs):
        vals = np.array([s[key] for s in new_groups.get(pair, [])])
        if len(vals):
            jitter = rng.uniform(-.12, .12, len(vals))
            ax.scatter(xi+jitter, vals, s=18, alpha=.65, color='#4472a8')
            ax.errorbar(xi, vals.mean(), yerr=vals.std(ddof=1) if len(vals)>1 else 0,
                        fmt='D', color='#d1495b', capsize=3, markersize=4)
    ax.set_ylabel(label); ax.grid(axis='y', alpha=.25)
axs[-1].set_xticks(x, [f'{a}→{b}' for a,b in dist_pairs], rotation=35, ha='right')
axs[-1].set_xlabel('Transition de gaz (%) — points bleus : répétitions ajustées; losange rouge : moyenne ± écart-type')
fig.suptitle('Dispersion mesurée des paramètres dynamiques — cage P2d')
fig.tight_layout()
fig.savefig(FIG_DIR/'moteur-distributions-dynamique-v1.png', dpi=150)
print('Transitions total:',len(all_steps),'groupes:',len(summary),'nouvelles caged:',len(new_steps))
print('Nouveaux essais cage P2d (26/10):')
for x in new_summary:
 print(f"{x['u0_pct']:2d}->{x['u1_pct']:2d}% n={x['n']} td={x['td_mean_ms']:.1f}±{x['td_sd_ms'] or 0:.1f} ms tau={x['tau_mean_ms']:.1f}±{x['tau_sd_ms'] or 0:.1f} ms RMS={x['fit_rms_mean_g']:.1f} g")
for x in summary:
 print(f"{x['u0_pct']:2d}->{x['u1_pct']:2d}% n={x['n']} td={x['td_mean_ms']:.1f} ms tau={x['tau_mean_ms']:.1f} ms RMS={x['fit_rms_mean_g']:.1f} g")
