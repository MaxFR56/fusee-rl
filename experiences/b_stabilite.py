#!/usr/bin/env python3
"""Simulateur — analyse de stabilité : la poussée vectorielle seule suffit-elle ?

1. Budget statique : moments perturbateurs vs autorité TVC ; équilibres en vent constant (continuation) pour
   plusieurs configurations (nominale, sans ailerons, traînée des hélices déplacée, CdG déplacé).
2. Linéaire : pôles en boucle ouverte, marge de retard du LQR (retard réel != retard de conception).
3. Monte-Carlo en boucle fermée (LQR sur l'état vrai, 100 Hz, retards servo/ESC, randomisation de domaine) :
   tenue en vol stationnaire sous vent moyen + turbulence + rafales, par configuration.
Sorties : docs/figures/b_*.png, experiences/resultats_b/stabilite.json
Lancement : XLA_PYTHON_CLIENT_PREALLOCATE=false .venv/bin/python experiences/b_stabilite.py
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from fusee_rl import dynamique as dy
from fusee_rl import env as E
from fusee_rl import linearisation as li
from fusee_rl import lqr
from fusee_rl import params

RAC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(RAC, 'docs', 'figures')
RES = os.path.join(RAC, 'experiences', 'resultats_b')
os.makedirs(FIG, exist_ok=True)
os.makedirs(RES, exist_ok=True)
RAPIDE = '--rapide' in sys.argv

P, PL, SOURCE = params.charger()
deg = np.degrees


def avec(p, **kw):
    q = dict(p)
    for k, v in kw.items():
        q[k] = jnp.asarray(v, jnp.float32) if not callable(v) else v(p)
    return q


CONFIGS = {
    'nominale': {},
    'sans ailerons': dict(aileron_aire=1e-6, aileron_cna=0.0),
    'ailerons x2': dict(aileron_aire=lambda p: 2 * p['aileron_aire']),
    'traînée hélices au CdG': dict(z_ram=lambda p: p['cdg'][2]),
    'traînée hélices au pivot': dict(z_ram=0.0),
    'CdG -3 cm': dict(cdg=lambda p: p['cdg'] - jnp.array([0.0, 0.0, 0.03])),
    'CdG +3 cm': dict(cdg=lambda p: p['cdg'] + jnp.array([0.0, 0.0, 0.03])),
}

out = dict(source_params=SOURCE)

# ================================================================== 1. budget statique
eq0 = li.equilibre(P)
_, inf0 = dy.derivee(eq0['x'], eq0['u'], jnp.zeros(3), P, aux=True)
T_h = float(jnp.sum(inf0['T']))
l = float(P['cdg'][2])
dmax = float(P['cardan_course_cmd'])
M_tvc = T_h * l * np.sin(dmax)
T_max = 2.31 * float(P['masse']) * 9.807  # fiche de paramètres, batterie pleine
budget = {
    'poussee_stationnaire_N': T_h,
    'bras_levier_m': l,
    'M_TVC_15deg_stationnaire_Nm': M_tvc,
    'M_TVC_15deg_poussee_max_Nm': T_max * l * np.sin(dmax),
    'acc_angulaire_max_rad_s2': M_tvc / float(P['inertie_cdg'][0, 0]),
    'balourd_cdg_nominal_Nm': float(P['masse'] * 9.807 * jnp.linalg.norm(P['cdg'][0:2])),
    'balourd_cdg_max_Nm': float(P['masse'] * 9.807 * (jnp.linalg.norm(P['cdg'][0:2]) + np.sqrt(2) * P['incertitude_cdg_xy'])),
    'desalignement_cardan_Nm': float(T_h * l * 0.5 * P['servo_jeu']),
    'reaction_cardan_acc_max_Nm': float(P['inertie_mobile_x'] * P['servo_acc_max']),
    'couple_lacet_10pc_Nm': float(0.2 * jnp.sum(inf0['Q'])),
    'cardan_trim_deg': deg(np.asarray(eq0['y'][2:4])).tolist(),
}
out['budget_statique'] = budget
print('budget', json.dumps(budget, indent=1))

vit = np.arange(0.0, 20.01, 0.5)
trims = {}
for nom, kw in CONFIGS.items():
    p = avec(P, **kw)
    trims[nom] = {}
    for dn, d in (('x', (1.0, 0.0, 0.0)), ('y', (0.0, 1.0, 0.0)), ('diag', (1.0, 1.0, 0.0))):
        r = li.equilibres_vent(p, vit, direction=d)
        V = [e['V'] for e in r if e['ok']]
        dc = [deg(e['cardan']) for e in r if e['ok']]
        incl = [deg(float(dy.inclinaison(e['eq']['q0']))) for e in r if e['ok']]
        gaz = [np.asarray(e['eq']['y'][6:8]).tolist() for e in r if e['ok']]
        vmax = max([e['V'] for e in r if e['commandable']], default=0.0)
        trims[nom][dn] = dict(V=V, cardan_deg=dc, inclinaison_deg=incl, gaz=gaz, V_max_commandable=vmax)
    print('%-28s vent constant max (cardan <= 15°) : x %.1f  y %.1f  diag %.1f m/s' % (
        nom, trims[nom]['x']['V_max_commandable'], trims[nom]['y']['V_max_commandable'], trims[nom]['diag']['V_max_commandable']))
out['equilibres_vent'] = trims

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for nom in CONFIGS:
    t = trims[nom]['x']
    ax[0].plot(t['V'], t['cardan_deg'], label=nom)
    ax[1].plot(t['V'], t['inclinaison_deg'], label=nom)
ax[0].axhline(15, color='k', ls='--', lw=0.8)
ax[0].text(0.3, 15.4, 'course de commande 15°', fontsize=8)
ax[0].set_xlabel('vent constant (m/s), selon x'); ax[0].set_ylabel('cardan à l\'équilibre (°)')
ax[1].set_xlabel('vent constant (m/s), selon x'); ax[1].set_ylabel('inclinaison à l\'équilibre (°)')
ax[0].legend(fontsize=7); ax[0].grid(alpha=0.3); ax[1].grid(alpha=0.3)
fig.suptitle('Vol stationnaire dans un vent constant : cardan et inclinaison d\'équilibre')
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'b_equilibre_vent.png'), dpi=130); plt.close(fig)

# ================================================================== 2. linéaire : pôles, marge de retard
A, B = li.lineariser(P, eq0)
ev = np.linalg.eigvals(A)
out['poles_boucle_ouverte'] = sorted([[float(e.real), float(e.imag)] for e in ev], key=lambda c: -c[0])
ctrl = lqr.concevoir(P)
Ad, Bd = lqr.discretiser(A, B, 0.01)


def rayon_spectral_retard(K, nd_conc, nd_reel, n=18):
    """Boucle fermée linéaire discrète : contrôleur conçu pour nd_conc registres, cardan réellement retardé de nd_reel."""
    m = 4
    N = max(nd_conc, nd_reel)
    na = n + 2 * N
    Acl = np.zeros((na, na))
    Acl[:n, :n] = Ad
    Kx, Kd = np.asarray(K[:, :n]), np.asarray(K[:, n:])
    # commande u = -Kx z - Kd reg[0:nd_conc]
    U = np.zeros((m, na)); U[:, :n] = -Kx
    for k in range(nd_conc):
        U[:, n + 2 * k:n + 2 * k + 2] = -Kd[:, 2 * k:2 * k + 2]
    Acl[:n] += Bd[:, 2:] @ U[2:]
    if nd_reel == 0:
        Acl[:n] += Bd[:, :2] @ U[:2]
    else:
        Acl[:n, n + 2 * (nd_reel - 1):n + 2 * nd_reel] += Bd[:, :2]
    if N > 0:                      # registres d'attente des commandes de cardan
        Acl[n:n + 2] = U[:2]
    for k in range(1, N):
        Acl[n + 2 * k:n + 2 * k + 2, n + 2 * (k - 1):n + 2 * k] = np.eye(2)
    return float(np.max(np.abs(np.linalg.eigvals(Acl))))


marge = []
for nd_reel in range(0, 16):
    marge.append(rayon_spectral_retard(ctrl['K'], ctrl['nd'], nd_reel))
nd_lim = next((k for k, r in enumerate(marge) if r >= 1.0), None)
out['lqr'] = dict(retard_conception_ticks=ctrl['nd'], dt=0.01, rayon_spectral_vs_retard_reel=marge,
                  retard_instable_ms=None if nd_lim is None else nd_lim * 10.0)
print('LQR : retard servo réel conduisant à l\'instabilité :', nd_lim, 'ticks de 10 ms (conception :', ctrl['nd'], ')')
# même chose pour un LQR conçu SANS modèle du retard
ctrl0 = lqr.concevoir(P, retard_ticks=0)
marge0 = [rayon_spectral_retard(ctrl0['K'], 0, k) for k in range(0, 16)]
nd_lim0 = next((k for k, r in enumerate(marge0) if r >= 1.0), None)
out['lqr_sans_modele_retard'] = dict(rayon_spectral_vs_retard_reel=marge0, retard_instable_ms=None if nd_lim0 is None else nd_lim0 * 10.0)
print('LQR conçu sans retard : instable à', nd_lim0, 'ticks')

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
e = np.array(out['poles_boucle_ouverte'])
ax[0].scatter(e[:, 0], e[:, 1], marker='x')
ax[0].axvline(0, color='k', lw=0.8); ax[0].set_xlim(-45, 5)
ax[0].set_xlabel('Re (1/s)'); ax[0].set_ylabel('Im (rad/s)')
ax[0].set_title('Pôles en boucle ouverte (stationnaire), zoom ; %d hors champ' % np.sum(e[:, 0] < -45), fontsize=9)
ax[0].grid(alpha=0.3)
ax[1].plot(np.arange(16) * 10, marge, 'o-', label='LQR avec modèle du retard (%d ms)' % (ctrl['nd'] * 10))
ax[1].plot(np.arange(16) * 10, marge0, 's-', label='LQR sans modèle du retard')
ax[1].axhline(1, color='k', ls='--', lw=0.8)
ax[1].set_xlabel('retard réel du servo (ms)'); ax[1].set_ylabel('rayon spectral en boucle fermée')
ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'b_poles_marge_retard.png'), dpi=130); plt.close(fig)

# ================================================================== 3. Monte-Carlo en boucle fermée
N_MC = 512 if RAPIDE else 2048
T_SIM = 15.0
H = 10.0


def mc(nom_cfg, overrides, vent_moyen, sigma, rafale, n=N_MC, seed=0, retard_servo=None):
    """Tenue de position (0, 0, H) avec le LQR conçu pour la configuration nominale de `overrides`."""
    p_conc = avec(P, **overrides)
    if retard_servo is not None:
        p_conc = avec(p_conc, servo_retard=retard_servo)
    c = lqr.concevoir(p_conc)
    cfg = E.Config(t_max=T_SIM, xy_max=1.0, z_min=H - 0.5, z_max=H + 0.5, v_max=0.5, incl_max_deg=5.0, om_max=0.1,
                   vent_moyen_max=vent_moyen, vent_sigma_echelle=sigma, rafale_max=rafale, randomiser=True)
    n_pas = int(T_SIM / cfg.dt)

    def un(key):
        kp, kr = jax.random.split(key)
        pr = params.tirer(kp, P, PL, 1.0)
        for k, v in overrides.items():
            pr[k] = jnp.asarray(v, jnp.float32) if not callable(v) else v(pr)
        if retard_servo is not None:
            pr['servo_retard'] = jnp.float32(retard_servo)
        pr['vent_sigma'] = jnp.float32(1.0)          # sigma absolu = vent_sigma_echelle
        e, _ = E.reset(kr, cfg, P, PL, p_fixe=pr)
        # vent moyen d'intensité EXACTE vent_moyen (direction aléatoire)
        vm = jnp.linalg.norm(e.vent_moyen[0:2]) + 1e-9
        e = e._replace(vent_moyen=e.vent_moyen * (vent_moyen / vm))
        att0 = jnp.tile(c['eq']['u'][None, 0:2], (c['nd'], 1))

        def corps(cr, _):
            e, att, mort, m = cr
            u, att = lqr.loi(c, e.x, att, (0.0, 0.0, H))
            a = jnp.concatenate([u[0:2] / pr['cardan_course_cmd'], u[2:4]])
            e2, obs, r, fini, info = E.step(e, a, cfg)
            incl = info['inclinaison']
            err = jnp.linalg.norm(e2.x[0:3] - jnp.array([0.0, 0.0, H]))
            echec = (incl > np.radians(60.0)) | (err > 10.0) | (info['n_contact'] > 0) | ~jnp.all(jnp.isfinite(e2.x))
            mort2 = mort | echec
            vivant = ~mort2
            m = dict(incl_max=jnp.maximum(m['incl_max'], jnp.where(vivant, incl, 0.0)),
                     err2=m['err2'] + jnp.where(vivant, err ** 2, 0.0),
                     err_max=jnp.maximum(m['err_max'], jnp.where(vivant, err, 0.0)),
                     sat=m['sat'] + jnp.where(vivant, jnp.any(jnp.abs(a[0:2]) >= 0.999).astype(jnp.float32), 0.0),
                     n=m['n'] + vivant.astype(jnp.float32))
            e2 = jax.tree_util.tree_map(lambda nw, od: jnp.where(mort, od, nw), e2, e)
            return (e2, att, mort2, m), None

        m0 = dict(incl_max=jnp.zeros(()), err2=jnp.zeros(()), err_max=jnp.zeros(()), sat=jnp.zeros(()), n=jnp.zeros(()))
        (e, _, mort, m), _ = jax.lax.scan(corps, (e, att0, jnp.zeros((), bool), m0), None, length=n_pas)
        return mort, m

    t0 = time.time()
    mort, m = jax.jit(jax.vmap(un))(jax.random.split(jax.random.PRNGKey(seed), n))
    mort = np.asarray(mort)
    m = {k: np.asarray(v) for k, v in m.items()}
    ok = ~mort
    taux = mort.mean()
    se = np.sqrt(max(taux * (1 - taux), 1e-12) / n)
    r = dict(config=nom_cfg, vent_moyen=vent_moyen, sigma=sigma, rafale=rafale, retard_servo=retard_servo, n=n,
             taux_echec=float(taux), ic95=[float(max(0, taux - 1.96 * se)), float(min(1, taux + 1.96 * se))],
             incl_max_med_deg=float(deg(np.median(m['incl_max'][ok]))) if ok.any() else None,
             incl_max_p95_deg=float(deg(np.percentile(m['incl_max'][ok], 95))) if ok.any() else None,
             err_rms_med_m=float(np.median(np.sqrt(m['err2'][ok] / m['n'][ok]))) if ok.any() else None,
             err_max_p95_m=float(np.percentile(m['err_max'][ok], 95)) if ok.any() else None,
             frac_sat_moy=float(np.mean(m['sat'][ok] / m['n'][ok])) if ok.any() else None, duree_s=time.time() - t0)
    print('  %-26s vent %4.1f sigma %3.1f rafale %4.1f retard %s : échec %5.1f %% [%4.1f-%4.1f], incl p95 %s°, sat %s' % (
        nom_cfg, vent_moyen, sigma, rafale, retard_servo, 100 * taux, 100 * r['ic95'][0], 100 * r['ic95'][1],
        None if r['incl_max_p95_deg'] is None else round(r['incl_max_p95_deg'], 1),
        None if r['frac_sat_moy'] is None else round(r['frac_sat_moy'], 3)), flush=True)
    return r


resultats = []
# (a) intensité du vent (moyen + turbulence sigma = 0,25 x moyen + rafale = moyen) : configuration par configuration
niveaux = [0.0, 3.0, 6.0, 8.0, 10.0, 12.0] if not RAPIDE else [0.0, 6.0, 10.0]
cfgs_mc = ['nominale', 'sans ailerons', 'ailerons x2', 'traînée hélices au CdG', 'CdG -3 cm', 'CdG +3 cm']
for nom in cfgs_mc:
    for W in niveaux:
        resultats.append(mc(nom, CONFIGS[nom], W, max(0.25 * W, 0.0), W * 0.5))
# (b) retard des servos (configuration nominale, vent 6 m/s)
for rs in ([0.015, 0.03, 0.05, 0.07, 0.09] if not RAPIDE else [0.015, 0.05]):
    resultats.append(mc('nominale', {}, 6.0, 1.5, 3.0, retard_servo=rs))
# (c) rafales seules (vent moyen 2 m/s), amplitude croissante
for G in ([0.0, 4.0, 8.0, 12.0, 16.0] if not RAPIDE else [0.0, 8.0]):
    resultats.append(mc('nominale', {}, 2.0, 0.5, G))
out['monte_carlo'] = dict(n=N_MC, duree_s=T_SIM, controleur='LQR état vrai 100 Hz (retard servo modélisé)', resultats=resultats)

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
for nom in cfgs_mc:
    rr = [r for r in resultats if r['config'] == nom and r['retard_servo'] is None and r['vent_moyen'] in niveaux
          and abs(r['rafale'] - 0.5 * r['vent_moyen']) < 1e-6]
    ax[0].errorbar([r['vent_moyen'] for r in rr], [100 * r['taux_echec'] for r in rr],
                   yerr=[[100 * (r['taux_echec'] - r['ic95'][0]) for r in rr], [100 * (r['ic95'][1] - r['taux_echec']) for r in rr]],
                   marker='o', capsize=2, label=nom)
ax[0].set_xlabel('vent moyen W (m/s) ; turbulence σ = W/4 ; rafale ≤ W/2'); ax[0].set_ylabel('échecs (%)')
ax[0].legend(fontsize=7); ax[0].grid(alpha=0.3); ax[0].set_title('Tenue en stationnaire (LQR, 15 s)', fontsize=9)
rr = [r for r in resultats if r['retard_servo'] is not None]
ax[1].errorbar([1000 * r['retard_servo'] for r in rr], [100 * r['taux_echec'] for r in rr],
               yerr=[[100 * (r['taux_echec'] - r['ic95'][0]) for r in rr], [100 * (r['ic95'][1] - r['taux_echec']) for r in rr]], marker='o', capsize=2)
ax[1].set_xlabel('retard des servos (ms) [LQR reconçu]'); ax[1].set_ylabel('échecs (%)'); ax[1].grid(alpha=0.3)
ax[1].set_title('Vent 6 m/s, σ 1,5 m/s, rafale ≤ 3 m/s', fontsize=9)
rr = [r for r in resultats if r['config'] == 'nominale' and r['vent_moyen'] == 2.0 and r['retard_servo'] is None]
ax[2].errorbar([r['rafale'] for r in rr], [100 * r['taux_echec'] for r in rr],
               yerr=[[100 * (r['taux_echec'] - r['ic95'][0]) for r in rr], [100 * (r['ic95'][1] - r['taux_echec']) for r in rr]], marker='o', capsize=2, label='échecs (%)')
ax2 = ax[2].twinx()
ax2.plot([r['rafale'] for r in rr], [r['incl_max_p95_deg'] or np.nan for r in rr], 'r--s', label='inclinaison max p95 (°)')
ax2.set_ylabel('inclinaison max, 95e centile (°)', color='r')
ax[2].set_xlabel('amplitude max de la rafale 1 - cos (m/s)'); ax[2].set_ylabel('échecs (%)'); ax[2].grid(alpha=0.3)
ax[2].set_title('Rafales (vent moyen 2 m/s)', fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'b_monte_carlo_stabilite.png'), dpi=130); plt.close(fig)

json.dump(out, open(os.path.join(RES, 'stabilite.json'), 'w'), indent=1, ensure_ascii=False, default=float)
print('écrit', os.path.join(RES, 'stabilite.json'))
