#!/usr/bin/env python3
"""Figures de validation du simulateur (docs/figures/b_validation.png, b_debit_gpu.png)
et chiffres associés (experiences/resultats_b/validation.json)."""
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
from fusee_rl import simulation as S

RAC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(RAC, 'docs', 'figures')
RES = os.path.join(RAC, 'experiences', 'resultats_b')
os.makedirs(FIG, exist_ok=True); os.makedirs(RES, exist_ok=True)
P, PL, SOURCE = params.charger()
DT = 0.002
Z3 = jnp.zeros(3)
out = dict(source_params=SOURCE)


def avec(**kw):
    q = dict(P)
    for k, v in kw.items():
        q[k] = jnp.asarray(v, jnp.float32)
    return q


def trajectoire(x0, u, p, n, vent=Z3, pas=1):
    def corps(x, _):
        x = dy.pas_rk4(x, u, vent, p, DT)
        return x, x
    _, xs = jax.jit(lambda x: jax.lax.scan(corps, x, None, length=n))(x0)
    return np.asarray(xs)[::pas]


fig, ax = plt.subplots(3, 3, figsize=(15, 12))
ax = ax.ravel()

# 1. chute libre
p = avec(rho_air=0.0, c_ram=0.0)
x0 = dy.etat_initial(pos=(0.0, 0.0, 50.0), vel=(1.0, 0.0, 3.0), om=(0.3, -0.2, 0.1))
xs = trajectoire(x0, jnp.zeros(4), p, 1500)
t = DT * np.arange(1, 1501)
z_th = 50 + 3 * t - 0.5 * float(P['gravite']) * t ** 2
ax[0].semilogy(t, np.abs(xs[:, 2] - z_th) + 1e-9, label='|z - z_théorique|')
ax[0].semilogy(t, np.abs(xs[:, 5] - (3 - float(P['gravite']) * t)) + 1e-9, label='|v_z - v_théorique|')
ax[0].set_title('Chute libre (sans air) : erreur RK4 float32', fontsize=9); ax[0].set_xlabel('t (s)'); ax[0].legend(fontsize=8)
out['chute_libre_err_max_m'] = float(np.max(np.abs(xs[:, 2] - z_th)))

# 2. énergie et moment cinétique (sans poussée ni frottement)
p = avec(rho_air=0.0, c_ram=0.0, J_rotor=0.0, inertie_mobile_x=0.0, inertie_mobile_y=0.0)
x0 = dy.etat_initial(pos=(0.0, 0.0, 200.0), vel=(2.0, 0.0, 30.0), om=(1.5, -2.0, 6.0),
                     q=tuple(np.asarray(dy.quat_axe_angle(jnp.array([1.0, 2.0, 0.5]), 0.7))))
xs = trajectoire(x0, jnp.zeros(4), p, 5000)
En = np.array([float(dy.energie_mecanique(jnp.asarray(x), p)) for x in xs[::25]])
L = np.array([np.asarray(dy.quat_rot(jnp.asarray(x[6:10])) @ (p['inertie_cdg'] @ jnp.asarray(x[10:13]))) for x in xs[::25]])
L0 = np.asarray(dy.quat_rot(x0[6:10]) @ (p['inertie_cdg'] @ x0[10:13]))
E0 = float(dy.energie_mecanique(x0, p))
tt = DT * 25 * np.arange(1, len(En) + 1)
ax[1].plot(tt, (En - E0) / E0, label='(E - E0)/E0')
ax[1].plot(tt, np.linalg.norm(L - L0, axis=1) / np.linalg.norm(L0), label='|L - L0|/|L0| (repère monde)')
ax[1].set_title('Sans poussée ni frottement : conservation', fontsize=9); ax[1].set_xlabel('t (s)'); ax[1].legend(fontsize=8)
out['energie_derive_rel_10s'] = float(np.max(np.abs(En - E0) / E0))
out['moment_cinetique_derive_rel_10s'] = float(np.max(np.linalg.norm(L - L0, axis=1) / np.linalg.norm(L0)))

# 3. norme du quaternion : avec et sans renormalisation
x0 = dy.etat_initial(pos=(0.0, 0.0, 30.0), om=(5.0, -3.0, 10.0), w=(2100.0, 2150.0))
u = jnp.array([0.2, -0.2, 0.6, 0.6])
xs = trajectoire(x0, u, P, 5000)
def rk4_brut(x, _):
    k1 = dy.derivee(x, u, Z3, P); k2 = dy.derivee(x + 0.5 * DT * k1, u, Z3, P)
    k3 = dy.derivee(x + 0.5 * DT * k2, u, Z3, P); k4 = dy.derivee(x + DT * k3, u, Z3, P)
    x = x + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return x, x
_, xb = jax.jit(lambda x: jax.lax.scan(rk4_brut, x, None, length=5000))(x0)
t = DT * np.arange(1, 5001)
ax[2].semilogy(t, np.abs(np.linalg.norm(xs[:, 6:10], axis=1) - 1) + 1e-12, label='avec renormalisation')
ax[2].semilogy(t, np.abs(np.linalg.norm(np.asarray(xb)[:, 6:10], axis=1) - 1) + 1e-12, label='RK4 brut')
ax[2].set_title('| |q| - 1 | (rotation rapide, ω ≈ 12 rad/s)', fontsize=9); ax[2].set_xlabel('t (s)'); ax[2].legend(fontsize=8)
out['quaternion_ecart_max'] = float(np.max(np.abs(np.linalg.norm(xs[:, 6:10], axis=1) - 1)))

# 4. stationnaire : boucle ouverte (mode instable) vs LQR, avec une petite perturbation
eq = li.equilibre(P)
A, B = li.lineariser(P, eq)
lam = np.max(np.linalg.eigvals(A).real)
x0 = eq['x'].at[3].set(0.05)          # 5 cm/s de vitesse latérale
xs = trajectoire(x0, eq['u'], P, 1500)
t = DT * np.arange(1, 1501)
ax[3].semilogy(t, np.linalg.norm(xs[:, 0:2] - np.asarray(eq['x'][0:2]), axis=1) + 1e-9, label='boucle ouverte |Δxy|')
ax[3].semilogy(t, 0.05 / lam * np.exp(lam * t) * 0.5, 'k--', lw=0.8, label='∝ exp(%.2f t) (pôle linéarisé)' % lam)
ctrl = lqr.concevoir(P)
cfg = E.Config(randomiser=False, bruit=False, vent_moyen_max=0.0, vent_sigma_echelle=0.0, t_max=10)
e0, _ = E.reset(jax.random.PRNGKey(0), cfg, P, PL)
e0 = e0._replace(x=x0)
_, tr = jax.jit(lambda e: S.boucle_lqr(e, ctrl, cfg, 300, cible=(0.0, 0.0, 10.0)))(e0)
xl = np.asarray(tr['x'])
ax[3].semilogy(cfg.dt * np.arange(1, 301), np.linalg.norm(xl[:, 0:2], axis=1) + 1e-9, label='LQR (100 Hz, retards)')
ax[3].set_title('Stationnaire à l\'équilibre, v_x0 = 5 cm/s', fontsize=9); ax[3].set_xlabel('t (s)'); ax[3].legend(fontsize=7)
ax[3].set_ylim(1e-5, 10)
out['pole_instable_stationnaire'] = float(lam)

# 5. réponse indicielle du cardan (commande 0 -> 10°) via l'environnement (retard du bus inclus)
cfg1 = E.Config(randomiser=False, bruit=False, vent_moyen_max=0.0, vent_sigma_echelle=0.0, n_sous=1)
e, _ = E.reset(jax.random.PRNGKey(1), cfg1, P, PL)
e = e._replace(x=eq['x'])
_, g0 = E.gaz_stationnaire(P)
a = jnp.concatenate([jnp.array([10.0 / 15.0, 0.0]), eq['u'][2:4]])
st = jax.jit(lambda e: E.step(e, a, cfg1)[0])
d = []
for _ in range(60):
    e = st(e); d.append(float(np.degrees(e.x[dy.ID][0])))
t = DT * np.arange(1, 61) * 1000
ax[4].plot(t, d, label='cardan (modèle)')
ax[4].axvline(1000 * float(P['servo_retard']), color='k', ls=':', lw=0.8, label='retard bus %.0f ms' % (1000 * float(P['servo_retard'])))
ax[4].axhline(10, color='k', ls='--', lw=0.8)
ax[4].set_title('Cardan : échelon 10° (retard, vitesse max %.0f°/s, τ)' % np.degrees(float(P['servo_vitesse_max'])), fontsize=9)
ax[4].set_xlabel('t (ms)'); ax[4].set_ylabel('°'); ax[4].legend(fontsize=8)
out['cardan_t90_ms'] = float(t[np.argmax(np.array(d) > 9.0)])

# 6. moteurs : échelon de gaz 0,45 -> 0,75 (poussée totale)
p = P
x = eq['x']
u0 = eq['u'].at[2:4].set(jnp.array([0.45, 0.46]))
for _ in range(500):
    x = dy.pas_rk4(x, u0, Z3, p, DT)
x = x.at[0:6].set(eq['x'][0:6]).at[6:10].set(jnp.array([1.0, 0, 0, 0])).at[10:13].set(0.0)
u1 = eq['u'].at[2:4].set(jnp.array([0.75, 0.77]))
Ts = []
for k in range(150):
    if k >= int(round(float(P['retard_moteur']) / DT)):
        x = dy.pas_rk4(x, u1, Z3, p, DT)
    else:
        x = dy.pas_rk4(x, u0, Z3, p, DT)
    Ts.append(float(jnp.sum(dy.derivee(x, u1, Z3, p, aux=True)[1]['T'])))
t = DT * np.arange(1, 151) * 1000
ax[5].plot(t, Ts)
ax[5].set_title('Poussée totale : échelon de gaz 0,45 -> 0,75 (τ_m %.0f ms, retard %.0f ms)' % (
    1000 * float(P['tau_moteur']), 1000 * float(P['retard_moteur'])), fontsize=9)
ax[5].set_xlabel('t (ms)'); ax[5].set_ylabel('N')

# 7. contact au sol : chute de 0,5 m moteurs coupés
zc = float(-P['pied_z'] + P['cdg'][2])
x0 = dy.etat_initial(pos=(0.0, 0.0, zc + 0.5))
xs = trajectoire(x0, jnp.zeros(4), P, 1000)
Fz = np.array([float(dy.derivee(jnp.asarray(x), jnp.zeros(4), Z3, P, aux=True)[1]['F_contact_w'][2]) for x in xs[::2]])
t = DT * np.arange(1, 1001)
ax[6].plot(t, 1000 * (xs[:, 2] - zc), label='hauteur des pieds (mm)')
ax6 = ax[6].twinx(); ax6.plot(t[::2], Fz / (float(P['masse']) * 9.807), 'r', lw=0.8, label='F_sol / poids')
ax6.set_ylabel('F_sol / poids', color='r')
ax[6].set_title('Chute de 0,5 m moteurs coupés (3 patins, k = %.0f N/m)' % float(P['sol_k']), fontsize=9)
ax[6].set_xlabel('t (s)'); ax[6].set_ylabel('mm'); ax[6].set_ylim(-20, 520)
out['impact_0p5m_force_max_sur_poids'] = float(Fz.max() / (float(P['masse']) * 9.807))

# 8. poussée en fonction de la vitesse axiale (avance / anneau tourbillonnaire)
w = jnp.array(eq['x'][dy.IW])
T0 = float(jnp.sum(P['kT_haut'] * P['K_obstruction'] * jnp.array([P['coax_poussee_haut'], P['coax_poussee_bas']]) * w * w))
vh = float(np.sqrt(T0 / (2 * float(P['rho_air']) * float(P['A_disque']))))
vc = np.linspace(-2.2 * vh, 1.0 * vh, 200)
fT = []
for v in vc:
    dl, it = dy.facteur_vrs(P, jnp.float32(v), jnp.float32(T0))
    fT.append(float(jnp.clip(1 - dl / (P['kp_avance'] * w[0]), 0, 1.5)))
fT = np.array(fT)
_, it = jax.vmap(lambda v: dy.facteur_vrs(P, v, jnp.float32(T0)))(jnp.asarray(vc, jnp.float32))
ax[7].plot(vc / vh, fT, label='T / T_stationnaire (régime fixe)')
ax[7].fill_between(vc / vh, fT * (1 - float(P['vrs_bruit']) * np.asarray(it)), fT * (1 + float(P['vrs_bruit']) * np.asarray(it)),
                   alpha=0.3, label='± bruit (anneau tourbillonnaire)')
ax[7].set_xlabel('V_c / v_h (V_c > 0 : montée), v_h = %.1f m/s' % vh); ax[7].legend(fontsize=8)
ax[7].set_title('Poussée et vitesse axiale (pendule en montée, Leishman en descente)', fontsize=9)
out['v_h_m_s'] = vh

# 9. équilibre en vent : polaire cardan
r = li.equilibres_vent(P, np.arange(0, 16, 0.5), direction=(1.0, 0.0, 0.0))
ax[8].plot([e['V'] for e in r if e['ok']], [np.degrees(e['cardan']) for e in r if e['ok']], 'o-', ms=3, label='cardan')
ax[8].plot([e['V'] for e in r if e['ok']], [np.degrees(float(dy.inclinaison(e['eq']['q0']))) for e in r if e['ok']], 's-', ms=3, label='inclinaison')
ax[8].axhline(15, color='k', ls='--', lw=0.8)
ax[8].set_xlabel('vent constant (m/s)'); ax[8].set_ylabel('°'); ax[8].legend(fontsize=8)
ax[8].set_title('Équilibre stationnaire dans le vent (configuration nominale)', fontsize=9)
for a_ in ax:
    a_.grid(alpha=0.3)
fig.suptitle('Validation du simulateur 6 DDL (%s)' % SOURCE, fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'b_validation.png'), dpi=120); plt.close(fig)

# 10. débit GPU
deb = []
for n in [256, 1024, 4096, 16384, 65536]:
    env = E.FuseeEnv(n=n, cfg=E.Config())
    env.reset(0)
    _, g0 = E.gaz_stationnaire(env.p_nom)
    a = jnp.asarray(np.tile(np.r_[0.0, 0.0, np.asarray(g0)], (n, 1)), jnp.float32)
    env.step(a); jax.block_until_ready(env.etat.x)
    k = max(5, int(2e6 / n))
    t0 = time.time()
    for _ in range(k):
        env.etat, *_ = env._step(env.etat, a)
    jax.block_until_ready(env.etat.x)
    dt = time.time() - t0
    deb.append(dict(n=n, pas_physiques_par_s=n * k * env.cfg.n_sous / dt, pas_commande_par_s=n * k / dt))
    print(deb[-1], flush=True)
out['debit_gpu'] = dict(gpu=str(jax.devices()[0]), mesures=deb)
fig, ax = plt.subplots(figsize=(5.5, 4))
ax.loglog([d['n'] for d in deb], [d['pas_physiques_par_s'] for d in deb], 'o-', label='pas physiques (500 Hz) / s')
ax.loglog([d['n'] for d in deb], [d['pas_commande_par_s'] for d in deb], 's-', label='pas d\'environnement (100 Hz) / s')
ax.set_xlabel('environnements en parallèle'); ax.legend(fontsize=8); ax.grid(alpha=0.3, which='both')
ax.set_title('Débit de l\'environnement complet (%s)' % jax.devices()[0].device_kind, fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'b_debit_gpu.png'), dpi=130); plt.close(fig)

json.dump(out, open(os.path.join(RES, 'validation.json'), 'w'), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
