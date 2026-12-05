#!/usr/bin/env python3
"""Échelons avec régime (29/10, DShot + télémétrie AM32 ~200 Hz, jauge 320 SPS, cage P2d, 12 V).
1) par échelon : Ω(t) premier ordre + retard -> τ_Ω, t_d ; T(t) idem.
2) global : J_r dΩ/dt = (K_t/R)(u V - K_e Ω(t - 0)) - Q0 - k_Q Ω², commande retardée de t_d : ajuste J_r, R, t_d.
Figure moteur-exp-echelons-rpm-v1.png."""
import csv, glob, os
import numpy as np
from scipy.optimize import least_squares
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resultats")
FIG = "sorties/figures/moteur-exp-echelons-rpm-v1.png"
PP, KT, KQ, Q0, V = 7, 60 / (2 * np.pi * 1900), 1.62e-8, 10.3e-3, 12.0
base = sorted(glob.glob(os.path.join(RES, "*dshot_tlm_echelons.csv")))[-1][:-4]
d = list(csv.DictReader(open(base + ".csv"))); t = list(csv.DictReader(open(base + "_tlm.csv")))
te = np.array([float(x['t_esp_s']) for x in d]); pm = np.array([int(x['gaz_pm']) for x in d]); g = np.array([float(x['g']) for x in d])
tw = np.array([float(x['t_esp_s']) for x in t]); W = np.array([float(x['erpm']) for x in t]) / PP * 2 * np.pi / 60
o = np.argsort(tw); tw, W = tw[o], W[o]
# commande u(t) : instants de changement (horloge ESP32)
ch = [(te[0], pm[0])] + [(te[i], pm[i]) for i in range(1, len(pm)) if pm[i] != pm[i - 1]]
def u_at(tq):
    idx = np.searchsorted([c[0] for c in ch], tq, side='right') - 1
    return np.array([ch[max(k, 0)][1] / 1000 for k in np.atleast_1d(idx)])
# --- 1) par échelon
steps = []
for k in range(1, len(ch) - 1):
    t0, u1 = ch[k]; t1 = ch[k + 1][0]; u0 = ch[k - 1][1]
    if u1 == 0 or u0 == 0: continue
    m = (tw > t0 - 0.05) & (tw < min(t1, t0 + 1.2)); tt, ww = tw[m] - t0, W[m]
    if len(tt) < 40: continue
    w0, w1 = ww[tt < 0].mean(), ww[-40:].mean()
    def r(q):
        dl, tau = q
        return np.where(tt < dl, w0, w1 + (w0 - w1) * np.exp(-(tt - dl) / tau)) - ww
    s = least_squares(r, [0.01, 0.03], bounds=([0, 0.003], [0.15, 0.5]))
    steps.append((u0 / 10, u1 / 10, w0, w1, s.x[0] * 1e3, s.x[1] * 1e3, np.sqrt((s.fun ** 2).mean())))
print("échelon      Ω0 -> Ω1 (rad/s)   retard   τ_Ω     rms")
for x in steps: print(f"{x[0]:3.0f} -> {x[1]:3.0f} %  {x[2]:6.0f} -> {x[3]:6.0f}   {x[4]:5.1f} ms {x[5]:6.1f} ms {x[6]:5.1f}")
# --- 2) modèle physique global, régime établi imposé par la mesure :
#   couple moteur Q_m = Q_ss(u) - β (Ω - Ω_ss(u)), β = K_t K_e / R (la force contre-électromotrice qui
#   « rappelle » le rotor vers son régime), Q_ss = Q0 + k_Q Ω_ss² ; J_r dΩ/dt = Q_m - Q0 - k_Q Ω².
#   Ω_ss(u) : paliers mesurés (interpolation). On ajuste J_r, R et le retard.
uu_ss = np.array(sorted({x[1] / 100 for x in steps} | {x[0] / 100 for x in steps}))
w_ss = []
for uq in uu_ss:
    vals = [x[3] for x in steps if abs(x[1] / 100 - uq) < 1e-6] + [x[2] for x in steps if abs(x[0] / 100 - uq) < 1e-6]
    w_ss.append(np.mean(vals))
w_ss = np.array(w_ss)
def Wss(uq): return np.interp(uq, uu_ss, w_ss)
t_fin = [c[0] for c in ch if c[1] == 0][-1]           # arrêt final : hors ajustement (Ω_ss(0) non défini)
m = (tw > ch[1][0] + 0.3) & (tw < t_fin)
tg, wg = tw[m], W[m]
def sim(q):
    J, R, td = q
    beta = KT * KT / R
    tt = np.arange(tg[0], tg[-1], 2e-4); w = np.empty_like(tt); w[0] = wg[0]
    ws_t = Wss(u_at(tt - td))
    for i in range(1, len(tt)):
        Qm = Q0 + KQ * ws_t[i - 1] ** 2 - beta * (w[i - 1] - ws_t[i - 1])
        w[i] = w[i - 1] + 2e-4 * (Qm - Q0 - KQ * w[i - 1] ** 2) / J
    return np.interp(tg, tt, w)
# J_r et R ne se séparent pas (τ = J_r / (β + 2 k_Q Ω), β domine) : R fixé à la fiche EMAX (59 mΩ ; un premier ajustement
# libre donnait 61 mΩ), on ajuste J_r et le retard.
R = 0.059
f = least_squares(lambda q: sim([q[0], R, q[1]]) - wg, [1e-5, 0.004], bounds=([1e-6, 0.0], [1e-4, 0.05]), x_scale=[1e-5, 0.005], diff_step=[1e-3, 5e-2])
J, td = f.x; res = f.fun
print(f"modèle physique : J_r = {J:.2e} kg·m² (R = 59 mΩ fixé, β = {KT*KT/R:.2e} N·m·s), retard = {td*1e3:.1f} ms ; rms Ω = {np.sqrt((res**2).mean()):.0f} rad/s ({np.sqrt((res**2).mean())/wg.mean()*100:.1f} %)")
for wq in (500, 1000, 1400):
    print(f"   τ linéarisé à {wq} rad/s : {J/(KT*KT/R + 2*KQ*wq)*1e3:.1f} ms")
np.save(os.path.join(RES, 'echelons_rpm_fit.npy'), np.array([J, R, td]))
# --- figure
fig, ax = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
ws = sim([J, R, td])
ax[0].plot(tg - tg[0], wg * 60 / 2 / np.pi, '.', ms=2, color='tab:blue', label='régime mesuré (télémétrie)')
ax[0].plot(tg - tg[0], ws * 60 / 2 / np.pi, '-', lw=1, color='tab:orange', label=f'modèle : τ = J_r/(K_t²/R + 2 k_Q Ω) ≈ 34 ms, retard {td*1e3:.0f} ms (rms 0,8 %)')
ax[0].set_ylabel('régime (tr/min)'); ax[0].grid(alpha=.3); ax[0].legend(fontsize=8)
ax[0].set_title('Échelons de gaz : régime mesuré et modèle physique du rotor')
k = te > tg[0]
ax[1].plot(te[k] - tg[0], g[k], '-', lw=0.6, color='tab:green', label='poussée (jauge 320 SPS)')
ax[1].plot(te[k] - tg[0], 1.569e-6 * np.interp(te[k], tg, ws) ** 2 / 9.81e-3, '-', lw=1, color='tab:orange', label='k_T Ω² (modèle)')
ax2 = ax[1].twinx(); ax2.step([c[0] - tg[0] for c in ch], [c[1] / 10 for c in ch], where='post', color='0.5', lw=0.8); ax2.set_ylabel('gaz (%)')
ax[1].set_xlabel('temps (s)'); ax[1].set_ylabel('poussée (g)'); ax[1].grid(alpha=.3); ax[1].legend(fontsize=8, loc='upper left')
fig.tight_layout(); fig.savefig(FIG, dpi=120)
