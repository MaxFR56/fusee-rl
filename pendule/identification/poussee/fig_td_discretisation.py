#!/usr/bin/env python3
"""Figure : où agit t_d et comment se fait la discrétisation (un échelon 45 -> 60 %, 29/10).
Sortie moteur-td-discretisation-v1.png."""
import os, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "analyse_echelons_rpm.py")).read()
exec(src.split("# --- 1) par échelon")[0])
KTq, R, KQ_, Q0_ = KT, 0.059, KQ, Q0
J, _, td = np.load(os.path.join(RES, 'echelons_rpm_fit.npy'))
tk = [c[0] for c in ch if c[1] == 600][0]                         # ordre 45 -> 60 %
Wss = {0.45: 1036.0, 0.60: 1321.0}
Uss = {u: KTq * w + R / KTq * (Q0_ + KQ_ * w * w) for u, w in Wss.items()}
h = 2e-4
def simule(Jr, tdq, t_fin=0.16, t_deb=-0.004):
    t = np.arange(t_deb, t_fin, h); w = np.empty_like(t); w[0] = Wss[0.45]; U = np.where(t >= tdq - 1e-9, Uss[0.60], Uss[0.45])
    for n in range(len(t) - 1):
        w[n + 1] = w[n] + h / Jr * (KTq / R * (U[n] - KTq * w[n]) - Q0_ - KQ_ * w[n] ** 2)
    return t, U, w
m = (tw > tk - 0.01) & (tw < tk + 0.16)
fig, ax = plt.subplots(2, 2, figsize=(13, 7), gridspec_kw=dict(height_ratios=[1, 2]), sharex='col')
for col, (t_fin, zoom) in enumerate([(0.16, False), (0.0075, True)]):
    t, U, w = simule(J, td, t_fin=t_fin, t_deb=-0.004 if zoom else -0.01)
    a = ax[0, col]
    a.step(np.r_[t[0], 0, t[-1]] * 1e3, [45, 60, 60], where='post', color='0.45', lw=1.2, label='consigne envoyée $u$ (%)')
    a2 = a.twinx(); a2.step(t * 1e3, U, where='post', color='tab:purple', lw=1.5, label='tension vue par le moteur $U(t;t_d)$')
    a2.set_ylabel('$U$ (V)', color='tab:purple'); a2.set_ylim(5.2, 7.4); a.set_ylim(40, 65); a.set_ylabel('$u$ (%)', color='0.45')
    a.annotate('', xy=(td * 1e3, 52), xytext=(0, 52), arrowprops=dict(arrowstyle='<->', color='tab:red'))
    a.text(td * 1e3 / 2, 54, '$t_d$', color='tab:red', ha='center', fontsize=11)
    h1, l1 = a.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels(); a.legend(h1 + h2, l1 + l2, fontsize=7, loc='lower right')
    a.set_title('zoom sur les premiers pas (un point = un pas $h$ = 0,2 ms)' if zoom else 'échelon 45 → 60 % (ordre envoyé à $t_k$ = 0)', fontsize=10)
    b = ax[1, col]
    b.axvspan(t[0] * 1e3, 0, color='0.93'); b.axvspan(0, td * 1e3, color='#fde2e2'); b.axvspan(td * 1e3, t[-1] * 1e3, color='#e3f2e3')
    if zoom:
        b.plot(t * 1e3, w, 'o-', ms=4, color='tab:orange', lw=1, label='$\\Omega_{\\rm sim,n}$ (Euler)')
        b.text(-3.8, w[0] + 6, 'avant $t_k+t_d$ :\n$U=U_{ss}(45\\,\\%%)$ = %s V\n$\\dot\\Omega$ = 0 : régime constant' % ('%.2f' % Uss[0.45]).replace('.', ','), fontsize=8)
        b.text(td * 1e3 + 0.3, w[0] + 6, 'après $t_k+t_d$ : $U=U_{ss}(60\\,\\%%)$ = %s V\n$\\Omega_{n+1}=\\Omega_n+\\frac{h}{J_r}[\\frac{K_t}{R}(U-K_e\\Omega_n)-Q_0-k_Q\\Omega_n^2]$\n≈ +1,7 rad/s par pas au début' % ('%.2f' % Uss[0.60]).replace('.', ','), fontsize=8)
        b.set_ylim(w[0] - 3, w[0] + 25)
    else:
        b.plot((tw[m] - tk) * 1e3, W[m], 'o', ms=3, color='tab:blue', label='$\\Omega_{\\rm mes}$ (télémétrie, ~5 ms)')
        b.plot(t * 1e3, w, '-', color='tab:orange', lw=1.8, label=f'$\\Omega_{{\\rm sim}}$ : $J_r$ = 1,59·10⁻⁵, $t_d$ = 2,6 ms')
        t2, _, w2 = simule(2 * J, td); b.plot(t2 * 1e3, w2, '--', color='tab:red', lw=1, label='$\\Omega_{\\rm sim}$ avec $J_r$ × 2 (montée plus lente)')
        t3, _, w3 = simule(J, td + 0.010); b.plot(t3 * 1e3, w3, '--', color='tab:green', lw=1, label='$\\Omega_{\\rm sim}$ avec $t_d$ + 10 ms (montée décalée)')
    b.set_xlabel('temps après l\'ordre (ms)'); b.set_ylabel('Ω (rad/s)'); b.legend(fontsize=7, loc='lower right'); b.grid(alpha=.3)
fig.tight_layout(); fig.savefig("sorties/figures/moteur-td-discretisation-v1.png", dpi=120)
print(Uss, J, td)
