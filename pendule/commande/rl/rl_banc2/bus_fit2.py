"""Modèle final du bus : V = V0 − R_s·I − k_lim·max(I − I_k, 0) (genou = limitation de courant de la LRS-100-12),
I rejoué en boucle fermée sur la tension prédite ; surcharge prolongée : Q̇ = I − I_cont, décrochage si Q > Q_max."""
import bus_fit as B, journaux as J, numpy as np, json, env_jax as E
from scipy.optimize import least_squares
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
p = B.p

def rejouer(d, th):
    V0, Rs, Ik, kl = th
    t = (d['usC'] - d['usC'][0]) / 1e6; g = d['gz']
    mA = np.interp(d['tC'], d['tS'], d['s_mA'])
    Ib = np.zeros_like(g); Vm = np.full_like(g, V0); tt = 0.0; o_prec = 0.0; Vc = V0
    for i in range(1, len(g)):
        dt = t[i] - t[i-1]
        xx = max(g[i] * Vc - p['tx0'], 0); T = p['sT'] * (p['tk'] * xx * xx + p['tc'] * xx)
        tt = tt + (T - tt) * (1 - np.exp(-dt / p['tau_m'])); o = np.sqrt(max(tt, 0) * p['mgr'] / E.KTH)
        Im = max((E.Q0 + E.KQ * o * o + E.J_R * (o - o_prec) / max(dt, 1e-4)) / E.KT_M, 0.0) if g[i] > 1e-3 else 0.0
        o_prec = o
        I = (E.R_EFF * Im * Im + E.KT_M * o * Im) / Vc + mA[i] / 1000
        Ib[i] = I; Vc = V0 - Rs * I - kl * max(I - Ik, 0.0); Vm[i] = Vc
    return t, g, Ib, Vm

D = {}
for n in B.NOMS:
    d = J.lire(n); V = d['V']; g = d['gz']
    Vs = np.convolve(V, np.ones(5) / 5, 'same'); Vs[:3] = V[:3]; Vs[-3:] = V[-3:]
    ar = [e[0] for e in d['ev'] if 'ARRET' in e[1]]
    fin = np.searchsorted(d['tC'], ar[0]) + 1 if ar else len(V)
    if 'E2' in n: fin = np.argmax((V < 9.0) & (g > 0.5)) - 3
    D[n] = dict(d=d, Vs=Vs, fin=fin, ar=bool(ar))

def residus(th):
    out = []
    for n, x in D.items():
        t, g, Ib, Vm = rejouer(x['d'], th)
        m = (g > 0.02); m[x['fin']:] = False
        w = np.where(Ib[m] > 9.5, 5.0, 1.0)          # poids sur les forts courants (rares)
        out.append(w * (Vm[m] - x['Vs'][m]))
    return np.concatenate(out)

if __name__ == "__main__":
    r = least_squares(residus, [11.94, 0.08, 10.5, 1.0], bounds=([11.5, 0, 8, 0], [12.5, 0.3, 13, 5]), diff_step=1e-3)
    V0, Rs, Ik, kl = r.x
    print(f"V0 {V0:.3f}  R_s {Rs*1000:.1f} mΩ  I_k {Ik:.2f} A  k_lim {kl:.3f} V/A")
    M = dict(V0=V0, R_s=Rs, I_k=Ik, k_lim=kl, journaux={})
    print(f"{'journal':22s} {'Vmin mes':>8s} {'Vmin préd':>9s} {'Imax':>5s} {'Q(9A)':>7s} {'rms':>6s}")
    fig, ax = plt.subplots(2, 3, figsize=(15, 7)); k = 0
    for n, x in D.items():
        t, g, Ib, Vm = rejouer(x['d'], r.x)
        f = x['fin']; m = (g > 0.02); m[f:] = False; m[:3] = False
        q = 0.0; Q = np.zeros_like(Ib)
        for i in range(1, f):
            q = max(q + (Ib[i] - 9.0) * (t[i] - t[i-1]), 0.0); Q[i] = q
        rms = np.sqrt(np.mean((Vm[m] - x['Vs'][m]) ** 2))
        M['journaux'][n] = dict(V_min_mes=float(x['Vs'][m].min()), V_min_brut=float(x['d']['V'][m].min()), V_min_pred=float(Vm[m].min()),
                                I_max=float(Ib[m].max()), Q_max=float(Q.max()), rms=float(rms), arret=x['ar'])
        print(f"{n:22s} {x['Vs'][m].min():8.2f} {Vm[m].min():9.2f} {Ib[m].max():5.1f} {Q.max():7.4f} {rms:6.3f} {'ARRÊT' if x['ar'] else ''}")
        if n in ("pol_eco", "pol_eco70", "pol50", "pol40", "poussee_haute_E2", "eco_v5"):
            a = ax.flat[k]; k += 1
            i0 = np.argmax(g > 0.01) if 'E2' not in n else np.searchsorted(x['d']['tC'], 46.9)
            s = slice(max(i0 - 10, 0), min(i0 + (130 if 'E2' in n else 250), len(t)))
            tt_ = t[s] - t[i0]
            a.plot(tt_, x['d']['V'][s], '.', ms=2, color='0.6', label='mesurée (brute)')
            a.plot(tt_, x['Vs'][s], 'k', lw=1, label='mesurée (10 ms)')
            a.plot(tt_, Vm[s], 'C3', lw=1.5, label='prédite')
            a.axhline(10.0, color='C1', ls='--', lw=0.8, label='arrêt du banc 10 V'); a.axhline(10.3, color='C2', ls=':', lw=0.8, label='contrainte 10,3 V')
            a.set_ylim(6.5, 12.3); a.set_title(n + (" (ARRÊT)" if x['ar'] else "")); a.set_xlabel('t (s)')
            a2 = a.twinx(); a2.plot(tt_, Ib[s], 'C0', lw=0.8); a2.set_ylabel('I bus (A)', color='C0'); a2.set_ylim(0, 16)
    ax.flat[0].legend(fontsize=7, loc='lower left')
    plt.tight_layout(); plt.savefig("figures/bus_validation.png", dpi=110)
    json.dump(M, open("resultats/bus_modele.json", "w"), indent=1)
