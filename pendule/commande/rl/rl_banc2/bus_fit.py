"""Identification du modèle du bus sur les journaux : V = V0 − R_s·I − k_sat·max(I − I_sat, 0)², I = (P_moteur + P_servo)/V,
P_moteur avec le courant d'accélération du rotor ; surcharge LRS : Q̇ = I − I_cont (Q ≥ 0), décrochage si Q > Q_max."""
import journaux as J, numpy as np, env_jax as E, json, glob, os
from scipy.optimize import least_squares
p = {k: float(v) for k, v in E.params_nominaux().items()}
NOMS = [os.path.basename(f)[16:-4] for f in sorted(glob.glob(os.path.join(J.DOSSIER, "*.log")))]

def courant(d, modele=None):
    """Courant du bus rejoué à partir du gaz à l'ESC (#C) et du courant servo mesuré (#S).
    modele=None : la tension de l'ESC est la tension mesurée (lissée 10 ms) ;
    modele=(V0, R_s) : boucle fermée sur la tension PRÉDITE (comme dans l'environnement)."""
    t = (d['usC'] - d['usC'][0]) / 1e6; g = d['gz']; V = d['V']
    Vf = np.convolve(V, np.ones(5) / 5, 'same'); Vf[:5] = V[:5]; Vf[-5:] = V[-5:]
    mA = np.interp(d['tC'], d['tS'], d['s_mA'])
    om = np.zeros_like(g); Ib = np.zeros_like(g); Vm = np.full_like(g, V[0]); tt = 0.0; o_prec = 0.0; Vc = Vf[0]
    for i in range(1, len(g)):
        dt = t[i] - t[i-1]; Vu = Vf[i-1] if modele is None else Vc
        xx = max(g[i] * Vu - p['tx0'], 0); T = p['sT'] * (p['tk'] * xx * xx + p['tc'] * xx)
        tt = tt + (T - tt) * (1 - np.exp(-dt / p['tau_m'])); o = np.sqrt(max(tt, 0) * p['mgr'] / E.KTH); om[i] = o
        Im = max((E.Q0 + E.KQ * o * o + E.J_R * (o - o_prec) / max(dt, 1e-4)) / E.KT_M, 0.0) if g[i] > 1e-3 else 0.0
        o_prec = o
        Pm = E.R_EFF * Im * Im + E.KT_M * o * Im
        Vd = Vf[i] if modele is None else Vc
        Ib[i] = (Pm + Vd * mA[i] / 1000) / Vd
        if modele is not None:
            Vc = modele[0] - modele[1] * Ib[i]; Vm[i] = Vc
    return t, g, V, Vf, Ib, om if modele is None else Vm

def predire(t, Ib, th):
    V0, Rs, Isat, ksat, Ic, Qm = th
    Vp = V0 - Rs * Ib - ksat * np.maximum(Ib - Isat, 0) ** 2
    Q = np.zeros_like(Ib); q = 0.0
    for i in range(1, len(Ib)):
        q = max(q + (Ib[i] - Ic) * (t[i] - t[i-1]), 0.0); Q[i] = q
    return Vp, Q

if __name__ == "__main__":
    D = {}
    for n in NOMS:
        d = J.lire(n); t, g, V, Vf, Ib, om = courant(d)
        ar = [e[0] for e in d['ev'] if 'ARRET' in e[1]]
        fin = np.searchsorted(d['tC'], ar[0]) - 6 if ar else len(t)       # avant l'effondrement
        if 'E2' in n:                                                     # E2 : effondrement à 47,19 s (V < 8)
            fin = np.argmax((V < 9.0) & (g > 0.5)) - 3
        D[n] = (t, g, V, Vf, Ib, fin, bool(ar))
    # 1) partie linéaire + saturation : V lissé (5 éch.) sous gaz, hors effondrement
    T_ = np.concatenate([D[n][4][:D[n][5]] for n in D]); V_ = np.concatenate([D[n][3][:D[n][5]] for n in D])
    G_ = np.concatenate([D[n][1][:D[n][5]] for n in D])
    m = G_ > 0.02
    def res(x):
        V0, Rs, Isat, ksat = x
        return (V0 - Rs * T_[m] - ksat * np.maximum(T_[m] - Isat, 0) ** 2) - V_[m]
    r = least_squares(res, [12.0, 0.1, 10.0, 0.01], bounds=([11.5, 0, 5, 0], [12.5, 0.5, 20, 1]))
    V0, Rs, Isat, ksat = r.x
    rms = np.sqrt(np.mean(r.fun ** 2))
    print(f"V0 {V0:.3f} V  R_s {Rs*1000:.1f} mΩ  I_sat {Isat:.2f} A  k_sat {ksat:.4f} V/A²  ; rms {rms:.3f} V sur {m.sum()} échantillons")
    # V au repos (gaz 0)
    V0r = np.median(np.concatenate([D[n][2][D[n][1] == 0] for n in D]))
    print("V au repos (médiane, gaz 0)", V0r)
    # 2) surcharge : balayage de I_cont, Q_max cohérents avec les décrochages
    out = {}
    for Ic in np.arange(8.0, 10.01, 0.1):
        Qs = {}
        for n, (t, g, V, Vf, Ib, fin, ar) in D.items():
            _, Q = predire(t, Ib, (V0, Rs, Isat, ksat, Ic, 1e9))
            Qs[n] = (Q[:fin].max(), ar or 'E2' in n)
        qtrip = min(v[0] for v in Qs.values() if v[1]); qok = max(v[0] for v in Qs.values() if not v[1])
        out[round(Ic, 2)] = (qok, qtrip)
        print(f"I_cont {Ic:.1f} A : Q max sans décrochage {qok:.4f} A·s ; Q au décrochage (mini) {qtrip:.4f} A·s  "
              + ("SÉPARABLE" if qtrip > qok else ""))
    json.dump(dict(V0=V0, R_s=Rs, I_sat=Isat, k_sat=ksat, rms=rms, V_repos=float(V0r), balayage=out),
              open("resultats/bus_fit_lin.json", "w"), indent=1)
