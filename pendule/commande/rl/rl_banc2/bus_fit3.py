"""Genou de la LRS avec retard (capacités du bus) : V = V0 − R_s·I − k_lim·z, ż = (max(I − I_k, 0) − z)/τ_c.
Recherche sur grille (V0, R_s figés par bus_fit2), score = rms sur les segments à fort courant (I > 9 A)."""
import bus_fit2 as F, numpy as np, json, itertools, env_jax as E
p = F.p
M = json.load(open("resultats/bus_modele.json")); V0, Rs = M["V0"], M["R_s"]

def rejouer(d, th):
    Ik, kl, tc = th
    t = (d['usC'] - d['usC'][0]) / 1e6; g = d['gz']
    mA = np.interp(d['tC'], d['tS'], d['s_mA'])
    Ib = np.zeros_like(g); Vm = np.full_like(g, V0); tt = 0.0; o_prec = 0.0; Vc = V0; z = 0.0
    for i in range(1, len(g)):
        dt = t[i] - t[i-1]
        xx = max(g[i] * Vc - p['tx0'], 0); T = p['sT'] * (p['tk'] * xx * xx + p['tc'] * xx)
        tt = tt + (T - tt) * (1 - np.exp(-dt / p['tau_m'])); o = np.sqrt(max(tt, 0) * p['mgr'] / E.KTH)
        Im = max((E.Q0 + E.KQ * o * o + E.J_R * (o - o_prec) / max(dt, 1e-4)) / E.KT_M, 0.0) if g[i] > 1e-3 else 0.0
        o_prec = o
        I = (E.R_EFF * Im * Im + E.KT_M * o * Im) / Vc + mA[i] / 1000
        z = z + (max(I - Ik, 0.0) - z) * (1 - np.exp(-dt / tc))
        Ib[i] = I; Vc = max(V0 - Rs * I - kl * z, 5.0); Vm[i] = Vc
    return t, g, Ib, Vm

if __name__ == "__main__":
    # segments utiles : t ≤ arrêt ; pour accélérer, fenêtres autour des pics de courant (I_lin > 8 A)
    seg = {}
    for n, x in F.D.items():
        t, g, Ib, Vm = F.rejouer(x['d'], (V0, Rs, 99, 0))
        idx = np.where((Ib > 8.5))[0]; idx = idx[idx < x['fin']]
        if len(idx) == 0: continue
        a, b = max(idx.min() - 100, 0), min(idx.max() + 50, x['fin'])
        dd = {k: (v[a:b] if isinstance(v, np.ndarray) and len(v) == len(x['d']['V']) else v) for k, v in x['d'].items()}
        dd['tS'], dd['s_mA'] = x['d']['tS'], x['d']['s_mA']
        seg[n] = (dd, x['Vs'][a:b], x['ar'])
    best = []
    for Ik, kl, tc in itertools.product([10.0, 10.3, 10.6, 10.9, 11.2], [0.5, 1.0, 1.5, 2.0, 3.0, 4.0], [0.002, 0.005, 0.01, 0.02]):
        err = []; ok = True; vmins = {}
        for n, (dd, Vs, ar) in seg.items():
            t, g, Ib, Vm = rejouer(dd, (Ik, kl, tc))
            m = (Ib > 9.0) & (g > 0.02); m[:3] = False
            err.append((Vm[m] - Vs[m]) ** 2); vmins[n] = Vm[3:].min()
        rms = np.sqrt(np.mean(np.concatenate(err)))
        sep = min(vmins["pol_eco"], vmins["pol_eco70"]) , min(v for k, v in vmins.items() if k not in ("pol_eco", "pol_eco70", "poussee_haute_E2"))
        best.append((rms, Ik, kl, tc, sep))
    best.sort()
    for b in best[:12]:
        print("rms %.3f  I_k %.1f  k_lim %.1f  τ %.3f   Vmin préd. pol_eco/70 : %.2f ; autres (sans arrêt) : %.2f" % (b[0], b[1], b[2], b[3], *b[4]))
    rms, Ik, kl, tc, _ = best[0]
    M.update(I_k=Ik, k_lim=kl, tau_c=tc, rms_fort_courant=rms)
    json.dump(M, open("resultats/bus_modele.json", "w"), indent=1)
