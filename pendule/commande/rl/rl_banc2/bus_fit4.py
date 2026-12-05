"""Modèle du bus retenu : I_f = filtre 1er ordre (τ_b, capacités) du courant du bus ; V = V0 − R_s·I_f − k_lim·max(I_f − I_k, 0).
Grille sur (R_s, τ_b, I_k, k_lim), journaux entiers rejoués (vectorisé sur la grille) ;
score = rms sur les échantillons à fort courant (I > 8,5 A) + rms global, V mesurée lissée 10 ms."""
import bus_fit2 as F, numpy as np, json, itertools, env_jax as E
p = F.p
V0 = 11.931
TAU_V = 0.003       # capacités du bus (stabilise la boucle V → courant au-delà du genou)
V_ESC_MIN = 5.0     # tension minimale vue par l ESC dans le rejeu (10 V : figé au seuil d arrêt du banc)

def rejouer(d, TH):
    """TH (K, 4) → Ib, Vm, If (T, K)."""
    TH = np.atleast_2d(np.asarray(TH, float)); Rs, tb, Ik, kl = TH.T; K = len(TH)
    t = (d['usC'] - d['usC'][0]) / 1e6; g = d['gz']
    mA = np.interp(d['tC'], d['tS'], d['s_mA'])
    n = len(g); Ib = np.zeros((n, K)); Vm = np.full((n, K), V0); If = np.zeros((n, K))
    tt = np.zeros(K); o_prec = np.zeros(K); Vc = np.full(K, V0); f = np.zeros(K)
    for i in range(1, n):
        dt = t[i] - t[i-1]
        xx = np.maximum(g[i] * np.maximum(Vc, V_ESC_MIN) - p["tx0"], 0); T = p['sT'] * (p['tk'] * xx * xx + p['tc'] * xx)
        tt = tt + (T - tt) * (1 - np.exp(-dt / p['tau_m'])); o = np.sqrt(np.maximum(tt, 0) * p['mgr'] / E.KTH)
        Im = np.maximum((E.Q0 + E.KQ * o * o + E.J_R * (o - o_prec) / max(dt, 1e-4)) / E.KT_M, 0.0) if g[i] > 1e-3 else 0.0 * o
        o_prec = o
        I = (E.R_EFF * Im * Im + E.KT_M * o * Im) / Vc + mA[i] / 1000
        a = np.where(tb > 0, 1 - np.exp(-dt / np.maximum(tb, 1e-6)), 1.0)
        f = f + (I - f) * a
        Vt = np.maximum(V0 - Rs * f - kl * np.maximum(f - Ik, 0.0), 5.0)
        Vc = Vc + (Vt - Vc) * (1 - np.exp(-dt / TAU_V)); Ib[i] = I; If[i] = f; Vm[i] = Vc
    return t, g, Ib, Vm, If

if __name__ == "__main__":
    grille = np.array(list(itertools.product([0.07, 0.08, 0.09, 0.10, 0.11], [0.0, 0.005, 0.01, 0.02, 0.04],
                                             [9.5, 10.0, 10.5, 11.0, 11.5], [0.5, 1.0, 2.0, 4.0])))
    e_fort = []; e_tout = []; vmin = {}
    for n, x in F.D.items():
        t, g, Ib, Vm, If = rejouer(x['d'], grille)
        f = x['fin']; m = (g > 0.02); m[f:] = False; m[:3] = False
        fort = m & (Ib[:, 0] > 8.5)
        e_fort.append((Vm[fort] - x['Vs'][fort, None]) ** 2); e_tout.append((Vm[m] - x['Vs'][m, None]) ** 2)
        vmin[n] = Vm[3:f].min(0)
        print(n, "fait", flush=True)
    rf = np.sqrt(np.concatenate(e_fort).mean(0)); rt = np.sqrt(np.concatenate(e_tout).mean(0))
    ar = np.max([vmin[n] for n in ("pol_eco", "pol_eco70")], 0)
    ok = np.min([v for n, v in vmin.items() if n not in ("pol_eco", "pol_eco70", "poussee_haute_E2")], 0)
    o = np.argsort(rf + rt)
    for i in o[:20]:
        print("fort %.3f tout %.3f | R_s %.3f τ_b %.3f I_k %.1f k_lim %.1f | Vmin préd. pol_eco/70 ≤ %.2f ; sans arrêt ≥ %.2f" % (rf[i], rt[i], *grille[i], ar[i], ok[i]))
    json.dump(dict(grille=grille.tolist(), rms_fort=rf.tolist(), rms_tout=rt.tolist(), vmin_arret=ar.tolist(), vmin_ok=ok.tolist()),
              open("resultats/bus_grille.json", "w"))
