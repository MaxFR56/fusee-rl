"""Modèle du bus retenu (15/11/2026), identifié sur les journaux du 14/11 (bus_fit*.py) :
  I_bus = (P_moteur + P_servo)/V, P_moteur = R·I_m² + K_e·Ω·I_m, I_m = (Q0 + K_Q·Ω² + J_r·Ω̇)/K_T  (courant d'ACCÉLÉRATION du rotor inclus)
  V = V0 − R_s·I_bus − k_lim·max(I_bus − I_k, 0)        (genou = limitation de courant de la LRS-100-12, conservateur)
  surcharge prolongée : Q̇ = I_bus − I_cont (Q ≥ 0) ; décrochage de la LRS si Q > Q_max (essai E2 : 85 % de gaz, 150 ms)."""
import json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
BUS = dict(V0=11.931, R_s=0.1057, I_k=10.5, k_lim=1.0, I_cont=9.0, Q_max=0.08)

if __name__ == "__main__":
    import bus_fit2 as F, bus_fit4 as G
    th = (BUS["R_s"], 0.0, BUS["I_k"], BUS["k_lim"])
    G.V0 = BUS["V0"]; G.V_ESC_MIN = 10.0
    lignes = []; fig, ax = plt.subplots(2, 3, figsize=(15, 7.5)); k = 0
    for n, x in F.D.items():
        t, g, Ib, Vm, _ = G.rejouer(x['d'], [th]); Ib, Vm = Ib[:, 0], Vm[:, 0]
        f = x['fin']; m = (g > 0.02); m[f:] = False; m[:3] = False
        q = 0.0; Q = np.zeros_like(Ib)
        for i in range(1, f):
            q = max(q + (Ib[i] - BUS["I_cont"]) * (t[i] - t[i-1]), 0.0); Q[i] = q
        rms = float(np.sqrt(np.mean((Vm[m] - x['Vs'][m]) ** 2)))
        dec = bool(Q.max() > BUS["Q_max"])
        lignes.append(dict(journal=n, arret_reel=x['ar'], V_min_mes=float(x['Vs'][m].min()), V_min_brut=float(x['d']['V'][m].min()),
                           V_min_pred=float(Vm[m].min()), I_max=float(Ib[m].max()), Q_max=float(Q.max()), decrochage_pred=dec, rms=rms,
                           arret_pred=bool(Vm[m].min() < 10.3 or dec)))
        if n in ("pol_eco", "pol_eco70", "pol50", "pol40", "poussee_haute_E2", "eco_v5"):
            a = ax.flat[k]; k += 1
            i0 = np.argmax(g > 0.01) if 'E2' not in n else np.searchsorted(x['d']['tC'], 46.85)
            s = slice(max(i0 - 10, 0), min(i0 + (190 if 'E2' not in n else 175), len(t)))
            tt_ = t[s] - t[i0]
            a.plot(tt_, x['d']['V'][s], '.', ms=2, color='0.65', label='mesurée (brute, 500 Hz)')
            a.plot(tt_, x['Vs'][s], 'k', lw=1, label='mesurée (10 ms)')
            a.plot(tt_, Vm[s], 'C3', lw=1.6, label='prédite')
            a.axhline(10.0, color='C1', ls='--', lw=0.8, label='arrêt du banc 10 V'); a.axhline(10.3, color='C2', ls=':', lw=1, label='contrainte 10,3 V')
            if 'E2' in n:
                td = t[np.argmax(Q > BUS["Q_max"])] - t[i0]; a.axvline(td, color='C4', lw=0.8, label='décrochage prédit')
            a.set_ylim(6.5, 12.3); a.set_title(n + (" (ARRÊT réel)" if x['ar'] else "")); a.set_xlabel('t (s)'); a.set_ylabel('bus (V)')
            a2 = a.twinx(); a2.plot(tt_, Ib[s], 'C0', lw=0.8); a2.set_ylabel('I bus prédit (A)', color='C0'); a2.set_ylim(0, 16)
    ax.flat[0].legend(fontsize=7, loc='lower left'); ax.flat[4].legend(fontsize=7, loc='lower left')
    plt.tight_layout(); plt.savefig("figures/bus_validation.png", dpi=110)
    json.dump(dict(modele=BUS, journaux=lignes), open("resultats/bus_modele.json", "w"), indent=1)
    print(f"{'journal':22s} {'arrêt':>5s} {'Vmin mes':>8s} {'brut':>6s} {'Vmin préd':>9s} {'Imax':>5s} {'Q':>6s} {'préd. arrêt':>11s} {'rms':>5s}")
    for l in lignes:
        print(f"{l['journal']:22s} {str(l['arret_reel']):>5s} {l['V_min_mes']:8.2f} {l['V_min_brut']:6.2f} {l['V_min_pred']:9.2f} {l['I_max']:5.1f} {l['Q_max']:6.3f} {str(l['arret_pred']):>11s} {l['rms']:5.3f}")
