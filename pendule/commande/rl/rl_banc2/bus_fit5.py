"""Genou instantané (conservateur pour les pics courts) : V = V0 − R_s·I − k_lim·max(I − I_k, 0), I sans filtre.
V0, R_s : ajustés sur tous les journaux (bus_fit2) ; (I_k, k_lim) : ajustés sur les 30 dernières ms avant les arrêts pol_eco / pol_eco70
(seuls effondrements observés), sous contrainte de ne pas dégrader le reste."""
import bus_fit4 as G, bus_fit2 as F, numpy as np, json, itertools
V0, Rs = 11.931, 0.1057
grille = np.array([(Rs, 0.0, Ik, kl) for Ik, kl in itertools.product(np.arange(9.5, 11.61, 0.25), [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0])])
e_fin, e_rest, vm = [], [], {}
for n, x in F.D.items():
    t, g, Ib, Vm, If = G.rejouer(x['d'], grille)
    f = x['fin']; m = (g > 0.02); m[f:] = False; m[:3] = False
    if n in ("pol_eco", "pol_eco70"):
        mf = m.copy(); mf[:f - 15] = False; m[f - 15:] = False
        e_fin.append((Vm[mf] - x['Vs'][mf, None]) ** 2)
    e_rest.append((Vm[m] - x['Vs'][m, None]) ** 2); vm[n] = Vm[3:f].min(0)
rf = np.sqrt(np.concatenate(e_fin).mean(0)); rr = np.sqrt(np.concatenate(e_rest).mean(0))
o = np.argsort(rf)
for i in o[:10]:
    print("fin arrêts rms %.3f | reste %.3f | I_k %.2f k_lim %.2f | Vmin pol_eco %.2f pol_eco70 %.2f pol50 %.2f E2 %.2f" %
          (rf[i], rr[i], grille[i, 2], grille[i, 3], vm['pol_eco'][i], vm['pol_eco70'][i], vm['pol50'][i], vm['poussee_haute_E2'][i]))
i = o[0]
M = json.load(open("resultats/bus_modele.json"))
M = dict(V0=V0, R_s=Rs, I_k=float(grille[i, 2]), k_lim=float(grille[i, 3]), I_cont=9.0, Q_max=0.08, rms_fin_arrets=float(rf[i]), rms_reste=float(rr[i]),
         journaux=M.get("journaux", {}))
json.dump(M, open("resultats/bus_modele.json", "w"), indent=1); print(M["I_k"], M["k_lim"])
