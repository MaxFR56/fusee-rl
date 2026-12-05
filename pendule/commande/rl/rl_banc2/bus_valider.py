"""Ajustement final du modèle du bus + validation (V mesurée vs prédite) → resultats/bus_modele.json, figures/bus_*.png"""
import bus_fit as B, journaux as J, numpy as np, json
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.optimize import least_squares
D = {}
for n in B.NOMS:
    d = J.lire(n); t, g, V, Vf, Ib, om = B.courant(d)
    ar = [e[0] for e in d['ev'] if 'ARRET' in e[1]]
    fin = np.searchsorted(d['tC'], ar[0]) + 1 if ar else len(t)
    if 'E2' in n: fin = np.argmax((V < 9.0) & (g > 0.5)) - 3          # avant l'effondrement de la LRS
    D[n] = dict(t=t, g=g, V=V, Vf=Vf, Ib=Ib, fin=fin, ar=bool(ar), d=d)
cat = lambda k: np.concatenate([D[n][k][:D[n]['fin']] for n in D])
Ib, Vr, g = cat('Ib'), cat('V'), cat('g')
Vs = np.concatenate([np.convolve(D[n]['V'], np.ones(5) / 5, 'same')[:D[n]['fin']] for n in D])
m = g > 0.02
def res(x, quad):
    V0, Rs, Isat, ks = x
    return V0 - Rs * Ib[m] - quad * ks * np.maximum(Ib[m] - Isat, 0) ** 2 - Vs[m]
r1 = least_squares(lambda x: res(x, 0.0), [12, 0.1, 10, 0])
r2 = least_squares(lambda x: res(x, 1.0), [12, 0.1, 10, 0.01], bounds=([11.5, 0, 5, 0], [12.5, 0.5, 20, 1]))
for nom, r in (("linéaire", r1), ("linéaire + saturation", r2)):
    print(nom, np.round(r.x, 4), "rms %.3f V" % np.sqrt(np.mean(r.fun ** 2)))
V0, Rs = r1.x[:2]
# bruit des échantillons bruts autour de la moyenne glissante
e = (Vr - Vs)[m]
print("bruit brut : std %.3f V ; quantiles 0,1 %% / 1 %% : %.3f / %.3f V" % (e.std(), np.percentile(e, 0.1), np.percentile(e, 1)))
# erreur de prédiction par journal au moment du minimum mesuré
M = dict(V0=float(V0), R_s=float(Rs), I_cont=9.0, Q_max=0.06, bruit_std=float(e.std()), bruit_q001=float(np.percentile(e, 0.1)),
         quad=dict(zip(["V0", "R_s", "I_sat", "k_sat"], map(float, r2.x))), journaux={})
print(f"{'journal':22s} {'V min mes. (lissé)':>18s} {'V min préd.':>11s} {'I_bus max':>9s} {'Q max (Ic 9 A)':>14s}")
for n, x in D.items():
    f = x['fin']; Vp = V0 - Rs * x['Ib']; on = x['g'] > 0.02
    _, Q = B.predire(x['t'], x['Ib'], (V0, Rs, 99, 0, 9.0, 1e9))
    vs = np.convolve(x['V'], np.ones(5) / 5, 'same')
    sel = on.copy(); sel[f:] = False; sel[:5] = False
    vm, vpm = vs[sel].min(), Vp[sel].min()
    M['journaux'][n] = dict(V_min_mes=float(vm), V_min_brut=float(x['V'][sel].min()), V_min_pred=float(vpm), I_max=float(x['Ib'][sel].max()),
                            Q_max=float(Q[:f].max()), arret=x['ar'])
    print(f"{n:22s} {vm:18.2f} {vpm:11.2f} {x['Ib'][sel].max():9.1f} {Q[:f].max():14.4f} {'ARRÊT' if x['ar'] else ''}")
json.dump(M, open("resultats/bus_modele.json", "w"), indent=1)
# figures
fig, ax = plt.subplots(2, 2, figsize=(12, 7))
for a, (n, t0, t1) in zip(ax.flat, [("pol_eco", 14.98, 15.14), ("pol_eco70", 14.98, 15.14), ("pol50", 14.98, 15.5), ("poussee_haute_E2", 46.9, 47.25)]):
    x = D[n]; tc = x['d']['tC']; s = (tc > t0) & (tc < t1)
    a.plot(tc[s] - t0, x['V'][s], '.', ms=2, color='0.6', label='V mesurée (brute)')
    a.plot(tc[s] - t0, np.convolve(x['V'], np.ones(5) / 5, 'same')[s], color='k', lw=1, label='V mesurée (10 ms)')
    a.plot(tc[s] - t0, (V0 - Rs * x['Ib'])[s], color='C3', lw=1.5, label='V prédite')
    a.axhline(10.0, color='C1', ls='--', lw=0.8); a.axhline(10.3, color='C2', ls=':', lw=0.8)
    a2 = a.twinx(); a2.plot(tc[s] - t0, x['Ib'][s], color='C0', lw=0.8); a2.set_ylabel('I bus modélisé (A)', color='C0')
    a.set_title(n); a.set_xlabel('t (s)'); a.set_ylabel('V'); a.set_ylim(6, 12.5)
ax[0, 0].legend(fontsize=7, loc='lower left')
plt.tight_layout(); plt.savefig("figures/bus_validation.png", dpi=110)
plt.figure(figsize=(6, 4))
ii = np.random.default_rng(0).choice(m.sum(), 20000)
plt.plot(Ib[m][ii], Vs[m][ii], '.', ms=1, alpha=0.3)
xx = np.linspace(0, 16, 50); plt.plot(xx, V0 - Rs * xx, 'C3'); plt.xlabel('I bus modélisé (A)'); plt.ylabel('V lissée 10 ms')
plt.axhline(10.3, color='C2', ls=':'); plt.title(f'V = {V0:.2f} − {Rs*1000:.0f} mΩ · I'); plt.tight_layout(); plt.savefig("figures/bus_V_I.png", dpi=110)
