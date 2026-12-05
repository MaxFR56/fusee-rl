#!/usr/bin/env python3
"""Validation dynamique globale du modèle physique du moteur sur les séquences pseudo-aléatoires du 26/10 (cage P2d),
sans aucun ajustement : constantes identifiées séparément (k_T, k_Q, Q0 28/10 ; d(u) 21/10 ; J_r et retard sur les échelons RPM du 29/10).
Comparaison à la poussée mesurée (jauge) et au modèle empirique (premier ordre + retard)."""
import csv, glob, json
import numpy as np
KT = KE = 60 / (2 * np.pi * 1900); R = 0.059; KQ = 1.62e-8; Q0 = 10.3e-3; kT = 1.569e-6; JR = 1.59e-5; TD = 2.6e-3
D0, D1 = 0.037, 0.905; G = 9.81e-3; H = 5e-5

def simuler(t, u, V):
    out = np.empty(len(t)); w = 0.0; k = 0; tt = t[0]
    for j in range(len(t)):
        while tt < t[j]:
            i = max(0, np.searchsorted(t, tt - TD, side='right') - 1)
            d = D0 + D1 * u[i] if u[i] > 0.03 else 0.0
            Qm = KT / R * (d * V[i] - KE * w)
            a = (Qm - Q0 * (w > 1) - KQ * w * w) / JR
            w = max(0.0, w + H * a); tt += H
        out[j] = kT * w * w / G
    return out

res = []
for f in sorted(glob.glob('resultats/20261026_*_dynamique_prbs_*_simulation.csv')):
    se = list(csv.DictReader(open(f)))             # même échantillonnage pour les deux modèles
    t = np.array([float(x['t_esp_s']) for x in se]); u = np.array([float(x['gaz_pct']) for x in se]) / 100
    V = np.array([float(x['vbus_moy_V']) for x in se]); T = np.array([float(x['poussee_mesuree_g']) for x in se])
    Te = np.array([float(x['poussee_simulee_g']) for x in se])
    Tp = simuler(t, u, V); m = t > t[0] + 1.0
    rm = lambda a: float(np.sqrt(np.mean((a[m] - T[m]) ** 2)))
    nom = f.split('_prbs_')[1].replace('_simulation.csv', '')
    res.append(dict(essai=nom, physique=rm(Tp), empirique=rm(Te), T_moy=float(np.mean(T[m]))))
    print(f"{nom:12s} poussée moy {np.mean(T[m]):5.0f} g | physique (aucun ajustement) {rm(Tp):5.1f} g ({rm(Tp)/np.mean(T[m])*100:4.1f} %) | empirique {rm(Te):5.1f} g ({rm(Te)/np.mean(T[m])*100:4.1f} %)")
    if nom.startswith('30-50'): np.savez('/tmp/prbs_exemple.npz', t=t - t[0], u=u, T=T, Tp=Tp, Te=Te)
json.dump(res, open('resultats/validation_modele_physique.json', 'w'), indent=1)
