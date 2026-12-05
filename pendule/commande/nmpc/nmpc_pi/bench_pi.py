#!/usr/bin/env python3
"""Banc de temps du NMPC C sur le Pi (aucun accès au port série, aucun moteur) — 15/11/2026.

Rejoue en boucle ouverte des épisodes enregistrés en simulation sur le PC de calcul (enreg_sim.py : mesures à chaque
pas) et chronomètre chaque décision, à la cadence réelle de 10 ms (attente active comme swingup.py) :
  rétroaction = observateur + prédiction + QP (RTI découpé) ou RTI complet, appel ctypes compris ;
  préparation = linéarisation + condensation du pas suivant (hors chemin critique : pendant l'attente) ;
  écart des décisions à celles de le PC de calcul (même code, même entrée → contrôle de la compilation aarch64).
Usage : python3 bench_pi.py build/c25 rejeu/c25_montee.npz … [SPLIT=0|1] [CADENCE=1]  → resultats/bench_<build>.json
"""
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nmpc_c import NmpcC

rep = sys.argv[1]; fichiers = sys.argv[2:]
SPLIT = os.environ.get("SPLIT", "1") == "1"; CAD = os.environ.get("CADENCE", "1") == "1"


def q(x):
    x = np.asarray(x) * 1e3
    return dict(n=int(len(x)), med=round(float(np.median(x)), 3), p99=round(float(np.percentile(x, 99)), 3),
                max=round(float(x.max()), 3)) if len(x) else None


res = dict(build=rep, split=SPLIT, cadence=CAD, episodes={})
for fch in fichiers:
    z = np.load(fch)
    loi = NmpcC(rep, split=SPLIT, g_init=float(z["G0"]))
    T, M, O = z["t"], z["m"], z["out"]
    fb, sol, prep, tot, genre, eu, eg, retard = [], [], [], [], [], [], [], []
    t0 = time.perf_counter(); div = None
    for k in range(len(T)):
        if CAD:
            cible = t0 + k * 0.01
            while time.perf_counter() < cible: time.sleep(0.0003)
            retard.append(time.perf_counter() - cible)
        ta = time.perf_counter()
        o = loi.pas(float(T[k]), M[k], 0.0)
        tb = time.perf_counter()
        p = loi.preparer(0.0) if SPLIT else 0.0
        tc = time.perf_counter()
        g_ = int(o[4]); genre.append(g_)
        if g_ != 2:
            fb.append(tb - ta); sol.append(o[3]); tot.append(tc - ta)
            if p: prep.append(tc - tb)
        eu.append(abs(o[0] - O[k, 0])); eg.append(abs(o[1] - O[k, 1]))
        if div is None and (eu[-1] > 1e-3 or eg[-1] > 1e-3): div = float(T[k])
    g = np.array(genre)
    e = dict(pas=int(len(T)), rétroaction_ms=q(fb), solveur_ms=q(sol), préparation_ms=q(prep), total_ms=q(tot),
             genres={str(k): int((g == k).sum()) for k in np.unique(g)}, ecart_phi_max_deg=round(float(np.degrees(max(eu))), 4),
             ecart_gaz_max=round(float(max(eg)), 5), divergence_t=div, retard_reveil_ms=q(retard) if retard else None,
             depassements_8ms=int(sum(x > 0.008 for x in tot)))
    res["episodes"][os.path.basename(fch)] = e
    print(os.path.basename(fch), json.dumps(e, ensure_ascii=False), flush=True)
os.makedirs("resultats", exist_ok=True)
nom = os.path.basename(os.path.normpath(rep))
json.dump(res, open(f"resultats/bench_{nom}_{'split' if SPLIT else 'full'}.json", "w"), indent=1, ensure_ascii=False)
