#!/usr/bin/env python3
"""Rejeu en boucle ouverte d'un journal réel du banc (#L) dans le NMPC C — 15/11/2026 (PC de calcul ou Pi, numpy seul).

À chaque ligne #L (tick de 10 ms, hors « attente ») : mesure (α, α̇, φ, φ̇) → observateur + décision du NMPC ; puis la
commande RÉELLEMENT envoyée ce tick-là (u, gaz du journal) remplace la décision dans l'historique (nmpc_forcer) :
l'observateur suit donc le vrai banc. On relève : temps de calcul, accélération parasite estimée d, écart α̂ − α,
écart entre la commande du NMPC et celle de la loi qui tournait (en tenue). Aucun port série.
Usage : python3 rejeu_journal.py build/c25 journal.log … → resultats/rejeu_<journal>.json (+ .npz)
"""
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nmpc_c import NmpcC

rep = sys.argv[1]
for fch in sys.argv[2:]:
    L = []
    for l in open(fch, errors="replace"):
        if "#L," in l:
            tp, rest = l.split(" ", 1); c = rest.strip().split(",")
            if c[1] == "attente": continue
            L.append((float(tp), c[1], *map(float, c[2:8]), float(c[8]) / 1000))
    if not L: continue
    loi = NmpcC(rep, split=False, g_init=0.0)
    t0 = L[0][0]; R = []
    for (tp, mode, a, v, phi, w, E, u, g) in L:
        ta = time.perf_counter()
        o = loi.pas(tp - t0, (a, v, phi, w), 0.0)
        dt = time.perf_counter() - ta
        loi.forcer(u, g)
        x = loi.etat()
        R.append((tp, {"pompe": 0, "lqr": 1, "fin": 2}.get(mode, 3), a, v, phi, u, g, o[0], o[1], o[4], dt, x[0], x[1], x[5]))
    R = np.array(R)
    nom = os.path.basename(fch).replace(".log", "")
    ten = (R[:, 1] == 1) & (R[:, 9] != 2)
    sol = R[:, 9] != 2
    q = lambda x: dict(med=round(float(np.median(x)), 3), p99=round(float(np.percentile(x, 99)), 3), max=round(float(np.max(x)), 3)) if len(x) else None
    res = dict(journal=nom, build=os.path.basename(os.path.normpath(rep)), ticks=len(R), ticks_solveur=int(sol.sum()),
               echecs=int((R[:, 9] >= 10).sum()), calcul_ms=q(1e3 * R[sol, 10]),
               d_tenue=q(R[ten, 13]) if ten.any() else None,
               ecart_alpha_deg=q(np.degrees(np.abs(R[:, 11] - R[:, 2]))),
               ecart_vitesse_tenue=q(np.abs(R[ten, 12] - R[ten, 3])) if ten.any() else None,
               tenue_u_loi_deg=q(np.degrees(np.abs(R[ten, 5]))) if ten.any() else None,
               tenue_u_nmpc_deg=q(np.degrees(np.abs(R[ten, 7]))) if ten.any() else None,
               tenue_ecart_u_deg=q(np.degrees(np.abs(R[ten, 7] - R[ten, 5]))) if ten.any() else None,
               tenue_gaz_loi=q(R[ten, 6]) if ten.any() else None, tenue_gaz_nmpc=q(R[ten, 8]) if ten.any() else None)
    os.makedirs("resultats", exist_ok=True)
    json.dump(res, open(f"resultats/rejeu_{nom}_{res['build']}.json", "w"), indent=1, ensure_ascii=False)
    np.savez_compressed(f"resultats/rejeu_{nom}_{res['build']}.npz", R=R)
    print(json.dumps(res, ensure_ascii=False), flush=True)
