#!/usr/bin/env python3
"""Temps de calcul par décision du NMPC (un seul processus, machine peu chargée) — 15/11/2026.

Mesures sur une montée + tenue nominales (15 s, 1500 décisions) :
  - total par décision (observateur + prédiction + solveur + échanges Python ↔ acados) ;
  - solveur acados seul (temps interne `time_tot`) ;
  - SQP-RTI découpé : préparation (linéarisation, peut se faire AVANT la mesure) / rétroaction (QP, après la mesure).
Réglages : horizon de base (40 nœuds, 1,0 s) et horizon court (25 nœuds, 0,55 s).
Usage : python bench_temps_reel.py → resultats/temps_reel.json
"""
import os, sys, json, time, dataclasses
import numpy as np

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ICI); sys.path.insert(0, os.path.join(ICI, "..", "sim"))
import nmpc as N               # noqa: E402
import pendule as P            # noqa: E402
import commande as C           # noqa: E402


def mesurer(r, decoupe=False):
    s, _ = N.construire(r, generer=not os.path.exists(os.path.join(ICI, "build", r.nom, "c_generated_code")))
    p = P.Params()
    loi = N.Nmpc(r, s)
    t_int, t_prep, t_fb = [], [], []
    solve0 = s.solve

    def solve_mesure():
        if decoupe:
            s.options_set("rti_phase", 1); t0 = time.perf_counter(); solve0(); t_prep.append(time.perf_counter() - t0)
            s.options_set("rti_phase", 2); t0 = time.perf_counter(); st = solve0(); t_fb.append(time.perf_counter() - t0)
        else:
            st = solve0()
        t_int.append(float(s.get_stats("time_tot")))
        return st
    s.solve = solve_mesure
    C.simuler_boucle(p, None, 0.0, (0, 0, 0, 0, 0), T=15.0, loi=loi)
    s.solve = solve0
    tc = np.array(loi.t_calc)[np.array(loi.statuts) >= 0] * 1e3
    q = lambda x: dict(med=float(np.median(x)), p99=float(np.percentile(x, 99)), max=float(np.max(x))) if len(x) else None
    return dict(reglage=r.nom, noeuds=r.n_fin + r.n_gros, horizon_s=r.horizon, total_ms=q(tc),
                acados_ms=q(np.array(t_int) * 1e3), preparation_ms=q(np.array(t_prep) * 1e3) if decoupe else None,
                retroaction_ms=q(np.array(t_fb) * 1e3) if decoupe else None, bascule_s=loi.t_bascule)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    res = []
    for r, dec in ((N.Reglage(), False), (N.Reglage(), True), (N.Reglage(nom="court", n_gros=15), False)):
        m = mesurer(r, dec); m["decoupe_rti"] = dec; res.append(m)
        print(json.dumps(m, ensure_ascii=False), flush=True)
    # estimation Pi Zero 2 W : Cortex-A53 à 1 GHz contre Zen 4 à ~5 GHz → ×15 à ×30 en mono-cœur (fréquence ×5,
    # IPC flottant ×3-6 ; BLASFEO a un noyau A53 dédié, ce qui place plutôt vers le bas de la fourchette)
    for m in res:
        a = m["acados_ms"]["med"]
        m["pi_zero2w_estime_ms"] = [round(15 * a, 1), round(30 * a, 1)]
    json.dump(res, open(os.path.join(ICI, "resultats", "temps_reel.json"), "w"), indent=1, ensure_ascii=False)
