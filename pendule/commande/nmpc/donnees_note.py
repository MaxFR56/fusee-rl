#!/usr/bin/env python3
"""Données des figures de la modélisation (commande prédictive) (19/11/2026) — à lancer sur le PC de calcul (acados).

1. Une montée NMPC (réglage base, tirage 0 de evaluation.py) : trajectoire réalisée + plan complet de chaque pas.
2. Itérations : à deux instants (loin du sommet / près du sommet), on fige le problème et on refait des itérations SQP :
   départ à chaud (plan précédent décalé, comme en temps réel) et départ à froid (état constant).
Sortie : resultats/donnees_note.npz
"""
import os, sys
import numpy as np

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ICI); sys.path.insert(0, os.path.join(ICI, "..", "sim"))
import evaluation as E         # noqa: E402
import nmpc as N               # noqa: E402
import commande as C           # noqa: E402

r = N.Reglage()
s = N.construire(r, generer=False)[0]
pv, rng = E.tirage(0)
loi = N.Nmpc(r, s, g_init=0.0)
T_EXP = {"loin": 1.20, "pres": None}       # près : 0,3 s après le passage au coût complet
plans, exps, pas = [], {}, []


def iterer(nom, prec, x0):
    """Problème du pas courant figé : itérations SQP successives depuis le départ à chaud puis à froid."""
    sauve = loi.xs
    out = {}
    for depart in ("chaud", "froid"):
        if depart == "chaud":
            loi.xs = prec; loi._chaud(x0)
        else:
            for i in range(loi.N + 1): s.set(i, "x", x0)
            for i in range(loi.N): s.set(i, "u", np.array([x0[2], 0.0]))
        J, U0, G0, Rq, Rs = [], [], [], [], []

        def note():
            J.append(float(s.get_cost())); U0.append(float(s.get(0, "u")[0]))
            G0.append(float(s.get(0, "x")[5] + N.TS * s.get(0, "u")[1]))
            res = s.get_residuals(recompute=True); Rq.append(float(res[1])); Rs.append(float(res[0]))
        note()
        for _ in range(12):
            s.solve(); note()
        out[depart] = np.array([J, U0, G0, Rq, Rs])
    loi.xs = sauve
    exps[nom] = out


class Enreg:
    def __call__(self, t, m, u_prec):
        prec = None if loi.xs is None else loi.xs.copy()
        u, g = loi(t, m, u_prec)
        ok = loi.statuts[-1] >= 0 and loi.xs is not None
        pas.append((t, u, g, float(loi.d), float(not loi.loin), float(ok)))
        if ok:
            plans.append((t, loi.xs.copy(), loi.us.copy()))
            x0 = loi.xs[0].copy()
            if "loin" not in exps and t >= T_EXP["loin"] and loi.loin and prec is not None:
                iterer("loin", prec, x0)
            if "pres" not in exps and not loi.loin and prec is not None:
                if T_EXP["pres"] is None: T_EXP["pres"] = t + 0.3
                elif t >= T_EXP["pres"]: iterer("pres", prec, x0)
        return u, g


o = C.simuler_boucle(pv, None, 0.0, (0, 0, 0, 0, 0), T=6.0, loi=Enreg(), bruit=0.3, rng=rng)
o = o[::20]                                          # 10 ms
np.savez(os.path.join(ICI, "resultats", "donnees_note.npz"), o=o, tn=loi.tn,
         tp=np.array([p[0] for p in plans]), X=np.array([p[1] for p in plans]), U=np.array([p[2] for p in plans]),
         pas=np.array(pas), t_exp=np.array([T_EXP["loin"], T_EXP["pres"]]),
         **{f"{k}_{d}": v for k, e in exps.items() for d, v in e.items()})
print("bascule", loi.t_bascule, "plans", len(plans), "exps", list(exps), "La", N.gain_kalman(q=(0.0, 0.05, 0.1)),
      "Lp", N.gain_kalman(q=(0.0, 0.5, 0.0))[:2])
for k, e in exps.items():
    for d, v in e.items():
        print(k, d, "J", np.round(v[0, :6], 4), "phi_cmd(°)", np.round(np.degrees(v[1, :6]), 2), "gap", np.round(v[3, :6], 5), "stat", np.round(v[4, :6], 4))
