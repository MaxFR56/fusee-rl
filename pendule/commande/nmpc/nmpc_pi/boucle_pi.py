#!/usr/bin/env python3
"""Boucle fermée simulée SUR LE PI : simulateur numpy (sim_pi/, copie de ../sim) + NMPC C — 15/11/2026.

Aucun port série, aucun moteur. Chronomètre chaque décision du NMPC (le simulateur tourne entre deux décisions, sans
contrainte de temps réel : seuls les temps du NMPC comptent). Mêmes tirages que ../nmpc/evaluation.py (graine 1114 + i).
Scénarios : montee (20 s, depuis le bas), couples (45 s, départ au sommet, poussées de couple 1 / 2 / 3 N·m pendant 100 ms
à 10, 22 et 34 s).
Usage : python3 boucle_pi.py build/c25 scénario i… [SPLIT=1] [RETARD=0] → resultats/boucle_<build>_<split>.json (ajoute)
"""
import os, sys, json, copy, time
import numpy as np
ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ICI); sys.path.insert(0, os.path.join(ICI, "sim_pi"))
import pendule as P            # noqa: E402
import commande_pi as C        # noqa: E402
from nmpc_c import NmpcC       # noqa: E402

SPLIT = os.environ.get("SPLIT", "1") == "1"; RETARD = int(os.environ.get("RETARD", "0"))


def tirage(i):
    pn = P.Params(); pv = copy.copy(pn)
    rng = np.random.default_rng(1114 + i)
    s = rng.uniform(0.85, 1.15); pv.tk *= s; pv.tc *= s
    pv.CJ *= rng.uniform(0.5, 2.0); pv.bJ *= rng.uniform(0.5, 2.0)
    pv.w02 *= rng.uniform(0.97, 1.03)
    pv.s_td += rng.uniform(0, 0.010); pv.tau_m *= rng.uniform(0.7, 1.3); pv.t_d += rng.uniform(0, 0.01)
    pv.kp *= rng.uniform(0.7, 1.3)
    pv.c_par0 = rng.uniform(-0.08, 0.08) * pn.w02 / pn.mgr
    pv.couple_par = pv.c_par0
    return pv, rng


class Chrono:
    def __init__(self, loi, pv, couples=()):
        self.loi, self.pv, self.couples = loi, pv, couples
        self.tot, self.sol, self.prep, self.genre = [], [], [], []

    def __call__(self, t, m, u):
        self.pv.couple_par = self.pv.c_par0
        for (tc, a) in self.couples:
            if tc <= t < tc + 0.1: self.pv.couple_par = self.pv.c_par0 + a * self.pv.w02 / self.pv.mgr
        t0 = time.perf_counter()
        o = self.loi.pas(t, m, 0.0)
        t1 = time.perf_counter()
        p = self.loi.preparer(0.0) if SPLIT else 0.0
        g = int(o[4]); self.genre.append(g)
        if g != 2:
            self.tot.append(t1 - t0); self.sol.append(float(o[3]))
            if p: self.prep.append(p)
        return float(o[0]), min(float(o[1]), 0.65)


def q(x):
    x = np.asarray(x) * 1e3
    return dict(n=int(len(x)), med=round(float(np.median(x)), 2), p90=round(float(np.percentile(x, 90)), 2),
                p99=round(float(np.percentile(x, 99)), 2), max=round(float(x.max()), 2)) if len(x) else None


rep = sys.argv[1]; sc = sys.argv[2]; tirs = [int(x) for x in sys.argv[3:]] or [0]
nom = os.path.basename(os.path.normpath(rep))
fch = os.path.join(ICI, "resultats", f"boucle_{nom}_{'split' if SPLIT else 'full'}.json")
os.makedirs(os.path.dirname(fch), exist_ok=True)
tout = json.load(open(fch)) if os.path.exists(fch) else []
for i in tirs:
    pv, rng = tirage(i)
    if sc == "montee":
        T, G0, x0, cpl = 20.0, 0.0, (0, 0, 0, 0, 0), ()
    else:
        T, G0, cpl = 45.0, 0.55, ((10.0, 1.0), (22.0, -2.0), (34.0, 3.0))
        x0 = (np.pi + np.radians(rng.uniform(-8, 8)), 0.0, 0.0, 0.0, pv.t_ss(0.55, 11.7))
    loi = NmpcC(rep, split=SPLIT, retard=RETARD, g_init=G0)
    ch = Chrono(loi, pv, cpl)
    t0 = time.time()
    o = C.simuler_boucle(pv, None, G0, x0, T=T, loi=ch, bruit=0.3, rng=rng, retard=RETARD)[::20]
    d = np.degrees((o[:, 1] - np.pi + np.pi) % (2 * np.pi) - np.pi); t = o[:, 0]
    fin = t > T - 3
    tm = None; c = 0
    for k in range(len(t)):
        c = c + 1 if abs(d[k]) < 10 else 0
        if c == 200: tm = round(float(t[k - 199]), 2); break
    g = np.array(ch.genre)
    r = dict(build=nom, split=SPLIT, sc=sc, i=i, ok=bool(abs(d[fin]).max() < 5), t_montee=tm,
             rms_fin=round(float(np.sqrt((d[fin] ** 2).mean())), 3), echecs_qp=int((g >= 10).sum()), decisions=int((g != 2).sum()),
             decision_ms=q(ch.tot), solveur_ms=q(ch.sol), preparation_ms=q(ch.prep),
             cycle_ms=q(np.array(ch.tot[:len(ch.prep)]) + np.array(ch.prep)) if ch.prep else None,
             sup_8ms=round(float(np.mean(np.array(ch.tot) > 0.008)), 4), duree_s=round(time.time() - t0, 1))
    tout.append(r); json.dump(tout, open(fch, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(r, ensure_ascii=False), flush=True)
