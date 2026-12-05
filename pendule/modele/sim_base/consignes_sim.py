#!/usr/bin/env python3
"""Simulation de la tenue à angles de consigne après swing-up (TenueAngle) + robustesse — 14/11/2026."""
import sys, copy, pickle
import numpy as np
import commande as c, pendule as P
SEQ = [0, 10, 20, 30, 0, -10, -20, -30, 0]
def consigne_rel(t0):
    return lambda t: SEQ[min(int((t - t0) // 5), len(SEQ) - 1)] if t0 is not None and t >= t0 else 0
p = P.Params(); tab = pickle.load(open("params/table_consignes.pkl", "rb"))
def essai(pv, rng=None, bruit=0.0, T=60.0):
    loi = c.TenueAngle(p, tab, None, G_p=0.45, G0=0.55, E_ref=1.10, seuil=20, vmax=4)
    loi.consigne = lambda t: (SEQ[min(int((t - loi.t_bascule - 3) // 5), len(SEQ) - 1)] if loi.t_bascule and t > loi.t_bascule + 3 else 0)
    o = c.simuler_boucle(pv, None, 0.0, (0, 0, 0, 0, 0), T=T, loi=loi, bruit=bruit, rng=rng)
    return o, loi
o, loi = essai(p)
np.savez("predictions/consignes.npz", t=o[:, 0], alpha=o[:, 1], phi=o[:, 3], gaz=o[:, 6], t_bascule=loi.t_bascule)
d = np.degrees((o[:, 1] - np.pi + np.pi) % (2 * np.pi) - np.pi)
tb = loi.t_bascule
print(f"bascule {tb:.2f} s ; sorties : {[round(t,1) for t,e in loi.journal if e=='sortie']}")
for k, s in enumerate(SEQ):
    m = (o[:, 0] > tb + 3 + 5 * k + 2.5) & (o[:, 0] < tb + 3 + 5 * k + 5)
    print(f"consigne {s:+3d}° : bras {d[m].mean():+6.2f}° (rms autour {np.std(d[m]):.2f}°), gaz {o[m,6].mean()*100:4.0f} %, tête {np.degrees(o[m,3].mean()):+5.1f}°")
if "--mc" in sys.argv:
    rng = np.random.default_rng(7); ok = 0; N = 30
    for i in range(N):
        pv = copy.copy(p); s = rng.uniform(0.85, 1.15); pv.tk *= s; pv.tc *= s; pv.CJ *= rng.uniform(0.5, 2); pv.w02 *= rng.uniform(0.97, 1.03)
        pv.s_td += rng.uniform(0, 0.01); pv.tau_m *= rng.uniform(0.7, 1.3); pv.kp *= rng.uniform(0.7, 1.3)
        o, l = essai(pv, rng, 0.3)
        sorties = sum(1 for t, e in l.journal if e == "sortie" and l.t_bascule and t > l.t_bascule + 3)
        dd = np.degrees((o[:, 1] - np.pi + np.pi) % (2 * np.pi) - np.pi)
        good = l.t_bascule is not None and sorties == 0
        ok += good; print(f"  {i:2d} poussée×{s:.2f} {'OK' if good else 'ÉCHEC'} sorties pendant les consignes : {sorties}", flush=True)
    print(f"robustesse : {ok}/{N} sans perte pendant toute la séquence")
