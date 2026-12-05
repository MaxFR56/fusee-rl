#!/usr/bin/env python3
"""Monte-Carlo de robustesse du pompage + LQR : le contrôleur est conçu sur le modèle nominal, le « vrai » pendule est
faussé au hasard (14/11/2026). Succès = rattrapé et tenu à moins de 5° du sommet sur les 3 dernières secondes."""
import sys, copy, json
import numpy as np
import commande as c, pendule as P

N = int(sys.argv[1]) if len(sys.argv) > 1 else 40
Gp, G0, Eref = 0.45, 0.55, float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
SEUIL = float(sys.argv[3]) if len(sys.argv) > 3 else 15.0
VMAX = float(sys.argv[4]) if len(sys.argv) > 4 else 3.0
pn = P.Params()
A, B, tt0 = c.lineariser(pn, G0)
K, Az, Bz = c.lqr_retard(A, B, np.diag([100, 1, 0.1, 0.001]), np.array([[10]]))
rng = np.random.default_rng(1114)
res = []
for i in range(N):
    pv = copy.copy(pn)
    sT = rng.uniform(0.85, 1.15); pv.tk *= sT; pv.tc *= sT
    pv.CJ *= rng.uniform(0.5, 2.0); pv.bJ *= rng.uniform(0.5, 2.0)
    pv.w02 *= rng.uniform(0.97, 1.03)
    pv.s_td += rng.uniform(0, 0.010); pv.tau_m *= rng.uniform(0.7, 1.3); pv.t_d += rng.uniform(0, 0.01)
    if pv.kp: pv.kp *= rng.uniform(0.7, 1.3)
    loi = c.SwingUpCapture(pn, K, G_p=Gp, G0=G0, E_ref=Eref, seuil=SEUIL, vmax=VMAX)   # la loi utilise le modèle nominal
    o = c.simuler_boucle(pv, K, 0.0, (0, 0, 0, 0, 0), T=20.0, loi=loi, bruit=0.3, rng=rng)
    d = np.degrees((o[:, 1] - np.pi + np.pi) % (2 * np.pi) - np.pi)
    ok = abs(d[-6000:]).max() < 5
    res.append(dict(ok=bool(ok), sT=sT, t_bascule=loi.t_bascule, ecart=float(abs(d[-6000:]).max())))
    print(f"{i:2d} poussée×{sT:.2f}  {'OK ' if ok else 'ÉCHEC'}  bascule {loi.t_bascule if loi.t_bascule is None else round(loi.t_bascule, 1)} s  écart final max {abs(d[-6000:]).max():6.1f}°", flush=True)
n_ok = sum(r["ok"] for r in res)
print(f"\nsuccès : {n_ok}/{N} (E_ref {Eref}, pompage {Gp*100:.0f} %, LQR {G0*100:.0f} %)")
json.dump(res, open(f"/tmp/robustesse_E{Eref}.json", "w"), indent=1)
