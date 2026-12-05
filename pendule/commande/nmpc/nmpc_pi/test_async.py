#!/usr/bin/env python3
"""Validation de nmpc_async.Planificateur : simulation cadencée en temps réel (10 ms), processus NMPC séparé, repli
pompage/LQR du banc quand aucun plan n'est valable. Usage : python test_async.py build/c25 [T] [ralenti]
(ralenti : temps de calcul ajouté dans le solveur pour imiter le Pi, en s, ex. 0.017)."""
import os, sys, time, math
import numpy as np
ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ICI); sys.path.insert(0, os.path.join(ICI, "sim_pi"))
import pendule as P, commande_pi as C
import nmpc_async as NA
rep = sys.argv[1]; T = float(sys.argv[2]) if len(sys.argv) > 2 else 15.0; ral = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
if ral:   # ralentir le solveur dans le processus fils (imite le Pi)
    orig = NA._travail
    def lent(rep, conn, g, opts):
        import nmpc_c
        f0 = nmpc_c.NmpcC.__init__
        def init(self, *a, **k):
            f0(self, *a, **k)
            d0 = self.L.nmpc_decide
            def dec(*x):
                d0(*x); time.sleep(ral * float(np.exp(0.6 * np.random.randn())))
            self.L = type("L", (), {n: getattr(self.L, n) for n in ("nmpc_set_nr", "nmpc_set_hist", "nmpc_propager", "nmpc_observe", "nmpc_set_shift", "nmpc_plan")})
            self.L.nmpc_decide = staticmethod(dec)
        nmpc_c.NmpcC.__init__ = init
        orig(rep, conn, g, opts)
    NA._travail = lent
p = P.Params(); pl = NA.Planificateur(rep, g_init=0.0)
K = np.array([-5.82, -1.11, 0.057]); W02 = p.w02
st = dict(n=0, r=0, prev=(0.0, 0.0)); t0 = [None]
def loi(t, m, u_prec):
    if t0[0] is None: t0[0] = time.perf_counter()
    while time.perf_counter() < t0[0] + t: time.sleep(0.0003)
    k = int(round(t / 0.01)); pl.vivant(k)
    c, age, _ = pl.commande(k)
    if c is None:
        st["r"] += 1
        d = (m[0] - math.pi + math.pi) % (2 * math.pi) - math.pi
        if abs(d) < math.radians(30): c = (float(np.clip(-(K @ [d, m[1], st["prev"][0]]), -1.4, 1.4)), 0.55)
        else:
            E = (0.5 * m[1] ** 2 + W02 * (1 - math.cos(m[0]))) / (2 * W02)
            c = (-math.radians(80) * math.copysign(1, m[1] * (1.1 - E)) if abs(m[1]) > 0.05 else 1.4, 0.45)
    else:
        st["n"] += 1
    c = (c[0], min(c[1], 0.65)); pl.envoyer(k, m, c[0], c[1]); st["prev"] = c
    return c
o = C.simuler_boucle(p, None, 0.0, (0, 0, 0, 0, 0), T=T, loi=loi, bruit=0.3, rng=np.random.default_rng(1))[::20]
pl.fermer()
d = np.degrees((o[:, 1] - np.pi + np.pi) % (2 * np.pi) - np.pi); t = o[:, 0]
tm = next((t[k] for k in range(len(t) - 200) if (abs(d[k:k + 200]) < 10).all()), None)
print(f"{rep} ralenti {ral}: montée {tm}, |δ| fin max {abs(d[-300:]).max():.2f}°, ticks sur plan {st['n']}, repli {st['r']}, "
      f"relances {pl.n_relance}, avance A {pl.dernier[7] if pl.dernier else None}")
