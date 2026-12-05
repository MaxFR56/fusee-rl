"""Portage C = Python ? Même épisode nominal (montée 12 s, sans bruit) : NMPC Python (../nmpc, base) contre C (ref40)."""
import os, sys, time
import numpy as np
ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ICI, "..", "nmpc")); sys.path.insert(0, os.path.join(ICI, "..", "sim"))
import nmpc as N, pendule as P, commande as C
from nmpc_c import NmpcC
p = P.Params()
rep = sys.argv[1] if len(sys.argv) > 1 else "build/ref40"
split = len(sys.argv) > 2 and sys.argv[2] == "1"
res = {}
for nom in ("py", "c"):
    loi = N.Nmpc(N.Reglage(), g_init=0.0) if nom == "py" else NmpcC(rep, split=split)
    t0 = time.perf_counter()
    o = C.simuler_boucle(p, None, 0.0, (0, 0, 0, 0, 0), T=12.0, loi=loi)
    res[nom] = o[::20]
    d = np.degrees((o[:, 1] - np.pi + np.pi) % (2*np.pi) - np.pi)
    print(nom, "bascule", loi.t_bascule, "|δ| fin max %.2f°" % abs(d[-6000:]).max(), "calc méd %.3f ms" % (1e3*np.median(loi.t_calc)),
          "statuts", np.unique(loi.statuts, return_counts=True), "durée %.1f s" % (time.perf_counter()-t0))
e = np.degrees(np.abs(res["py"][:, 1] - res["c"][:, 1]))
print("écart α py/c : max %.3f° ; à 2 s %.3f°, 4 s %.3f°" % (e.max(), e[200], e[400]))
