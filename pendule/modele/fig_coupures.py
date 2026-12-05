import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import journaux as J, coupures as CP
def trace(nom, idx, ax, avant=1.0, apres=0.4, tmax=None):
    d = J.lire(nom); S = CP.segments(nom); s = S[idx]
    tC = J.temps_codeur(d); C = d["C"]; L = d["L"]
    t0 = s["tc"]; t1 = s["tf"] + apres if tmax is None else s["tc"] + tmax
    m = (tC > t0 - avant) & (tC < t1); mL = (L[:, 0] > t0 - avant) & (L[:, 0] < t1)
    # δ codeur : offset via #L
    k = np.argmin(np.abs(tC - L[mL][0, 0]))
    dl = CP.wrap(L[mL][0, 1] - np.pi); off = C[k, 2] - dl / J.QA
    ax[0].plot(tC[m] - t0, np.degrees((C[m, 2] - off) * J.QA), lw=.8); ax[0].set_ylabel("δ (°)")
    ax[0].set_title("%s coupure %d (durée %.2f s)" % (nom, idx, s["duree"]))
    ax[1].plot(L[mL, 0] - t0, np.degrees(L[mL, 3]), label="φ mes"); ax[1].plot(L[mL, 0] - t0, np.degrees(L[mL, 6]), label="φ cmd", lw=.7)
    ax[1].set_ylabel("φ (°)"); ax[1].legend(fontsize=7)
    mT = (d["T"][:, 0] > t0 - avant) & (d["T"][:, 0] < t1)
    ax[2].plot(d["T"][mT, 0] - t0, d["T"][mT, 3], label="d̂"); ax[2].plot(L[mL, 0] - t0, L[mL, 7] / 1000, label="gaz")
    ax[2].legend(fontsize=7)
    for a in ax: a.axvline(0, c="k", lw=.5); a.grid(alpha=.3)
fig, axs = plt.subplots(3, 4, figsize=(20, 9), sharex="col")
trace("tete2_pure", 0, axs[:, 0]); trace("tete2_pure2", 3, axs[:, 1]); trace("tete2_hyb", 7, axs[:, 2]); trace("tete2_hyb", 15, axs[:, 3], tmax=33)
plt.tight_layout(); plt.savefig("figures/coupures_tete2.png", dpi=80)
