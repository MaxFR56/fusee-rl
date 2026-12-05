"""Segments « moteur coupé » des essais tête seule (#T phase coupé) : durées, état à la coupure, tête, relances."""
import numpy as np, journaux as J
QA = J.QA

def wrap(x): return (x + np.pi) % (2 * np.pi) - np.pi

def segments(nom):
    d = J.lire(nom)
    T, ph = d["T"], d["Tph"]; L = d["L"]
    tT = T[:, 0]
    out = []
    i = 0
    while i < len(T):
        if ph[i] == "coupé" and (i == 0 or ph[i - 1] != "coupé"):
            j = i
            while j + 1 < len(T) and ph[j + 1] == "coupé": j += 1
            tc, tf = tT[i], tT[j]
            suite = ph[j + 1] if j + 1 < len(T) else "fin"
            ev = [e for te, e in zip(d["ev_t"], d["ev"]) if tc - 1e-3 <= te <= tf + 0.1 and "perdu" in e]
            mL = (L[:, 0] >= tc) & (L[:, 0] <= tf)
            out.append(dict(nom=d["nom"], tc=tc, tf=tf, duree=tf - tc + 0.01, suite=suite, perdu=bool(ev),
                            d_hat=T[i, 3], net=T[i, 4], z=T[i, 1], phi_max=np.degrees(np.abs(L[mL, 3]).max()) if mL.any() else np.nan,
                            phi_rms=np.degrees(np.sqrt(np.mean(L[mL, 3] ** 2))) if mL.any() else np.nan,
                            sat=float(np.mean(np.abs(L[mL, 6]) > np.radians(79))) if mL.any() else np.nan,
                            delta0=np.degrees(wrap(L[mL, 1][0] - np.pi)) if mL.any() else np.nan))
            i = j + 1
        else:
            i += 1
    return out

if __name__ == "__main__":
    import sys
    for nom in sys.argv[1:]:
        S = segments(nom)
        d = J.lire(nom); T = d["T"]; ph = d["Tph"]
        tot = T[-1, 0] - T[0, 0]
        print("== %s : %d coupures, phases %s" % (nom, len(S), {p: int((ph == p).sum()) for p in set(ph)}))
        for s in S:
            print("  tc %6.2f durée %5.2f s suite %-8s perdu %d d̂ %+.3f net %+.4f° δ0 %+.2f° |φ|max %4.1f° rms %4.1f° sat %.2f" % (
                s["tc"], s["duree"], s["suite"], s["perdu"], s["d_hat"], np.degrees(s["net"]), s["delta0"], s["phi_max"], s["phi_rms"], s["sat"]))
