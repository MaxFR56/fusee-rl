#!/usr/bin/env python3
"""Identification du bras seul sur des lâchers libres (moteur coupé, tête tenue) — 14/11/2026.

Modèle (φ fixe, φ̇ = 0), α = angle depuis le bas (rad) :
    α̈ = −w0² sin(α − α_eq) − βv α̇ − γc tanh(α̇/ε) − κa α̇|α̇|
  w0² = m g r_cg / J,  βv = b/J,  γc = C/J,  κa = c_a/J   (ε = 0,005 rad/s, comme le servo)
Chaque train d'oscillation est simulé depuis son premier extrême libre (α̇ = 0) ; moindres carrés
sur tous les trains à la fois, arrêtés quand l'amplitude passe sous AMP_MIN (le collage n'est pas modélisé).
Usage : python3 ident_lachers.py fichier.log [fichier2.log …]
"""
import sys, json
import numpy as np
from scipy.signal import savgol_filter
from scipy.optimize import least_squares

DT = 0.002
EPS = 0.005
AMP_MIN = np.radians(1.0)
PAS_RAD = 2 * np.pi / 2400
# trains à exclure (fichier, t début min, t début max) : 14/11, grand lâcher arrêté à la main
EXCLURE = [("lacher_grand.log", 318, 334)]
MODELE = "complet"   # paramètres : w0², b/J, C/J, c_a/J, α_eq, k_s (raideur des câbles)


def charger(f):
    L = [l.split()[1] for l in open(f) if ' #C,' in l]
    d = np.array([[float(x) for x in l.split(',')[1:3]] for l in L])
    us = np.unwrap(d[:, 0], period=2**32)
    a = d[:, 1] * PAS_RAD
    a = (a + np.pi) % (2 * np.pi) - np.pi      # bras revenu au bas après un tour complet : même repère
    return (us - us[0]) / 1e6, a


def trains(t, a):
    """Découpe en trains libres : depuis l'extrême après lequel les amplitudes décroissent jusqu'à l'arrêt."""
    v = savgol_filter(a, 41, 3, deriv=1, delta=DT)
    ext = np.where(np.diff(np.sign(v)) != 0)[0] + 1
    ext = [i for i in ext if abs(a[i]) > np.radians(0.6)]
    out, cur = [], []
    for i in ext:
        if cur and (t[i] - t[cur[-1]] > 1.2 or abs(a[i]) > abs(a[cur[-1]]) * 1.02):
            out.append(cur); cur = []
        cur.append(i)
    out.append(cur)
    res = []
    for c in out:
        # extrêmes alternés et décroissants, au moins 6
        c = [i for i in c]
        while len(c) > 1 and np.sign(a[c[0]]) == np.sign(a[c[1]]):
            c = c[1:]
        if len(c) < 6:
            continue
        fin = next((k for k in range(len(c)) if abs(a[c[k]]) < AMP_MIN), len(c) - 1)
        if fin < 5 or abs(a[c[0]]) < np.radians(5):
            continue
        res.append((c[0], c[fin]))
    return res


def simuler(p, a0, n):
    w02, bv, gc, ka, aeq, ks = p
    a, v = a0, 0.0
    out = np.empty(n)
    def f(a, v):
        return -w02 * np.sin(a - aeq) - ks * (a - aeq) - bv * v - gc * np.tanh(v / EPS) - ka * v * abs(v)
    for k in range(n):
        out[k] = a
        k1a, k1v = v, f(a, v)
        k2a, k2v = v + DT / 2 * k1v, f(a + DT / 2 * k1a, v + DT / 2 * k1v)
        k3a, k3v = v + DT / 2 * k2v, f(a + DT / 2 * k2a, v + DT / 2 * k2v)
        k4a, k4v = v + DT * k3v, f(a + DT * k3a, v + DT * k3v)
        a += DT / 6 * (k1a + 2 * k2a + 2 * k3a + k4a)
        v += DT / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
    return out


def main():
    segs = []
    for f in sys.argv[1:]:
        t, a = charger(f)
        for i, j in trains(t, a):
            if any(f.endswith(n) and t1 <= t[i] <= t2 for n, t1, t2 in EXCLURE):
                print(f"  exclu : {f.split('/')[-1][:22]} t={t[i]:.1f} s"); continue
            if np.max(np.abs(np.diff(a[i:j]))) > 0.5:   # saut de repliement en cours de train : ignoré
                continue
            segs.append((f, t[i], a[i:j]))
    print(f"{len(segs)} trains libres")
    for f, t0, s in segs:
        print(f"  {f.split('/')[-1][:22]} t={t0:6.1f} s  départ {np.degrees(s[0]):+6.1f}°  durée {len(s) * DT:5.1f} s")

    def residus(p):
        r = []
        for _, _, s in segs:
            sim = simuler(p, s[0], len(s))
            r.append((sim - s) / np.sqrt(len(s)) / max(abs(s[0]), 0.05))
        return np.concatenate(r)

    p0 = [22.8, 0.1, 0.15, 0.005, 0.0, 0.0]
    sol = least_squares(residus, p0, bounds=([5, 0, 0, 0, -0.05, -5], [60, 5, 5, 1, 0.05, 5]), x_scale=[10, 0.1, 0.1, 0.01, 0.01, 0.1])
    w02, bv, gc, ka, aeq, ks = sol.x
    J_cad = 0.12009; mgr = 0.981397 * 9.81 * 0.28583
    print(f"\nw0² = {w02:.3f} s⁻²  → f0 = {np.sqrt(w02) / 2 / np.pi:.4f} Hz, période petits angles {2 * np.pi / np.sqrt(w02):.4f} s")
    print(f"  (prédit pesée+CAD, sans cage : w0² = {mgr / J_cad:.3f}, f0 = {np.sqrt(mgr / J_cad) / 2 / np.pi:.4f} Hz)")
    print(f"b/J = {bv:.4f} s⁻¹   C/J = {gc:.4f} rad/s²   c_a/J = {ka:.5f}   α_eq = {np.degrees(aeq):+.3f}°   k_s = {ks:+.4f} s⁻²")
    print(f"avec J = mgr/w0² ({mgr:.3f} N·m / w0²) = {mgr / w02:.4f} kg·m² : b = {bv * mgr / w02:.5f} N·m·s, C = {gc * mgr / w02:.4f} N·m, c_a = {ka * mgr / w02:.5f} N·m·s²")
    errs = []
    for _, _, s in segs:
        e = simuler(sol.x, s[0], len(s)) - s
        errs.append(np.degrees(np.sqrt(np.mean(e**2))))
    print(f"erreur rms par train : médiane {np.median(errs):.3f}°, max {max(errs):.3f}°")
    json.dump({"ks": ks, "w02": w02, "b_J": bv, "C_J": gc, "ca_J": ka, "alpha_eq": aeq, "fichiers": sys.argv[1:],
               "rms_deg": errs}, open("/tmp/ident_lachers.json", "w"), indent=1)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        n = min(len(segs), 6)
        fig, ax = plt.subplots(n, 1, figsize=(14, 2.3 * n))
        for k in range(n):
            _, t0, s = segs[k]; tt = np.arange(len(s)) * DT
            ax[k].plot(tt, np.degrees(s), lw=1, label="mesure")
            ax[k].plot(tt, np.degrees(simuler(sol.x, s[0], len(s))), lw=1, ls="--", label="modèle")
            ax[k].grid(); ax[k].set_ylabel("α (°)")
        ax[0].legend(); ax[-1].set_xlabel("t (s)")
        plt.tight_layout(); plt.savefig("/tmp/ident_lachers.png", dpi=70)
    except Exception as e:
        print("figure :", e)


if __name__ == "__main__":
    main()
