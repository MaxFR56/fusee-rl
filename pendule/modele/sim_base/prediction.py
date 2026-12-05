#!/usr/bin/env python3
"""Prédiction AVANT essai et comparaison réalité / simulation — 14/11/2026.

  python3 prediction.py predire sequence.json sortie.npz      (séquence de banc/essais/essai_seq.py, départ au repos)
  python3 prediction.py comparer essai.log prediction.npz figure.png [--titre "…"]
La prédiction applique les mêmes rampes de gaz que le firmware (montée 5 ‰/ms, descente 15 ‰/ms), la même limite de
tête (925-3180), le modèle du servo, la poussée en place (avec avance de l'hélice) et une tension de bus modélisée.
La comparaison superpose α mesuré / α prédit (et φ, gaz, bus) et donne les écarts.
"""
import sys, json, math
import numpy as np
import pendule as P

DT = 0.002
V0, KV = 12.02, 2.0          # bus : V = V0 − KV·gaz² (ajusté sur les paliers E du 14/11 : 11,53 V à 50 %)


def bus(g):
    return V0 - KV * g * g


def consignes(seq, t):
    """φ_cmd (rad) et gaz demandé (fraction) sur la grille t, comme essai_seq.py."""
    p = P.Params()
    phi = np.zeros_like(t); g = np.zeros_like(t)
    pos = None
    ponct = sorted([e for e in seq["etapes"] if "cmd" in e], key=lambda e: e["t"])
    k = 0
    for i, ti in enumerate(t):
        while k < len(ponct) and ponct[k]["t"] <= ti:
            c = ponct[k]["cmd"]
            if c.startswith("v"): pos = min(3180, max(925, int(c[1:])))
            k += 1
        for e in seq["etapes"]:
            if "sinus" in e and e["t0"] <= ti < e["t1"]:
                s = e["sinus"]; pos = min(3180, max(925, int(s["centre"] + s["amp_deg"] * 4096 / 360 * math.sin(2 * math.pi * s["f"] * (ti - e["t0"])))))
            if "gaz" in e and e["t0"] <= ti < e["t1"]:
                g[i] = e["gaz"] / 1000
        phi[i] = 0.0 if pos is None else -(pos - p.phi0) * 2 * math.pi / 4096
    return phi, g


def rampes(g):
    out = np.zeros_like(g); x = 0.0
    for i, gi in enumerate(g):
        d = gi - x
        x += min(d, 0.005 * DT * 1000) if d > 0 else max(d, -0.015 * DT * 1000)
        out[i] = x
    return out


def predire(fseq, fsort):
    seq = json.load(open(fseq))
    t = np.arange(0, seq["duree"], DT)
    phic, g = consignes(seq, t)
    ge = rampes(g); V = bus(ge)
    p = P.Params()
    o = P.simuler(p, (0.0, 0.0, phic[0], 0.0, 0.0), t, ge, V, phi_cmd=phic, h=0.0005)
    np.savez(fsort, t=t, alpha=o[:, 0], phi=o[:, 2], gaz=ge, V=V, phi_cmd=phic, sequence=json.dumps(seq))
    print(f"prédiction : {fsort} ({len(t)} points, α de {np.degrees(o[:, 0].min()):.1f}° à {np.degrees(o[:, 0].max()):.1f}°)")


def comparer(flog, fpred, ffig, titre=""):
    pr = np.load(fpred)
    C = np.array([[float(x) for x in l.split()[1].split(",")[1:5]] for l in open(flog) if " #C," in l])
    S = np.array([[float(x) for x in l.split()[1].split(",")[1:3]] for l in open(flog) if " #S," in l])
    # origine : premier #A (lancement de la séquence) = t 0 de la prédiction
    tA = next(float(l.split()[1].split(",")[1]) for l in open(flog) if " #A," in l)
    tc = (C[:, 0] - tA) / 1e6; ts = (S[:, 0] - tA) / 1e6
    a = np.unwrap((C[:, 1] * 2 * np.pi / 2400 + np.pi) % (2 * np.pi) - np.pi)
    p = P.Params()
    phm = -(S[:, 1] - p.phi0) * 2 * np.pi / 4096
    ap = np.interp(tc, pr["t"], pr["alpha"])
    m = (tc >= 0) & (tc <= pr["t"][-1])
    e = np.degrees(a[m] - ap[m])
    print(f"écart α réel − prédit : rms {np.sqrt(np.mean(e**2)):.2f}°, médiane |e| {np.median(abs(e)):.2f}°, max {abs(e).max():.2f}°"
          f" (α réel de {np.degrees(a[m].min()):.1f}° à {np.degrees(a[m].max()):.1f}°)")
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(4, 1, figsize=(15, 10), sharex=True, gridspec_kw={"height_ratios": [3, 1.3, 1.3, 1]})
    ax[0].plot(tc[m], np.degrees(a[m]), lw=1.3, label="réalité")
    ax[0].plot(pr["t"], np.degrees(pr["alpha"]), "--", lw=1.1, label="simulation (prédite avant l'essai)")
    ax[0].set_ylabel("α bras (°)"); ax[0].grid(); ax[0].legend(); ax[0].set_title(titre)
    ax[1].plot(tc[m], e, lw=.8, color="C3"); ax[1].set_ylabel("écart (°)"); ax[1].grid()
    ax[2].plot(ts, np.degrees(phm), lw=1, label="φ réel"); ax[2].plot(pr["t"], np.degrees(pr["phi"]), "--", lw=1, label="φ simulé")
    ax[2].set_ylabel("tête φ (°)"); ax[2].grid(); ax[2].legend(fontsize=8)
    ax[3].plot(tc[m], C[m, 2] / 10, lw=1, label="gaz réel"); ax[3].plot(pr["t"], pr["gaz"] * 100, "--", lw=1, label="gaz simulé")
    ax3b = ax[3].twinx(); ax3b.plot(tc[m], C[m, 3], lw=.6, color="C2", alpha=.6); ax3b.plot(pr["t"], pr["V"], ":", color="C2"); ax3b.set_ylabel("bus (V)", color="C2")
    ax[3].set_ylabel("gaz (%)"); ax[3].grid(); ax[3].set_xlabel("t (s)")
    plt.tight_layout(); plt.savefig(ffig, dpi=70)
    return dict(rms=float(np.sqrt(np.mean(e**2))), med=float(np.median(abs(e))), max=float(abs(e).max()))


if __name__ == "__main__":
    if sys.argv[1] == "predire":
        predire(sys.argv[2], sys.argv[3])
    else:
        titre = sys.argv[sys.argv.index("--titre") + 1] if "--titre" in sys.argv else ""
        print(json.dumps(comparer(sys.argv[2], sys.argv[3], sys.argv[4], titre)))


def predire_swingup(fsort, eref=1.10, T=30.0):
    """Prédiction du swing-up (banc/essais/swingup.py) : même loi, même K, départ au repos (t = 0 : départ du moteur)."""
    import commande as c
    p = P.Params()
    K = np.array([[-5.817, -1.108, -0.016, -0.028, 0.057]])   # gain LQR K_lqr_G55 (z = δα, α̇, φ, φ̇, u_{k-1})
    loi = c.SwingUpCapture(p, K, G_p=0.45, G0=0.55, E_ref=eref, seuil=20, vmax=4)
    o = c.simuler_boucle(p, K, 0.0, (0, 0, 0, 0, 0), T=T, loi=loi)
    np.savez(fsort, t=o[:, 0], alpha=o[:, 1], phi=o[:, 3], gaz=o[:, 6], t_bascule=loi.t_bascule if loi.t_bascule else -1)
    print(f"prédiction swing-up : bascule LQR à {loi.t_bascule} s → {fsort}")


def comparer_swingup(flog, fpred, ffig, titre=""):
    pr = np.load(fpred)
    C = np.array([[float(x) for x in l.split()[1].split(",")[1:5]] for l in open(flog) if " #C," in l])
    S = np.array([[float(x) for x in l.split()[1].split(",")[1:3]] for l in open(flog) if " #S," in l])
    i0 = np.argmax(C[:, 2] > 0); t0 = C[i0, 0]
    tc = (C[:, 0] - t0) / 1e6; ts = (S[:, 0] - t0) / 1e6
    pas0 = round(C[0, 1] / 2400) * 2400
    a = (C[:, 1] - pas0) * 2 * np.pi / 2400
    p = P.Params(); phm = -(S[:, 1] - p.phi0) * 2 * np.pi / 4096
    bas = [float(l.split()[0]) for l in open(flog) if "#BASCULE" in l]
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 1, figsize=(15, 9), sharex=True)
    m = tc > -1
    ax[0].plot(tc[m], np.degrees(a[m]), lw=1.3, label="réalité"); ax[0].plot(pr["t"], np.degrees(pr["alpha"]), "--", lw=1.1, label="simulation (prédite avant)")
    for k in range(-3, 4): ax[0].axhline(180 + 360 * k, ls=":", c="k", lw=.6)
    ax[0].set_ylabel("α (°) — sommet en pointillés"); ax[0].grid(); ax[0].legend(); ax[0].set_title(titre)
    ax[1].plot(ts[ts > -1], np.degrees(phm[ts > -1]), lw=1, label="φ réel"); ax[1].plot(pr["t"], np.degrees(pr["phi"]), "--", lw=1, label="φ simulé")
    ax[1].set_ylabel("tête φ (°)"); ax[1].grid(); ax[1].legend(fontsize=8)
    ax[2].plot(tc[m], C[m, 2] / 10, lw=1, label="gaz réel"); ax[2].plot(pr["t"], pr["gaz"] * 100, "--", lw=1, label="gaz simulé")
    ax[2].set_ylabel("gaz (%)"); ax[2].grid(); ax[2].set_xlabel("t depuis le départ du moteur (s)"); ax[2].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(ffig, dpi=70)
    print(f"bascules réelles (heure Pi) : {bas} ; bascule prédite : {float(pr['t_bascule']):.2f} s après le départ")
