"""Rejeu en boucle ouverte de segments de journaux sur une grille de sous-pas de 0,5 ms (temps ESP32).
Entrées : commandes de tête φ_cmd (#L, par tick), gaz à l'ESC (#C, ‰), codeur (#C). Sortie : segments prêts pour JAX."""
import numpy as np, journaux as J
H, NS = 0.0005, 20
QA = J.QA

def wrap(x): return (x + np.pi) % (2 * np.pi) - np.pi

def prep(nom):
    d = J.lire(nom)
    C, S, L = d["C"], d["S"], d["L"]
    usC = np.unwrap(C[:, 1], period=2 ** 32) * 1e-6; usS = np.unwrap(S[:, 1], period=2 ** 32) * 1e-6
    # #S du même tick que chaque #L : dernier #S reçu avant la ligne #L (temps hôte)
    iS = np.clip(np.searchsorted(S[:, 0], L[:, 0], side="right") - 1, 0, len(S) - 1)
    tk = usS[iS]                                  # instant ESP32 de chaque tick de décision
    # offset du codeur : α(#L) = cnt·QA − off  (le dernier #C reçu avant la ligne #L)
    iC = np.clip(np.searchsorted(C[:, 0], L[:, 0], side="right") - 1, 0, len(C) - 1)
    off = np.median(C[iC, 2] * QA - L[:, 1])
    return dict(d=d, usC=usC, cnt=C[:, 2], gz=C[:, 3] / 1000.0, tk=tk, u=L[:, 6], phi=L[:, 3], alpha=L[:, 1], tL=L[:, 0],
                off=off, mode=d["Lmode"])

def segment(P, k0, k1, nmax_c=None):
    """Segment de ticks [k0, k1) : grille de sous-pas à partir de tk[k0]. Retourne dict numpy :
    u (nt,), gz_sub (nt·NS,), iC (indices de sous-pas des échantillons codeur), dC (δ codeur, rad, mêmes unités que #L − π)."""
    t0 = P["tk"][k0]; nt = k1 - k0
    tsub = t0 + np.arange(nt * NS) * H
    # gaz ESC : valeur du dernier échantillon #C (bloqué)
    jc = np.clip(np.searchsorted(P["usC"], tsub, side="right") - 1, 0, len(P["usC"]) - 1)
    gz_sub = P["gz"][jc]
    m = (P["usC"] >= t0) & (P["usC"] < tsub[-1])
    iC = np.round((P["usC"][m] - t0) / H).astype(int)
    dC = wrap(P["cnt"][m] * QA - P["off"] - np.pi)
    return dict(u=P["u"][k0:k1], phi=P["phi"][k0:k1], gz_sub=gz_sub, iC=iC, dC=dC, t0=t0, k0=k0, k1=k1)

def empiler(segs, nt):
    """Empile des segments (même nt ticks, codeur rembourré) pour vmap."""
    n = len(segs); ncm = max(len(s["iC"]) for s in segs)
    U = np.zeros((n, nt)); PH = np.zeros((n, nt)); G = np.zeros((n, nt * NS)); IC = np.zeros((n, ncm), int); DC = np.zeros((n, ncm)); MC = np.zeros((n, ncm))
    for i, s in enumerate(segs):
        k = min(nt, len(s["u"]))
        U[i, :k] = s["u"][:k]; U[i, k:] = s["u"][k - 1]; PH[i, :k] = s["phi"][:k]; PH[i, k:] = s["phi"][k - 1]
        G[i, :k * NS] = s["gz_sub"][:k * NS]; G[i, k * NS:] = s["gz_sub"][min(k * NS, len(s["gz_sub"])) - 1]
        c = len(s["iC"]); IC[i, :c] = s["iC"]; DC[i, :c] = s["dC"]; MC[i, :c] = 1
        MC[i, :c] *= (s["iC"] < k * NS)
    return dict(U=U, PH=PH, G=G, IC=IC, DC=DC, MC=MC)
