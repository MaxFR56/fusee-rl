#!/usr/bin/env python3
"""Enregistre des épisodes simulés (PC de calcul) du NMPC C : mesures et décisions à chaque pas → rejeu/<build>_<scén>.npz.
Sert au banc de temps sur le Pi (bench_pi.py) : mêmes entrées → mêmes décisions attendues (contrôle aarch64 = x86).
Usage : python enreg_sim.py build/c25 [split 0/1]"""
import os, sys
import numpy as np
ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ICI); sys.path.insert(0, os.path.join(ICI, "..", "nmpc")); sys.path.insert(0, os.path.join(ICI, "..", "sim"))
import pendule as P, commande as C, evaluation as E
from nmpc_c import NmpcC
rep = sys.argv[1]; split = (sys.argv[2] == "1") if len(sys.argv) > 2 else True


class Enr:
    def __init__(self, loi): self.loi, self.T, self.M, self.O = loi, [], [], []
    def __call__(self, t, m, u):
        r = self.loi(t, m, u); self.T.append(t); self.M.append(np.array(m, float)); self.O.append(self.loi.out[:15].copy()); return r
    def forcer(self, u, g): self.loi.forcer(u, g)


os.makedirs(os.path.join(ICI, "rejeu"), exist_ok=True)
for sc, T, cpl in (("montee", 20.0, ()), ("couples", 60.0, E.COUPLES[:6])):
    pv, rng = E.tirage(0)
    sommet = sc != "montee"
    G0 = 0.55 if sommet else 0.0
    x0 = (np.pi + 0.1, 0.0, 0.0, 0.0, pv.t_ss(0.55, 11.7)) if sommet else (0, 0, 0, 0, 0)
    loi = NmpcC(rep, split=split, g_init=G0)
    enr = Enr(loi)
    env = E.Enveloppe(enr, pv, couples=cpl, g_max=0.65)
    o = C.simuler_boucle(pv, None, G0, x0, T=T, loi=env, bruit=0.3, rng=rng)
    nom = os.path.basename(os.path.normpath(rep))
    np.savez(os.path.join(ICI, "rejeu", f"{nom}_{sc}.npz"), t=np.array(enr.T), m=np.array(enr.M), out=np.array(enr.O), G0=G0, split=split)
    d = np.degrees(E.wrap(o[::20, 1] - np.pi))
    print(nom, sc, "bascule", loi.t_bascule, "fin %.2f°" % abs(d[-300:]).max(), "échecs", sum(g >= 10 for g in loi.genres))
