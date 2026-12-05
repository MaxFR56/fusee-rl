"""Extrait de ../sim/commande.py (Mesure, simuler_boucle), sans scipy, pour le Pi — copie du 15/11/2026."""
import numpy as np
import pendule as P
TS = 0.01


class Mesure:
    """Codeur (0,15°) et servo (0,088°) quantifiés, vitesses par différence + filtre du 1er ordre (τ = 15 ms)."""
    def __init__(self, tau=0.015):
        self.pa = self.pp = None; self.va = self.vp = 0.0; self.k = TS / (TS + tau)
    def __call__(self, a, phi):
        am = np.round(a / (2 * np.pi / 2400)) * (2 * np.pi / 2400)
        pm = np.round(phi / (2 * np.pi / 4096)) * (2 * np.pi / 4096)
        if self.pa is not None:
            self.va += self.k * ((am - self.pa) / TS - self.va)
            self.vp += self.k * ((pm - self.pp) / TS - self.vp)
        self.pa, self.pp = am, pm
        return am, self.va, pm, self.vp


def simuler_boucle(p, K, G0, x_init, T=8.0, V=11.7, loi=None, h=0.0005, bruit=0.0, rng=None, retard=0, umax=80.0):
    """Simulation non linéaire complète (frottement sec, servo saturé et retardé, poussée retardée) en boucle fermée à 100 Hz.
    loi(t, mesure, u_prec) -> (φ_cmd, gaz) ; par défaut LQR au sommet à gaz G0."""
    n = int(T / h); sub = int(round(TS / h))
    a, v, phi, w, tt = x_init
    mes = Mesure(); u_prec = 0.0; u_app = 0.0; gaz = G0
    fu = [0.0] * retard; fg = [G0] * retard     # retard ajouté (pas de 10 ms) sur la tête et le gaz
    cmdb = [0.0] * (int(round(p.s_td / h)) + 1); gb = [G0] * (int(round(p.t_d / h)) + 1)
    out = np.empty((n, 7))
    for k in range(n):
        if k % sub == 0:
            m = mes(a, phi)
            if loi is None:
                z = np.array([(m[0] - np.pi + np.pi) % (2 * np.pi) - np.pi, m[1], m[2], m[3], u_prec])
                u = float(-(K @ z)[0]); g = G0
            else:
                u, g = loi(k * h, m, u_prec)
            u = float(np.clip(u, np.radians(-umax), np.radians(umax)))
            u_app, u_prec = u_prec, u            # un pas de retard de calcul/transmission
            gaz = g
            if retard:
                fu.append(u_app); u_app = fu.pop(0); fg.append(gaz); gaz = fg.pop(0)
        cmdb.append(u_app); c = cmdb.pop(0); gb.append(gaz); gv = gb.pop(0)
        ww = P.acc_servo(p, phi, w, c); w += h * ww; phi += h * w
        tt += (p.t_ss(gv, V) - tt) * (1 - np.exp(-h / p.tau_m))
        acc = P.acc_bras(p, a, v, phi, w, ww, tt)
        if bruit and rng is not None: acc += bruit * rng.standard_normal()
        v += h * acc; a += h * v
        out[k] = (k * h, a, v, phi, w, tt, gaz)
    return out


