"""Simulation de la loi de pompage (même logique que banc/essais/pompage.py), trajectoire complète."""
import numpy as np
import pendule as P
def sim_pompage_traj(p, G, PHM, FRAC, V, T=14.0, h=0.0005):
    n = int(T / h); PH = np.radians(PHM)
    al = v = phi = w = tt = 0.0; phic = 0.0; pompe = True; hist = []; west = 0.0; out = np.empty(n)
    cmdb = [0.0] * (int(round(p.s_td / h)) + 1); gb = [0.0] * (int(round(p.t_d / h)) + 1)
    for k in range(n):
        if k % 20 == 0:
            hist = (hist + [al])[-2:]
            if len(hist) == 2: west = (hist[1] - hist[0]) / 0.01
            E = (0.5 * west**2 + p.w02 * (1 - np.cos(al))) / (2 * p.w02)
            if pompe and E >= FRAC: pompe = False
            phic = (-PH * np.sign(west) if abs(west) > 0.05 else (phic if phic else PH)) if pompe else 0.0
        cmdb.append(phic); c = cmdb.pop(0); gb.append(G if pompe else 0.0); gv = gb.pop(0)
        ww = P.acc_servo(p, phi, w, c); w += h * ww; phi += h * w
        tt += (p.t_ss(gv, V) - tt) * (1 - np.exp(-h / p.tau_m))
        v += h * P.acc_bras(p, al, v, phi, w, ww, tt); al += h * v
        out[k] = al
    return np.arange(n) * h, out
