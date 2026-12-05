"""Montée à énergie minimale : optimisation de trajectoire (CasADi + IPOPT, tir multiple) — 15/11/2026.

Modèle nominal lissé (sim/pendule.py) : états (α, α̇, φ, T̃) ; entrées φ_cmd (le servo suit en
1er ordre de 25 ms, vitesse ≤ 9 rad/s) et gaz ; poussée du 1er ordre (τ_m) ; avance de l'hélice ; frottements lissés.
Coût : énergie électrique ∫ P dt (moteur + servo, cf. energie.py) ; départ au repos en bas ; arrivée au sommet à
vitesse nulle, tête au centre, à T fixé ; on balaie T. Gaz ∈ [0, 0,8], tête ±80°.
Sortie : resultats/traj_T*.npz, resultats/traj_bilan.json
"""
import json, sys
import casadi as ca
import numpy as np
import os
PENDULE_RL = os.environ.get("PENDULE_RL", "pendule_RL")   # racine du projet d'origine du banc (journaux bruts, paramètres)
sys.path.insert(0, PENDULE_RL + "/sim")
import pendule as P

p = P.Params()
A, G = 0.5434, 9.81
R_EFF, KT_M, KQ, Q0, KTH = 0.11, 5.0e-3, 1.62e-8, 0.010, 1.57e-6
TAU_S, W_S_MAX = 0.025, 9.0
J_R = 8.6e-6                      # inertie rotor + hélice (kg·m², estimée)
MONTEE, DESCENTE = 5.0, 15.0      # rampes du firmware (fraction de gaz par seconde : 5 ‰/ms, 15 ‰/ms)
r2 = p.eta * G / (A * p.w02)


def tss(g, V=11.6):
    x = ca.fmax(g * V - p.tx0, 0) + 1e-4
    x = 0.5 * (g * V - p.tx0 + ca.sqrt((g * V - p.tx0) ** 2 + 1e-4))       # max lissé
    return p.s_T * (p.tk * x * x + p.tc * x)


def f(x, u):
    a, v, phi, tt, g = x[0], x[1], x[2], x[3], x[4]
    phic, rg = u[0], u[1]          # rg : vitesse de variation du gaz (bornée par les rampes du firmware)
    w = ca.fmin(ca.fmax((phic - phi) / TAU_S, -W_S_MAX), W_S_MAX)
    om = ca.sqrt(ca.fmax(tt, 1e-6) * p.mgr / KTH)
    te = tt * (1 - (-A * v * ca.sin(phi)) / (p.kp * om))
    J = 1 - 2 * p.eta * (1 - ca.cos(phi))
    dv = (p.w02 * (-(1 - r2) * ca.sin(a) - r2 * ca.sin(a + phi) - A * te * ca.sin(phi))
          - p.bJ * v - p.CJ * ca.tanh(v / 0.05) - p.caJ * v * ca.sqrt(v * v + 1e-3)) / J
    return ca.vertcat(v, dv, w, (tss(g) - tt) / p.tau_m, rg), w


def puissance(x, u, w, dtt):
    tt, g = x[3], x[4]; om = ca.sqrt(ca.fmax(tt, 1e-6) * p.mgr / KTH)
    I = (Q0 + KQ * om * om) / KT_M * (g / (g + 0.01))           # ~0 quand le gaz est nul
    # énergie cinétique du rotor : J_r·Ω·dΩ/dt quand il accélère (non récupérée au freinage : hacheur)
    dom = 0.5 * om / ca.fmax(tt, 1e-6) * dtt
    pk = J_R * om * dom; pk = 0.5 * (pk + ca.sqrt(pk * pk + 1e-4))
    return R_EFF * I * I + KT_M * om * I + pk + 11.6 * 1.2 * (w / W_S_MAX) ** 2 * 0.3


def resoudre(T, N=None, x_init=None):
    N = N or int(T / 0.02)
    dt = T / N
    opti = ca.Opti()
    X = opti.variable(5, N + 1); U = opti.variable(2, N)
    Ecout = 0
    for k in range(N):
        xk, uk = X[:, k], U[:, k]
        k1, w1 = f(xk, uk); k2, w2 = f(xk + dt / 2 * k1, uk); k3, w3 = f(xk + dt / 2 * k2, uk); k4, w4 = f(xk + dt * k3, uk)
        opti.subject_to(X[:, k + 1] == xk + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4))
        Ecout += dt * puissance(xk, uk, w1, k1[3])
    opti.subject_to(X[:, 0] == ca.vertcat(0, 0, 0, 0, 0))
    opti.subject_to(X[0, N] == np.pi); opti.subject_to(X[1, N] == 0); opti.subject_to(X[2, N] == 0)
    opti.subject_to(opti.bounded(-np.radians(80), U[0, :], np.radians(80)))
    opti.subject_to(opti.bounded(-DESCENTE, U[1, :], MONTEE))
    opti.subject_to(opti.bounded(0, X[4, :], 0.8))
    opti.subject_to(opti.bounded(-np.radians(85), X[2, :], np.radians(85)))
    opti.subject_to(X[3, :] >= 0)
    opti.minimize(Ecout + 1e-4 * ca.sumsqr(U[1, :]))
    # initialisation : pompage nominal (oscillation croissante)
    t = np.linspace(0, T, N + 1)
    om0 = np.sqrt(p.w02)
    opti.set_initial(X[0, :], np.pi * (t / T) ** 2 * np.cos(om0 * t * 0) if x_init is None else x_init[0])
    opti.set_initial(X[4, :], 0.4)
    opti.set_initial(U[0, :], np.radians(60) * np.sign(np.sin(om0 * t[:-1] + 0.5)))
    opti.solver("ipopt", {"print_time": False}, {"max_iter": 3000, "print_level": 0, "tol": 1e-5, "acceptable_tol": 1e-3})
    try:
        sol = opti.solve(); st = "optimal"
    except RuntimeError:
        sol = opti.debug; st = "non convergé"
    Xs, Us = sol.value(X), sol.value(U)
    return dict(T=T, statut=st, E=float(sol.value(Ecout)), X=Xs, U=Us, t=t)


if __name__ == "__main__":
    bilan = []
    for T in [float(x) for x in (sys.argv[1:] or ["4", "6", "8", "10", "15"])]:
        r = resoudre(T)
        np.savez(f"resultats/traj_T{T:g}.npz", X=r["X"], U=r["U"], t=r["t"])
        g = r["X"][4]; on = (g > 0.05).mean()
        print(f"T = {T:4.1f} s : {r['statut']}, énergie {r['E']:6.1f} J, gaz moyen {g.mean()*100:4.1f} %, moteur allumé {on*100:3.0f} % du temps", flush=True)
        bilan.append(dict(T=T, statut=r["statut"], E=r["E"], gaz_moy=float(g.mean()), frac_on=float(on)))
    json.dump(bilan, open("resultats/traj_bilan.json", "w"), indent=1)
