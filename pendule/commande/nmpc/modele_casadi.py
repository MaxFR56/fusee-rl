#!/usr/bin/env python3
"""Modèle CasADi du pendule RL pour le NMPC (15/11/2026) — même physique que sim/pendule.py, lissée pour le solveur.

État x = (α, α̇, φ, φ̇, T̃) (α = 0 en bas, π au sommet ; T̃ = T/mgr en m⁻¹) ; entrées u = (φ_cmd, gaz).
Paramètres en ligne p = (d, s_T, V) : d = accélération parasite estimée du bras (rad/s², terme « sans biais »),
s_T = échelle de poussée (1 = nominal), V = tension du bus.

Lissages :
  - frottement sec du pivot  C·tanh(v/ε_v), ε_v = 0,02 rad/s (0,005 dans le simulateur) ;
  - frottement sec du servo  F·tanh(w/ε_s), ε_s = 0,5 rad/s (0,0053 : pente F/ε = 13 000 s⁻¹, trop raide pour RK4) ;
  - clips du servo (tension A, courant A_i) retirés de la dynamique → contraintes linéaires
        |ω_s²(φ_cmd − φ) − γ·w| ≤ A,   |ω_s²(φ_cmd − φ) − (γ+β)·w| ≤ A_i ;
  - max(0, ·) de la courbe de poussée et de l'avance de l'hélice → max lisse ; |v| → √(v² + ε²).
Bornes : gaz ∈ [0, 0,8], |φ_cmd| ≤ 80°, |φ| ≤ 80° (état).
`exact=True` garde les clips et les tanh du simulateur (sert à vérifier que le modèle CasADi = pendule.py).
"""
import os, sys
import numpy as np
import casadi as ca

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ICI, "..", "sim"))
import pendule as P            # noqa: E402  (lecture seule)

A_BRAS, G = P.A, P.G
PHI_MAX, GAZ_MAX = np.radians(80.0), 0.80
EPS_V, EPS_S = 0.02, 0.5


def smax(x, e=1e-3):
    """max(x, 0) lisse."""
    return 0.5 * (x + ca.sqrt(x * x + e * e))


def _termes(p, exact, eps_v=EPS_V, eps_s=EPS_S):
    """Fonctions symboliques élémentaires : servo(φ, w, c), poussée établie(gaz, V, s_T), bras(a, v, φ, w, ww, tt, d)."""
    phi, w, c = ca.SX.sym("phi"), ca.SX.sym("w"), ca.SX.sym("c")
    e1 = p.s_ws ** 2 * (c - phi) - p.s_g * w
    if exact:
        ww = ca.fmin(ca.fmax(ca.fmin(ca.fmax(e1, -p.s_A), p.s_A) - p.s_b * w, -p.s_Ai), p.s_Ai) - p.s_F * ca.tanh(w / p.s_eps)
    else:
        ww = e1 - p.s_b * w - p.s_F * ca.tanh(w / eps_s)
    servo = ca.Function("servo", [phi, w, c], [ww])
    gaz, V, sT = ca.SX.sym("gaz"), ca.SX.sym("V"), ca.SX.sym("sT")
    xg = gaz * V - p.tx0
    xg = ca.fmax(xg, 0) if exact else smax(xg, 1e-2)
    pous = ca.Function("pous", [gaz, V, sT], [sT * p.s_T * (p.tk * xg * xg + p.tc * xg)])
    a, v, ww_, tt, d = ca.SX.sym("a"), ca.SX.sym("v"), ca.SX.sym("ww"), ca.SX.sym("tt"), ca.SX.sym("d")
    if p.kp:   # avance de l'hélice : T_eff = T̃·max(0, 1 + a·v·sinφ/(k_p·Ω)), Ω = √(T̃·mgr/k_T)
        if exact:
            om = ca.sqrt(ca.fmax(tt, 1e-12) * p.mgr / p.kT)
            te = ca.if_else(tt > 0, tt * ca.fmax(0, 1 + A_BRAS * v * ca.sin(phi) / (p.kp * om)), tt)
        else:      # T̃/Ω = √(T̃·k_T/mgr) : forme sans division, lisse en T̃ = 0
            te = smax(tt + A_BRAS * v * ca.sin(phi) * ca.sqrt(ca.sqrt(tt * tt + 1e-6)) * np.sqrt(p.kT / p.mgr) / p.kp, 1e-3)
    else:
        te = tt
    r2 = p.eta * G / (A_BRAS * p.w02)
    J = 1 - 2 * p.eta * (1 - ca.cos(phi))
    K = p.kap + p.eta * ca.cos(phi)
    fsec = p.CJ * ca.tanh(v / (P.EPS if exact else eps_v))
    vabs = ca.fabs(v) if exact else ca.sqrt(v * v + 1e-4)
    num = (p.w02 * (-(1 - r2) * ca.sin(a) - r2 * ca.sin(a + phi) - A_BRAS * te * ca.sin(phi))
           - K * ww_ + p.eta * ca.sin(phi) * (2 * v * w + w * w)
           - p.bJ * v - fsec - p.caJ * v * vabs + d)
    bras = ca.Function("bras", [a, v, phi, w, ww_, tt, d], [num / J])
    return servo, pous, bras


def dynamique(p, exact=False):
    """(x, u, par, ẋ, h_servo) symboliques ; p = pendule.Params (nominal). h_servo = (e1, e1 − β·w), à borner par A, A_i."""
    x = ca.SX.sym("x", 5); u = ca.SX.sym("u", 2); par = ca.SX.sym("p", 3)
    servo, pous, bras = _termes(p, exact)
    a, v, phi, w, tt = [x[i] for i in range(5)]
    ww = servo(phi, w, u[0])
    acc = bras(a, v, phi, w, ww, tt, par[0])
    xdot = ca.vertcat(v, acc, w, ww, (pous(u[1], par[2], par[1]) - tt) / p.tau_m)
    e1 = p.s_ws ** 2 * (u[0] - phi) - p.s_g * w
    return x, u, par, xdot, ca.vertcat(e1, e1 - p.s_b * w)


def integrateur(p, dt, n_sous, exact=False):
    """F(x, u, p) sur dt : exact=True → Euler semi-implicite de pendule.simuler (même ordre) ; sinon RK4 lissé."""
    x = ca.SX.sym("x", 5); u = ca.SX.sym("u", 2); par = ca.SX.sym("p", 3)
    h = dt / n_sous
    if exact:
        servo, pous, bras = _termes(p, True)
        a, v, phi, w, tt = [x[i] for i in range(5)]
        tss = pous(u[1], par[2], par[1]); al = 1 - np.exp(-h / p.tau_m)
        for _ in range(n_sous):
            ww = servo(phi, w, u[0]); w = w + h * ww; phi = phi + h * w
            tt = tt + (tss - tt) * al
            v = v + h * bras(a, v, phi, w, ww, tt, par[0]); a = a + h * v
        return ca.Function("F", [x, u, par], [ca.vertcat(a, v, phi, w, tt)])
    f = _f_continue(p)
    xk = x
    for _ in range(n_sous):
        k1 = f(xk, u, par); k2 = f(xk + h / 2 * k1, u, par)
        k3 = f(xk + h / 2 * k2, u, par); k4 = f(xk + h * k3, u, par)
        xk = xk + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return ca.Function("F", [x, u, par], [xk])


def _f_continue(p, exact=False):
    x, u, par, xdot, _ = dynamique(p, exact)
    return ca.Function("f", [x, u, par], [xdot])


def energie(p, a, v):
    """E / E_sommet."""
    return (0.5 * v * v + p.w02 * (1 - ca.cos(a))) / (2 * p.w02)


# --------------------------------------------------------------------------------------------- vérification
def _verifier(trace=True):
    """Compare le modèle CasADi (lissé et « exact ») à pendule.simuler sur des commandes aléatoires."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    p = P.Params(); p.t_d = 0.0; p.s_td = 0.0          # retards traités hors du modèle (prédicteur du NMPC)
    rng = np.random.default_rng(3)
    dt = 0.01; T = 8.0; n = int(T / dt); t = np.arange(n) * dt
    # gaz par paliers, tête : marche aléatoire lissée (servo hors saturation la plupart du temps) + quelques sauts
    gaz = np.repeat(rng.uniform(0.2, 0.7, n // 100 + 1), 100)[:n]
    phic = np.cumsum(rng.normal(0, 0.03, n)); phic = np.convolve(phic, np.ones(15) / 15, "same")
    phic = np.clip(0.9 * np.sin(2 * np.pi * 0.6 * t) + 0.3 * phic, -PHI_MAX, PHI_MAX)
    V = np.full(n, 11.7)
    ref = P.simuler(p, (0.3, 0, 0, 0, 0), t, gaz, V, phi_cmd=phic, h=0.0005)
    res = {}
    for nom, exact, ns in (("exact", True, 20), ("lisse_RK4_2.5ms", False, 4)):
        F = integrateur(p, dt, ns, exact)
        x = np.array([0.3, 0, 0, 0, 0.0]); out = np.empty((n, 5))
        for k in range(n):
            out[k] = x
            x = np.array(F(x, [phic[k], gaz[k]], [0, 1, 11.7])).ravel()
        err = out - ref
        res[nom] = out
        print(f"{nom:16s} : écart max α {np.degrees(abs(err[:, 0]).max()):6.2f}°  (rms {np.degrees(np.sqrt((err[:, 0]**2).mean())):5.2f}°), "
              f"φ {np.degrees(abs(err[:, 2]).max()):5.2f}°, T̃ {abs(err[:, 4]).max():.4f} m⁻¹")
    # écart sur 1 s (horizon du NMPC) : départs successifs depuis l'état de référence
    F = integrateur(p, dt, 4, False); e1 = []
    for k0 in range(0, n - 100, 50):
        x = ref[k0].copy()
        for k in range(k0, k0 + 100):
            x = np.array(F(x, [phic[k], gaz[k]], [0, 1, 11.7])).ravel()
        e1.append(abs(x[0] - ref[k0 + 100, 0]))
    print(f"prédiction à 1 s (lissé) depuis l'état vrai : écart α médian {np.degrees(np.median(e1)):.2f}°, max {np.degrees(max(e1)):.2f}°")
    if trace:
        os.makedirs(os.path.join(ICI, "figures"), exist_ok=True)
        fig, ax = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
        ax[0].plot(t, np.degrees(ref[:, 0]), "k", lw=2, label="pendule.py (simulateur)")
        for nom, o in res.items(): ax[0].plot(t, np.degrees(o[:, 0]), "--", label=f"CasADi {nom}")
        ax[0].set_ylabel("α (°)"); ax[0].legend(fontsize=8)
        ax[1].plot(t, np.degrees(phic), "0.6", label="φ_cmd"); ax[1].plot(t, np.degrees(ref[:, 2]), "k", label="φ")
        ax[1].plot(t, np.degrees(res["lisse_RK4_2.5ms"][:, 2]), "--"); ax[1].set_ylabel("tête (°)"); ax[1].legend(fontsize=8)
        ax[2].plot(t, gaz, "0.6", label="gaz"); ax[2].plot(t, ref[:, 4], "k", label="T̃ simulateur")
        ax[2].plot(t, res["lisse_RK4_2.5ms"][:, 4], "--", label="T̃ CasADi"); ax[2].legend(fontsize=8); ax[2].set_xlabel("t (s)")
        fig.tight_layout(); fig.savefig(os.path.join(ICI, "figures", "validation_modele.png"), dpi=110)
    return res


if __name__ == "__main__":
    _verifier()
