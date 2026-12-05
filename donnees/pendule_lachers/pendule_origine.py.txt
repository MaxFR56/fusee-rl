#!/usr/bin/env python3
"""Modèle du pendule RL identifié sur le vrai banc (14/11/2026).

État x = (α, α̇, φ, φ̇, T̃) avec α = θ − π (angle depuis le bas), T̃ = T/mgr (m⁻¹).
Entrées : gaz (fraction, après rampes du firmware), V_bus, φ_cmd (rad) — ou φ imposé (rejeu d'essai).
Tout est divisé par J0 : seuls w0² = mgr/J0, b/J0, C/J0, c_a/J0, η = h/J0, κ/J0 et T/mgr interviennent.
"""
import json, os
import numpy as np

ICI = os.path.dirname(os.path.abspath(__file__))
A = 0.5434            # pivot → axe de la tête (m), CAD
G = 9.81
EPS = 0.005           # largeur du tanh du frottement sec (rad/s)


class Params:
    def __init__(self, d=os.path.join(ICI, "params")):
        L = json.load(open(os.path.join(d, "lachers_20261114.json")))
        H = json.load(open(os.path.join(d, "tete_20261114.json")))
        P = json.load(open(os.path.join(d, "poussee_20261114.json")))
        self.w02, self.bJ, self.CJ, self.caJ = L["w02"], L["b_J"], L["C_J"], L["ca_J"]
        self.eta, self.kap, self.phi0 = H["eta"], H["kappa"], H["phi0"]
        self.tk, self.tx0, self.tc = P["k"], P["x0"], P["c"]
        self.tau_m, self.t_d = P.get("tau_m", 0.035), P.get("t_d", 0.010)   # en place, essai G du 14/11
        self.s_T = P.get("s_T_dynamique", 1.0)   # poussée en mouvement / paliers statiques
        # avance de l'hélice (14/11) : T = T̃·max(0, 1 − V_ax/(k_p·Ω)), V_ax = −a·α̇·sin φ (vitesse de l'hélice le long
        # de sa poussée), Ω = √(T̃·mgr/k_T). k_p = pas effectif (m/rad) ; None = effet ignoré.
        self.kp = P.get("k_p", None); self.mgr = P.get("mgr_si_banc", 2.81); self.kT = 1.57e-6
        # servo (banc 17/10)
        self.s_td, self.s_ws, self.s_g, self.s_b = 0.0089, 157.0, 328.0, 94.7
        self.s_A, self.s_Ai, self.s_F, self.s_eps = 988.0, 328.0, 65.0, 0.0053
        fs = os.path.join(d, "servo_pendule_20261114.json")
        if os.path.exists(fs):                      # réajusté sur le pendule (essai G, 0,30° rms)
            S = json.load(open(fs))
            self.s_td, self.s_ws, self.s_g, self.s_b = S["tau_d"], S["ws"], S["g"], S["b"]
            self.s_A, self.s_Ai, self.s_F = S["A"], S["Ai"], S["F"]

    def t_ss(self, gaz, V):
        """T/mgr en régime établi (m⁻¹), courbe en place du 14/11."""
        x = np.clip(gaz * V - self.tx0, 0, None)
        return self.s_T * (self.tk * x * x + self.tc * x)


def poussee_eff(p, tt, v, phi):
    """T/mgr effectif compte tenu de l'avance de l'hélice dans l'air."""
    if not p.kp or tt <= 0:
        return tt
    om = np.sqrt(tt * p.mgr / p.kT)
    return tt * max(0.0, 1.0 - (-A * v * np.sin(phi)) / (p.kp * om))


def acc_bras(p, a, v, phi, w, ww, tt):
    """α̈ ; tt = T/mgr ; w = φ̇, ww = φ̈."""
    tt = poussee_eff(p, tt, v, phi)
    r2 = p.eta * G / (A * p.w02)                  # G2/mgr
    J = 1 - 2 * p.eta * (1 - np.cos(phi))
    K = p.kap + p.eta * np.cos(phi)
    num = (p.w02 * (-(1 - r2) * np.sin(a) - r2 * np.sin(a + phi) - A * tt * np.sin(phi))
           - K * ww + p.eta * np.sin(phi) * (2 * v * w + w * w)
           - p.bJ * v - p.CJ * np.tanh(v / EPS) - p.caJ * v * abs(v) + getattr(p, "couple_par", 0.0))
    return num / J


def acc_servo(p, phi, w, phi_cmd):
    u = np.clip(p.s_ws**2 * (phi_cmd - phi) - p.s_g * w, -p.s_A, p.s_A)
    return np.clip(u - p.s_b * w, -p.s_Ai, p.s_Ai) - p.s_F * np.tanh(w / p.s_eps)


def simuler(p, x0, t, gaz, V, phi_cmd=None, phi_imp=None, h=0.001):
    """Intègre sur la grille t (pas régulier). gaz, V : tableaux sur t (gaz déjà retardé si besoin).
    phi_imp = (φ, φ̇, φ̈) imposés (rejeu) ; sinon phi_cmd et le modèle du servo. Euler semi-implicite à pas h."""
    n = len(t); dt = t[1] - t[0]; sub = max(1, int(round(dt / h))); h = dt / sub
    a, v, phi, w, tt = x0
    out = np.empty((n, 5))
    nd = int(round(p.t_d / dt))
    for k in range(n):
        out[k] = (a, v, phi, w, tt)
        kg = max(0, k - nd)
        tss = p.t_ss(gaz[kg], V[kg])
        for _ in range(sub):
            if phi_imp is not None:
                phi, w, ww = phi_imp[0][k], phi_imp[1][k], phi_imp[2][k]
            else:
                ww = acc_servo(p, phi, w, phi_cmd[max(0, k - int(round(p.s_td / dt)))])
                w += h * ww; phi += h * w
            tt += (tss - tt) * (1 - np.exp(-h / p.tau_m))
            ac = acc_bras(p, a, v, phi, w, ww, tt)
            v += h * ac; a += h * v
    return out
