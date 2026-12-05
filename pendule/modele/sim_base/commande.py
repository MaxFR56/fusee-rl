#!/usr/bin/env python3
"""Commande du pendule sur le modèle identifié (14/11/2026) : LQR au sommet, puis pompage + rattrapage.

Linéarisation numérique du modèle complet (pendule.py) au sommet α = π, gaz fixe G0, tête dans l'axe ; frottement sec
retiré du modèle linéaire (il reste dans la simulation). État de commande x = (δα, α̇, φ, φ̇) ; entrée φ_cmd.
LQR discret à 100 Hz avec un pas de retard (la commande calculée s'applique au pas suivant).
Mesures simulées comme sur le banc : codeur quantifié 0,15°, servo 0,088°, vitesses par différences filtrées.
"""
import numpy as np
from scipy.linalg import solve_discrete_are
from scipy.signal import cont2discrete
import pendule as P

TS = 0.01


def f_cont(p, x, phi_cmd, gaz, V, frottement=True):
    """Dérivée de l'état complet (α, α̇, φ, φ̇, T̃) — servo sans retard (le retard est traité à part)."""
    a, v, phi, w, tt = x
    ww = P.acc_servo(p, phi, w, phi_cmd)
    CJ = p.CJ
    if not frottement: p.CJ = 0.0
    av = P.acc_bras(p, a, v, phi, w, ww, tt)
    p.CJ = CJ
    dtt = (p.t_ss(gaz, V) - tt) / p.tau_m
    return np.array([v, av, w, ww, dtt])


def lineariser(p, G0, V=11.7):
    tt0 = p.t_ss(G0, V)
    x0 = np.array([np.pi, 0, 0, 0, tt0]); eps = 1e-6
    sF = p.s_F; p.s_F = 0.0          # frottement sec du servo (tanh très raide) retiré du modèle linéaire
    A = np.zeros((4, 4)); B = np.zeros((4, 1))
    for j in range(4):
        dx = np.zeros(5); dx[j] = eps
        A[:, j] = ((f_cont(p, x0 + dx, 0, G0, V, False) - f_cont(p, x0 - dx, 0, G0, V, False)) / (2 * eps))[:4]
    B[:, 0] = ((f_cont(p, x0, eps, G0, V, False) - f_cont(p, x0, -eps, G0, V, False)) / (2 * eps))[:4]
    p.s_F = sF
    return A, B, tt0


def lqr_retard(A, B, Q, R):
    """LQR discret avec un pas de retard : état augmenté z = (x, u_{k-1})."""
    Ad, Bd, *_ = cont2discrete((A, B, np.eye(4), np.zeros((4, 1))), TS)
    Az = np.block([[Ad, Bd], [np.zeros((1, 4)), np.zeros((1, 1))]])
    Bz = np.vstack([np.zeros((4, 1)), np.ones((1, 1))])
    Qz = np.zeros((5, 5)); Qz[:4, :4] = Q
    Pz = solve_discrete_are(Az, Bz, Qz, R)
    K = np.linalg.solve(R + Bz.T @ Pz @ Bz, Bz.T @ Pz @ Az)
    return K, Az, Bz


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


if __name__ == "__main__":
    p = P.Params()
    for G0 in (0.25, 0.30, 0.35, 0.40):
        A, B, tt0 = lineariser(p, G0)
        ev = np.linalg.eigvals(A)
        print(f"gaz {G0*100:.0f} % : T/mgr = {tt0:.3f} m⁻¹ (T ≈ {tt0*p.mgr:.2f} N), pôles en boucle ouverte : {np.round(ev, 2)}")


class SwingUpCapture:
    """Pompage à énergie régulée puis LQR au sommet.
    Pompage : φ = −φmax·sign(α̇·(E_ref − E)) (pompe si E < E_ref, freine si E > E_ref), gaz G_p.
    Rattrapage : |α − π| < SEUIL et |α̇| < VMAX → LQR (gaz G0) ; retour au pompage si |α − π| > SORTIE."""
    def __init__(self, p, K, G_p=0.45, G0=0.55, E_ref=1.0, phimax=80, seuil=15, vmax=3.0, sortie=30):
        self.p, self.K, self.Gp, self.G0, self.Eref = p, K, G_p, G0, E_ref
        self.PH, self.seuil, self.vmax, self.sortie = np.radians(phimax), np.radians(seuil), vmax, np.radians(sortie)
        self.mode = "pompe"; self.phic = 0.0; self.t_bascule = None
        self.poussees = []; self.ip = 0; self.t_p = None; self.sg_p = 1.0; self.t_tenu = None; self.journal = []
    def __call__(self, t, m, u_prec):
        a, v, phi, w = m
        d = (a - np.pi + np.pi) % (2 * np.pi) - np.pi
        E = (0.5 * v * v + self.p.w02 * (1 - np.cos(a))) / (2 * self.p.w02)
        if self.mode == "pompe" and abs(d) < self.seuil and abs(v) < self.vmax:
            self.mode = "lqr"; self.t_tenu = t; self.journal.append((t, "bascule"))
            if self.t_bascule is None: self.t_bascule = t
        elif self.mode == "lqr" and abs(d) > self.sortie:
            self.mode = "pompe"; self.journal.append((t, "sortie"))
        # poussées logicielles (même logique que banc/essais/swingup.py)
        if self.poussees and self.mode == "lqr" and self.ip < len(self.poussees) and self.t_p is None and t - self.t_tenu > 5.0:
            self.t_p = t; self.journal.append((t, f"poussée {self.poussees[self.ip]:.0f} ms {self.sg_p:+.0f}"))
        if self.t_p is not None and t - self.t_p > self.poussees[self.ip] / 1000:
            self.t_p = None; self.ip += 1; self.sg_p = -self.sg_p; self.t_tenu = t
        if self.mode == "lqr":
            if self.t_p is not None:
                return self.sg_p * self.PH, self.G0
            # intégrale du biais (14/11) : la tête doit valoir 0 en moyenne ; sinon un couple parasite existe → on déplace l'équilibre visé
            if getattr(self, "ki_biais", 0.0):
                self.biais = float(np.clip(getattr(self, "biais", 0.0) - self.ki_biais * u_prec * 0.01, -np.radians(5), np.radians(5)))
            dd = d - getattr(self, "biais", 0.0) * (1 if getattr(self, "ki_biais", 0.0) else 0)
            return float(-(self.K @ np.array([dd, v, phi, w, u_prec]))[0]), self.G0
        s = np.sign(v * (self.Eref - E)) if abs(v) > 0.05 else (np.sign(self.phic) if self.phic else -1.0)
        self.phic = -self.PH * s
        return self.phic, self.Gp


# ---------------------------------------------------------------------------------------------------------------
A = 0.5434
# Tenue à un angle de consigne δ (écart au sommet), 14/11 : équilibre (tête φ_eq, gaz) + LQR linéarisé autour de lui.
PHI_EQ_MAX = np.radians(50)     # inclinaison maxi de la tête à l'équilibre (marge pour corriger)
G_MIN, G_MAX = 0.55, 0.80       # 80 % = maxi de la LRS sur le pendule (E2)


def equilibre(p, delta, V=11.4):
    """φ_eq et gaz pour tenir α = π + δ : (1−r2)·sin δ + r2·sin(δ+φ) = −a·T̃·sin φ (signes du modèle)."""
    r2 = p.eta * G / (A * p.w02) if False else p.eta * 9.81 / (0.5434 * p.w02)
    for g in np.arange(G_MIN, G_MAX + 1e-9, 0.01):
        tt = p.t_ss(g, V)
        # résout en φ : f(φ) = (1−r2) sin(π+δ) + r2 sin(π+δ+φ) + a tt sin φ = 0  → cherche φ dans [−φmax, φmax]
        phis = np.linspace(-PHI_EQ_MAX, PHI_EQ_MAX, 2001)
        f = (1 - r2) * np.sin(np.pi + delta) + r2 * np.sin(np.pi + delta + phis) + 0.5434 * tt * np.sin(phis)
        i = np.where(np.diff(np.sign(f)) != 0)[0]
        if len(i):
            return float(phis[i[0]]), float(g), float(tt)
    return None


def lineariser_en(p, a0, phi0, tt0, g0, V=11.4):
    sF, CJ = p.s_F, p.CJ; p.s_F = 0.0
    x0 = np.array([a0, 0, phi0, 0, tt0]); eps = 1e-6
    A_ = np.zeros((4, 4)); B_ = np.zeros((4, 1))
    for j in range(4):
        dx = np.zeros(5); dx[j] = eps
        A_[:, j] = ((f_cont(p, x0 + dx, phi0, g0, V, False) - f_cont(p, x0 - dx, phi0, g0, V, False)) / (2 * eps))[:4]
    B_[:, 0] = ((f_cont(p, x0, phi0 + eps, g0, V, False) - f_cont(p, x0, phi0 - eps, g0, V, False)) / (2 * eps))[:4]
    p.s_F = sF
    return A_, B_


def table_consignes(p, deltas_deg, Q=np.diag([100, 1, 0.1, 0.001]), R=np.array([[10]])):
    tab = []
    for dd in deltas_deg:
        eq = equilibre(p, np.radians(dd))
        if eq is None:
            continue
        phi_eq, g, tt = eq
        A_, B_ = lineariser_en(p, np.pi + np.radians(dd), phi_eq, tt, g)
        K, *_ = lqr_retard(A_, B_, Q, R)
        tab.append((dd, phi_eq, g, K[0].copy()))
    return tab


class TenueAngle(SwingUpCapture):
    """Swing-up + tenue à une consigne δ_ref(t) (fonction du temps), interpolée dans la table ; rampe de consigne 20 °/s.
    Retour sur (δα, α̇, u_prec) seulement (pas de φ ni φ̇, comme au banc)."""
    def __init__(self, p, table, consigne, rampe=np.radians(20), **kw):
        K0 = np.array([table[len(table) // 2][3]])
        super().__init__(p, K0, **kw)
        self.tab = table; self.consigne = consigne; self.rampe = rampe; self.dref = 0.0; self.dd = np.array([t[0] for t in table])
        # correction du gaz (14/11) : si la tête s'incline plus que l'équilibre prévu, la poussée manque → on intègre l'excès
        self.dg = 0.0; self.ki_g = 0.8; self.ui = 0.0; self.ki_a = 0.0
    def __call__(self, t, m, u_prec):
        a, v, phi, w = m
        if self.mode != "lqr":
            self.dref = 0.0
            return super().__call__(t, m, u_prec)
        cible = np.radians(self.consigne(t))
        self.dref += np.clip(cible - self.dref, -self.rampe * 0.01, self.rampe * 0.01)
        dg = np.degrees(self.dref)
        k = np.clip(np.searchsorted(self.dd, dg) - 1, 0, len(self.dd) - 2); x = (dg - self.dd[k]) / (self.dd[k + 1] - self.dd[k])
        phi_eq = (1 - x) * self.tab[k][1] + x * self.tab[k + 1][1]
        g = (1 - x) * self.tab[k][2] + x * self.tab[k + 1][2]
        K = (1 - x) * self.tab[k][3] + x * self.tab[k + 1][3]
        d = (a - np.pi + np.pi) % (2 * np.pi) - np.pi
        if abs(d - self.dref) > self.sortie:
            self.mode = "pompe"; self.journal.append((t, "sortie"))
            return super().__call__(t, m, u_prec)
        # anticipation (14/11) : vitesse de consigne dans le retour, et accélération de consigne convertie en inclinaison
        vref = (self.dref - getattr(self, "dref_p", self.dref)) / 0.01; aref = (vref - getattr(self, "vref_p", vref)) / 0.01
        self.dref_p, self.vref_p = self.dref, vref
        uff = 0.0
        if getattr(self, "anticipe", False):
            tt = self.p.t_ss(g + self.dg, 11.4)
            gain = self.p.w02 * A * tt * np.cos(phi_eq)          # ∂α̈/∂φ autour de l'équilibre (couple de poussée)
            aref_f = getattr(self, "aref_f", 0.0) + 0.2 * (aref - getattr(self, "aref_f", 0.0)); self.aref_f = aref_f
            uff = -aref_f / max(gain, 1.0)
        else:
            vref = 0.0
        u = phi_eq + uff - (K[0] * (d - self.dref) + K[1] * (v - vref) + K[4] * (u_prec - phi_eq - uff))
        exces = (abs(u_prec) - abs(phi_eq)) if abs(phi_eq) > np.radians(3) else 0.0
        self.dg = float(np.clip(self.dg + self.ki_g * exces * 0.01, -0.10, 0.25))
        return float(u), float(np.clip(g + self.dg, 0.0, 0.80))


def lqr_retard_n(A, B, Q, R, n):
    """LQR discret avec n+1 pas de retard (1 de calcul + n ajoutés) : z = (x, u_{k-n-1} … u_{k-1}), la plus ancienne appliquée."""
    Ad, Bd, *_ = cont2discrete((A, B, np.eye(4), np.zeros((4, 1))), TS)
    m = n + 1
    Az = np.zeros((4 + m, 4 + m)); Az[:4, :4] = Ad; Az[:4, 4] = Bd[:, 0]
    for i in range(1, m): Az[4 + i - 1, 4 + i] = 1.0
    Bz = np.zeros((4 + m, 1)); Bz[-1, 0] = 1.0
    Qz = np.zeros((4 + m, 4 + m)); Qz[:4, :4] = Q
    Pz = solve_discrete_are(Az, Bz, Qz, R)
    return np.linalg.solve(R + Bz.T @ Pz @ Bz, Bz.T @ Pz @ Az)


class LQRRetard(SwingUpCapture):
    """Comme SwingUpCapture mais LQR conçu pour n pas de retard ajouté (garde l'historique des commandes)."""
    def __init__(self, p, Kn, n, **kw):
        super().__init__(p, np.zeros((1, 5)), **kw); self.Kn = Kn[0]; self.n = n; self.hist = [0.0] * (n + 1)
    def __call__(self, t, m, u_prec):
        a, v, phi, w = m
        d = (a - np.pi + np.pi) % (2 * np.pi) - np.pi
        if self.mode == "lqr" and abs(d) <= self.sortie:
            z = np.concatenate([[d, v, 0.0, 0.0], self.hist])
            u = float(np.clip(-(self.Kn @ z), -self.PH, self.PH))
            self.hist = self.hist[1:] + [u]
            return u, self.G0
        u, g = super().__call__(t, m, u_prec)
        self.hist = self.hist[1:] + [float(np.clip(u, -self.PH, self.PH))]
        return u, g


class Boucles(SwingUpCapture):
    """Tours complets à énergie régulée E_boucle pendant `duree` s (rattrapage interdit), puis E_ref normal et rattrapage."""
    def __init__(self, p, K, E_boucle=1.6, duree=10.0, **kw):
        super().__init__(p, K, **kw); self.Eb, self.db, self.E_norm = E_boucle, duree, self.Eref
    def __call__(self, t, m, u_prec):
        en_boucle = t < self.db
        self.Eref = self.Eb if en_boucle else self.E_norm
        if en_boucle and self.mode == "pompe":
            s_ = self.seuil; self.seuil = -1.0          # pas de bascule pendant les boucles
            r = super().__call__(t, m, u_prec); self.seuil = s_; return r
        return super().__call__(t, m, u_prec)


class GazSeul:
    """Tête fixe à +90° (poussée d'un seul côté : couple −a·T) ; seul le gaz est commandé (14/11).
    Pompage : gaz G_p quand α̇ < 0 (poussée dans le sens du mouvement), 0 sinon, jusqu'à E_ref ;
    tenue à δ_eq > 0 (la gravité pousse vers +, la poussée vers −) : LQR sur le gaz autour de l'équilibre."""
    def __init__(self, p, delta_eq=np.radians(20), G_p=0.55, E_ref=1.05, seuil=8, vmax=1.5, V=11.4):
        self.p, self.de, self.Gp, self.Eref, self.seuil, self.vmax = p, delta_eq, G_p, E_ref, np.radians(seuil), vmax
        r2 = p.eta * 9.81 / (0.5434 * p.w02); phi = np.pi / 2
        need = ((1 - r2) * np.sin(delta_eq) + r2 * np.sin(delta_eq + phi)) / 0.5434   # T/mgr nécessaire
        gs = np.linspace(0.1, 0.8, 701); tts = np.array([p.t_ss(g, V) for g in gs]); self.geq = float(gs[np.argmin(abs(tts - need))])
        # linéarisation : état (δα, α̇, T̃), entrée gaz ; T̃ du 1er ordre
        a0 = np.pi + delta_eq; eps = 1e-5
        def f(x, g):
            a, v, tt = x
            dv = P.acc_bras(p, a, v, phi, 0.0, 0.0, tt); return np.array([v, dv, (p.t_ss(g, V) - tt) / p.tau_m])
        x0 = np.array([a0, 0.0, p.t_ss(self.geq, V)])
        A_ = np.array([(f(x0 + e, self.geq) - f(x0 - e, self.geq)) / (2 * eps) for e in np.eye(3) * eps]).T
        B_ = ((f(x0, self.geq + eps) - f(x0, self.geq - eps)) / (2 * eps)).reshape(3, 1)
        Ad, Bd, *_ = cont2discrete((A_, B_, np.eye(3), np.zeros((3, 1))), TS)
        Pz = solve_discrete_are(Ad, Bd, np.diag([100, 1, 1]), np.array([[30.0]]))
        self.K = np.linalg.solve(np.array([[30.0]]) + Bd.T @ Pz @ Bd, Bd.T @ Pz @ Ad)[0]
        self.ttm = x0[2]; self.mode = "pompe"; self.journal = []; self.t_bascule = None; self.tt_est = 0.0; self.g_prec = 0.0
    def __call__(self, t, m, u_prec):
        a, v, phi, w = m
        self.tt_est += (self.p.t_ss(self.g_prec, 11.4) - self.tt_est) * (1 - np.exp(-TS / self.p.tau_m))   # observateur de poussée
        d = (a - np.pi + np.pi) % (2 * np.pi) - np.pi
        E = (0.5 * v * v + self.p.w02 * (1 - np.cos(a))) / (2 * self.p.w02)
        if self.mode == "pompe" and abs(d - self.de) < self.seuil and abs(v) < self.vmax:
            self.mode = "lqr"; self.journal.append((t, "bascule")); self.t_bascule = self.t_bascule or t
        elif self.mode == "lqr" and abs(d - self.de) > np.radians(25):
            self.mode = "pompe"; self.journal.append((t, "sortie"))
        if self.mode == "lqr":
            g = self.geq - float(self.K @ np.array([d - self.de, v, self.tt_est - self.ttm]))
        else:
            g = self.Gp if (v < -0.05 and E < self.Eref) else 0.0
        g = float(np.clip(g, 0.0, 0.80)); self.g_prec = g
        return np.pi / 2, g
