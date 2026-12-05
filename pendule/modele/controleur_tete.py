"""Contrôleur « tête seule » pour le banc (numpy/math pur, Pi Zero 2 W, 100 Hz) — tete_seule, 15/11/2026.

Contient : l'observateur embarquable (même calcul que tete.predire_gaz_jax + correction de Kalman fixe, paramètres nominaux
de sim/params/*_20261114.json) et la politique (MLP tanh exportée en npz, même format que rl_banc2/politique_numpy.py).

    from controleur_tete import ControleurTete
    ct = ControleurTete("politique_tete.npz", params="params_tete_rl.json")
    ct.demarrer(a, phi, u_prec, gaz_prec, t_coupure=3.0)   # au moment de la bascule (sommet tenu par la politique du banc)
    u, gaz = ct.commande(a, phi)                           # une fois par pas de 10 ms, ensuite
    ct.coupe  -> True une fois le gaz coupé (gaz renvoyé = 0, sauf impulsions du mode hybride, comptées dans ct.n_imp)

a = angle codeur (rad, 0 en bas, comme swingup_banc.py), phi = tête mesurée (rad, #S). Les commandes renvoyées sont celles à
ENVOYER à ce pas (le contrôleur garde lui-même l'historique). Aucune mesure de vitesse n'est utilisée (l'observateur la
reconstruit) ; le registre de vitesse du servo n'est pas utilisé.
"""
import json, math
import numpy as np

PHI_MAX = math.radians(80.0)
TS, H, NSOUS = 0.01, 0.0005, 20
A_BRAS, G = 0.5434, 9.81
EPS = 0.005
QA = 2 * math.pi / 2400
MONTEE, DESCENTE = 0.005 * H * 1000, 0.015 * H * 1000


def wrap(x):
    return (x + math.pi) % (2 * math.pi) - math.pi


class ControleurTete:
    def __init__(self, politique, params="params_tete_rl.json", gaz_max=0.65):
        P = json.load(open(params))
        self.p = P["p"]; self.L = P["L_obs"]; self.cfg = P.get("cfg", {})
        self.gaz_max = gaz_max
        z = np.load(politique); n = int(z["n_couches"])
        self.W = [z[f"w{i}"].astype(np.float64) for i in range(n)]
        self.b = [z[f"b{i}"].astype(np.float64) for i in range(n)]
        self.hybride = bool(z["hybride"]) if "hybride" in z else False
        self.g_imp = float(z["g_imp"]) if "g_imp" in z else 0.25
        p = self.p
        self.nds = int(round(p["s_td"] / H)) + 1
        self.ndg = int(round(p["t_d"] / H)) + 1
        self.r2 = p["eta"] * G / (A_BRAS * p["w02"])
        self.actif = False

    # ------------------------------------------------------------------ modèle (copie de env_jax, scalaire)
    def _t_ss(self, gaz, V):
        p = self.p
        x = max(gaz * V - p["tx0"], 0.0)
        return p["sT"] * (p["tk"] * x * x + p["tc"] * x)

    def _acc_servo(self, phi, w, c):
        p = self.p
        u = max(-p["s_A"], min(p["s_A"], p["s_ws"] ** 2 * (c - phi) - p["s_g"] * w))
        return max(-p["s_Ai"], min(p["s_Ai"], u - p["s_b"] * w)) - p["s_F"] * math.tanh(w / p["s_eps"])

    def _acc_bras(self, a, v, phi, w, ww, tt):
        p = self.p
        if tt > 0:
            om = math.sqrt(max(tt, 1e-9) * p["mgr"] / p["kT"])
            te = tt * max(0.0, 1.0 - (-A_BRAS * v * math.sin(phi)) / (p["kp"] * om))
        else:
            te = 0.0
        w02, eta = p["w02"], p["eta"]
        J = 1 - 2 * eta * (1 - math.cos(phi)); K = p["kap"] + eta * math.cos(phi)
        num = (w02 * (-(1 - self.r2) * math.sin(a) - self.r2 * math.sin(a + phi) - A_BRAS * te * math.sin(phi))
               - K * ww + eta * math.sin(phi) * (2 * v * w + w * w)
               - p["bJ"] * v - p["CJ"] * math.tanh(v / EPS) - p["caJ"] * v * abs(v))
        return num / J

    def _predire(self):
        """Intègre le modèle nominal sur un pas (20 sous-pas) depuis l'estimation a posteriori."""
        p = self.p
        z, zd, d = self.xe
        ph, wh = self.ph, self.wh
        K = p["kap"] + p["eta"] * math.cos(ph)
        a = math.pi + z - p["kap"] * ph - p["eta"] * math.sin(ph)
        v = zd - K * wh
        gz, tt = self.gzh, self.tth
        k_tau = 1 - math.exp(-H / p["tau_m"])
        for j in range(NSOUS):
            cs = self.hist[min(max(-((j - self.nds) // NSOUS), 0), 2)]
            cg = self.hg[min(max(-((j - self.ndg) // NSOUS), 0), 3)]
            gz = gz + max(-DESCENTE, min(MONTEE, cg - gz))
            ww = self._acc_servo(ph, wh, cs); wh = wh + H * ww; ph = ph + H * wh
            V = p["V0"] - p["kV"] * gz * gz
            tt = tt + (self._t_ss(gz, V) - tt) * k_tau
            acc = self._acc_bras(a, v, ph, wh, ww, tt) + d
            v = v + H * acc; a = a + H * v
        z2 = (a - math.pi) + p["kap"] * ph + p["eta"] * math.sin(ph)
        zd2 = v + (p["kap"] + p["eta"] * math.cos(ph)) * wh
        self.xz = [z2, zd2, d]; self.ph, self.wh, self.gzh, self.tth = ph, wh, gz, tt

    def _corriger(self, a, phi):
        p = self.p
        yd = wrap(a - math.pi)
        self.ph = self.ph + 0.5 * (phi - self.ph)
        zm = yd + p["kap"] * phi + p["eta"] * math.sin(phi)
        e = wrap(zm - self.xz[0])
        self.xe = [self.xz[i] + self.L[i] * e for i in range(3)]
        return yd

    def _obs(self, yd):
        p = self.p
        z, zd, d = self.xe
        zr = z + d / p["w02"]
        dl = z - p["kap"] * self.ph - p["eta"] * math.sin(self.ph)
        net = dl + self.r2 * math.sin(self.ph) + d / p["w02"]
        tc = min(max((self.k_cut - self.k) * TS / 3.0, 0.0), 1.0)
        o = np.array([zr / 0.01, zd / 0.05, d / 0.5, self.ph / PHI_MAX, self.wh / 5.0, self.hist[0] / PHI_MAX,
                      self.hist[1] / PHI_MAX, net / 0.01, (yd - self.yd_prec) / QA, self.tth / 0.2, self.hg[0] / 0.65,
                      tc, 1.0 if self.k >= self.k_cut else 0.0])
        return np.clip(o, -10, 10)

    def _mlp(self, x):
        for W, b in zip(self.W[:-1], self.b[:-1]):
            x = np.tanh(x @ W + b)
        return x @ self.W[-1] + self.b[-1]

    # ------------------------------------------------------------------ interface
    def demarrer(self, a, phi, u_prec, gaz_prec, t_coupure=3.0):
        p = self.p
        yd = wrap(a - math.pi)
        self.xz = [yd + p["kap"] * phi + p["eta"] * math.sin(phi), 0.0, 0.0]
        self.ph, self.wh = phi, 0.0
        self.gzh = gaz_prec
        self.tth = self._t_ss(gaz_prec, p["V0"] - p["kV"] * gaz_prec ** 2)
        self.hist = [u_prec] * 3; self.hg = [gaz_prec] * 4
        self.k = 0; self.k_cut = int(round(t_coupure / TS)); self.n_imp = 0
        self.yd_prec = yd
        self._corriger(a, phi)
        self.yd_prec = yd
        self.actif = True

    @property
    def coupe(self):
        return self.actif and self.k >= self.k_cut

    def commande(self, a, phi):
        """À appeler une fois par pas APRÈS demarrer() : renvoie (φ_cmd rad, gaz fraction) à envoyer maintenant."""
        if self.k > 0:
            yd = self._corriger(a, phi)                  # prédiction faite à la fin de l'appel précédent
        else:
            yd = wrap(a - math.pi)
        o = self._obs(yd)
        act = np.clip(self._mlp(o), -1.0, 1.0)
        u = float(act[0] * PHI_MAX)
        if self.k >= self.k_cut:
            imp = self.hybride and act[1] > 0.5
            g = self.g_imp if imp else 0.0
            if imp and self.hg[0] <= 0: self.n_imp += 1
        else:
            g = float((act[1] + 1.0) * 0.5 * self.gaz_max)
        self._predire()                                  # commandes vues pendant ce pas = historique AVANT u, g
        self.hist = [u] + self.hist[:2]; self.hg = [g] + self.hg[:3]
        self.yd_prec = yd
        self.k += 1
        return u, g

    def etat(self):
        """Pour le journal : z, ż, d estimés, φ̂, φ̇̂, poussée prédite."""
        return dict(z=self.xe[0], zd=self.xe[1], d=self.xe[2], ph=self.ph, wh=self.wh, tt=self.tth)
