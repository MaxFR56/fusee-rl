"""Contrôleur « tête seule » v3 du banc (numpy/math pur, Pi Zero 2 W, 100 Hz) — tete_seule2, 15/11/2026.

Même interface que controleur_garage.py (demarrer, commande, actif, t_coupe, journal, phase, n_imp) ; mêmes phases :
  "gaz"    : gaz constant g_f, tête par LQR (coordonnées z, tête visée au centre) ; l'observateur estime d (gain rapide) ;
  "coupé"  : coupure opportuniste (après T_min s, dès que |ż̂| < v_seuil et |couple net estimé| < n_seuil ; au plus tard T_max),
             puis gaz 0 et loi tête seule :
               loi = "lqr" (défaut) : LQR tête seule conçu SANS frottement (coordonnées z, toute l'autorité ±80°, sans
                     limite de vitesse) — remplace le garage, qui suppose un pivot collant que les essais du 15/11 ont démenti ;
               loi = "garage" : ancienne loi (Kn, Kv, pas maxi) pour comparaison ;
  "relance" (hybride=True) : |couple net estimé| > seuil_imp → gaz g_f + LQR au gaz (≥ t_imp s, puis jusqu'au calme, ≤ 3 s),
             compté dans n_imp ; puis nouvelle coupure.

CHANGEMENT DE MODÈLE (recalage sur les essais réels du 15/11) : le frottement du pivot reste C_J·tanh(v/ε) mais avec
C_J = 0,156 rad/s² et ε = 0,03 rad/s (au lieu de 0,2085 et 0,005) : à basse vitesse le pivot FLUE (équivalent visqueux
C_J/ε ≈ 5 s⁻¹ au lieu de 42). L'observateur utilise ce modèle (clé "eps" de params_garage2.json).

    from controleur_garage2 import ControleurGarage2
    cg = ControleurGarage2("params_garage2.json")              # [hybride=True], [loi="garage"]
    cg.demarrer(a, phi, u_prec, gaz_prec)                       # à la bascule
    u, gaz = cg.commande(a, phi)                                # chaque pas de 10 ms ensuite
    cg.phase, cg.t_coupe (s depuis la coupure), cg.n_imp, cg.journal() (pour #T)

a = angle codeur (rad, 0 en bas, comme swingup_banc.py) ; phi = tête mesurée (#S, rad). N'utilise ni α̇ ni le registre de
vitesse du servo. Le gaz renvoyé est une fraction (0 = coupé : envoyer "s").
"""
import json, math
from controleur_tete import ControleurTete, wrap, PHI_MAX, TS, H, NSOUS, G, A_BRAS, QA


class ControleurGarage2(ControleurTete):
    def __init__(self, params="params_garage2.json", hybride=None, loi=None):
        P = json.load(open(params))
        self.P = P
        self.p = P["p"]
        self.eps = self.p.get("eps", 0.005)
        self.L_gaz, self.L_seul = P["L_gaz"], P["L_seul"]
        self.Kgaz, self.Kts = P["K_gaz"], P["K_ts"]
        self.g_f = P["g_f"]; self.garage = P["garage"]; self.seuils = P["seuils"]
        self.T_min, self.T_max = P["T_min"], P["T_max"]
        self.hybride = P.get("hybride", False) if hybride is None else hybride
        self.loi = P.get("loi", "lqr") if loi is None else loi
        self.seuil_imp, self.t_imp = P["seuil_imp"], P["t_imp"]
        p = self.p
        self.nds = int(round(p["s_td"] / H)) + 1
        self.ndg = int(round(p["t_d"] / H)) + 1
        self.r2 = p["eta"] * G / (A_BRAS * p["w02"])
        self.actif = False
        self.k_cut = None

    # frottement du pivot avec ε recalé (la classe de base utilise ε = 0,005)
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
               - p["bJ"] * v - p["CJ"] * math.tanh(v / self.eps) - p["caJ"] * v * abs(v))
        return num / J

    def demarrer(self, a, phi, u_prec, gaz_prec):
        p = self.p
        yd = wrap(a - math.pi)
        self.xz = [yd + p["kap"] * phi + p["eta"] * math.sin(phi), 0.0, 0.0]
        self.ph, self.wh = phi, 0.0
        self.gzh = gaz_prec
        self.tth = self._t_ss(gaz_prec, p["V0"] - p["kV"] * gaz_prec ** 2)
        self.hist = [u_prec] * 3; self.hg = [gaz_prec] * 4
        self.k = 0; self.k_cut = None; self.n_imp = 0; self.k_imp = 0
        self.phase = "gaz"
        self.L = self.L_gaz
        self._corriger(a, phi)
        self.actif = True

    def _corriger(self, a, phi):
        p = self.p
        yd = wrap(a - math.pi)
        self.ph = self.ph + 0.5 * (phi - self.ph)
        zm = yd + p["kap"] * phi + p["eta"] * math.sin(phi)
        e = wrap(zm - self.xz[0])
        self.xe = [self.xz[i] + self.L[i] * e for i in range(3)]
        return yd

    @property
    def t_coupe(self):
        return 0.0 if self.k_cut is None else (self.k - self.k_cut) * TS

    def _net(self):
        p = self.p
        z, zd, d = self.xe
        dl = z - p["kap"] * self.ph - p["eta"] * math.sin(self.ph)
        return dl + self.r2 * math.sin(self.ph) + d / p["w02"]

    def commande(self, a, phi):
        p = self.p
        if self.k > 0:
            self._corriger(a, phi)
        z, zd, d = self.xe
        net = self._net()
        X = [z + d / p["w02"], zd, self.ph, 0.0, self.hist[0], self.hist[1], self.hist[2]]
        u_gaz = max(-PHI_MAX, min(PHI_MAX, -sum(k_ * x for k_, x in zip(self.Kgaz, X))))
        calme = abs(zd) < self.seuils[0] and abs(net) < self.seuils[1]
        # transitions (mêmes règles que controleur_garage / chaine2)
        if self.phase == "gaz" and self.k * TS >= self.T_min and (calme or self.k * TS >= self.T_max):
            self.phase = "coupé"; self.k_cut = self.k
        elif self.phase == "coupé" and self.hybride and abs(net) > self.seuil_imp:
            self.phase = "relance"; self.k_imp = 0; self.n_imp += 1
        elif self.phase == "relance":
            self.k_imp += 1
            if (self.k_imp * TS >= self.t_imp and calme) or self.k_imp >= 300:
                self.phase = "coupé"
        if self.phase == "coupé":
            if self.loi == "lqr":
                u = max(-PHI_MAX, min(PHI_MAX, -sum(k_ * x for k_, x in zip(self.Kts, X))))
            else:
                Kn, Kv, dum = self.garage
                s_t = max(-0.985, min(0.985, math.sin(self.ph) - (Kn * net + Kv * zd) / self.r2))
                u = self.hist[0] + max(-dum, min(dum, math.asin(s_t) - self.hist[0]))
                u = max(-PHI_MAX, min(PHI_MAX, u))
            g = 0.0
        else:
            u, g = u_gaz, self.g_f
        self._predire()                       # commandes vues pendant ce pas = historique avant (u, g)
        self.hist = [u] + self.hist[:2]; self.hg = [g] + self.hg[:3]
        self.L = self.L_seul if self.phase == "coupé" else self.L_gaz
        self.k += 1
        return u, g

    def journal(self):
        z, zd, d = self.xe
        return "%s,%.5f,%.5f,%.4f,%.5f,%.3f,%d" % (self.phase, z, zd, d, self._net(), self.t_coupe, self.n_imp)
