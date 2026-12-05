#!/usr/bin/env python3
"""Option « NMPC sur le PC de calcul, Pi en relais » (15/11/2026) : simulation du lien Wi-Fi.

Côté Pi (toutes les 10 ms, tick k) : mesure → paquet (mesure + commandes déjà appliquées) vers le PC de calcul ;
attend la réponse jusqu'à 8 ms ; applique l'élément du PLAN le plus récent qui correspond au tick courant
(plan = commandes futures à 10 ms renvoyées par le NMPC, indexées en temps absolu). Si le plan est trop vieux
(coupure du lien) : LQR local au sommet (|δ| < 30°), sinon on continue le plan, puis on garde la dernière commande.
Côté PC de calcul : traite TOUS les paquets dans l'ordre (observateur à jour), résout le NMPC pour le plus récent.
Lien : latence aller-retour log-normale (médiane 5,5 ms) + coupures (Poisson, 55-210 ms) pendant lesquelles les
paquets attendent la fin de la coupure.
"""
import numpy as np

TS = 0.01
K_BANC = np.array([-5.82, -1.11, 0.0, 0.0, 0.057])


class Lien:
    def __init__(self, rng, rtt_med=0.0055, sigma=0.35, taux_coupure=0.2, coupure=(0.055, 0.210), T=200.0):
        self.rng, self.rtt_med, self.sigma = rng, rtt_med, sigma
        # coupures : instants de Poisson, durées uniformes
        t, self.coupures = 0.0, []
        while taux_coupure > 0:
            t += rng.exponential(1 / taux_coupure)
            if t > T: break
            self.coupures.append((t, t + rng.uniform(*coupure)))

    def arrivee(self, t_envoi):
        """Instant d'arrivée d'un message envoyé à t_envoi (demi-aller-retour)."""
        t = t_envoi
        for a, b in self.coupures:
            if a <= t < b: t = b; break
        return t + 0.5 * self.rtt_med * float(np.exp(self.sigma * self.rng.standard_normal()))


class RelaisWifi:
    """Interface loi(t, mesure, u_prec) pour simuler_boucle ; `nmpc` = instance de nmpc.Nmpc (retard=0)."""

    def __init__(self, nmpc, lien, attente=0.008, repli_lqr=True, age_max=0.15, g_lqr=0.55):
        self.n, self.lien, self.attente, self.repli, self.age_max, self.g_lqr = nmpc, lien, attente, repli_lqr, age_max, g_lqr
        g0 = nmpc.hist[-1]
        self.pi = {}                       # tick → commande décidée par le Pi
        self.paquets = []                  # (arrivée, tick, mesure)
        self.k_traite = -1                 # dernier paquet traité par le PC de calcul
        self.plans = []                    # (arrivée au Pi, tick de départ, liste de commandes)
        self.plan = None; self.g0 = g0
        self.t_calc = []; self.statuts = nmpc.statuts; self.t_bascule = None; self.journal = []; self.n_repli = 0
        self.consigne = nmpc.consigne

    def forcer(self, u, g):
        self.pi[self.k] = (u, g)

    def _cmd_pi(self, k):
        return self.pi.get(k, self.g0)

    def _pc_calcul(self, t_lim):
        """Traite les paquets arrivés avant t_lim ; renvoie un plan pour le plus récent (ou None)."""
        prets = [p for p in self.paquets if p[0] <= t_lim and p[1] > self.k_traite]
        if not prets:
            return
        prets.sort(key=lambda p: p[1])
        n = self.n
        for (ta, k, m) in prets:           # observateur : un pas par tick, commandes réellement appliquées
            n.hist = [self._cmd_pi(k - 3), self._cmd_pi(k - 2), self._cmd_pi(k - 1)]
            n._observer(m)
        ta, k, m = prets[-1]
        self.k_traite = k
        import time
        t0 = time.perf_counter()
        phic, g = n.decider(k * TS)
        calc = time.perf_counter() - t0; self.t_calc.append(calc)
        # plan à 10 ms : premiers nœuds fins (10 ms) du NMPC ; au-delà on garde la dernière commande planifiée
        cmds = [(phic, g)]
        if n.xs is not None:
            for j in range(1, n.r.n_fin):
                cmds.append((float(n.us[j, 0]) if not n.r.gaz_seul else np.pi / 2,
                             float(np.clip(n.xs[j, 5] + TS * n.us[j, 1], 0, n.r.g_max))))
        self.plans.append((self.lien.arrivee(ta + calc), k, cmds))

    def __call__(self, t, m, u_prec):
        k = int(round(t / TS)); self.k = k
        self.paquets.append((self.lien.arrivee(t), k, m))
        self._pc_calcul(t + self.attente)
        # le plan reçu le plus récent (par tick de départ) parmi ceux arrivés avant la fin de l'attente
        recus = [p for p in self.plans if p[0] <= t + self.attente]
        if recus:
            self.plan = max(recus, key=lambda p: p[1]); self.plans = [p for p in self.plans if p[0] > t + self.attente or p is self.plan]
        u = self.pi.get(k - 1, self.g0)
        d = (m[0] - np.pi + np.pi) % (2 * np.pi) - np.pi
        if self.plan is not None:
            j = k - self.plan[1]
            age = j * TS
            if self.repli and age > self.age_max and abs(d) < np.radians(30):
                u = (float(np.clip(-(K_BANC @ np.array([d, m[1], 0, 0, self.pi.get(k - 1, self.g0)[0]])),
                                   -np.radians(80), np.radians(80))), self.g_lqr)
                self.n_repli += 1
            else:
                u = self.plan[2][min(j, len(self.plan[2]) - 1)]
        self.pi[k] = u
        if self.t_bascule is None and abs(d) < np.radians(10) and abs(m[1]) < 2.0:
            self.t_bascule = t
        return u
