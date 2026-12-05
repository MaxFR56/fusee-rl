"""Inférence numpy (sans JAX) des politiques de SUIVI (rl_suivi, 15/11/2026) — Pi Zero 2 W, 100 Hz.

Observation = celle de rl_banc2 (8 entrées) + APERÇU de la consigne (3 entrées) :
    o[8]  = (δ_ref(t + 0,1 s) − δ_ref(t)) / 0,2
    o[9]  = (δ_ref(t + 0,2 s) − δ_ref(t)) / 0,2
    o[10] = (δ_ref(t + 0,4 s) − δ_ref(t)) / 0,2          (radians ; δ_ref = consigne APRÈS la rampe éventuelle)
Si le futur n'est pas connu (joystick), passer apercu=None : les 3 entrées valent 0 (la politique suppose la consigne constante).

    from politique_numpy_suivi import Politique, Programme
    pol = Politique("politique_suivi.npz", gaz_max=0.65)
    prog = Programme(cible, rampe_deg_s=200)          # cible(t) en radians, t en s (programme connu d'avance)
    ... à chaque décision (10 ms), t = temps depuis le début du programme :
    dref, apercu = prog.pas(t)                        # consigne courante + valeurs futures (+0,1/+0,2/+0,4 s)
    phi_cmd, gaz = pol.commande(alpha_mes, alpha_point_est, phi_mes, phi_cmd_prec, gaz_prec, dref, apercu)

Conventions (identiques à env_jax.py et politique_numpy.py) : α = θ − π (0 en bas, rad), α̇ estimée (différence 10 ms + filtre
15 ms), φ mesuré (rad), commande précédente = celle envoyée au pas d'avant, gaz en fraction. Sortie : φ_cmd (rad, ±80°), gaz.
État interne : intégrale de l'écart α − π − δ_ref (< 20°, bornée ±0,1 rad·s) ; reinit() au départ.
Une politique de rl_banc2 (8 entrées) se charge aussi : elle ignore l'aperçu.
Usage en script : python politique_numpy_suivi.py [politique.npz] → temps d'inférence.
"""
import sys, time
import numpy as np

PHI_MAX, GAZ_MAX = np.radians(80.0), 0.80
TS, ZONE_INTEG, INTEG_MAX = 0.01, np.radians(20.0), 0.1
APERCU_S = (0.1, 0.2, 0.4)
APERCU_PAS = (10, 20, 40)
APERCU_ECH = 0.2


class Politique:
    def __init__(self, chemin="politique_suivi.npz", gaz_max=0.65):
        self.gaz_max = gaz_max
        z = np.load(chemin)
        n = int(z["n_couches"])
        self.W = [z[f"w{i}"].astype(np.float32) for i in range(n)]
        self.b = [z[f"b{i}"].astype(np.float32) for i in range(n)]
        self.n_in = self.W[0].shape[0]
        self.obs = np.zeros(11, np.float32)
        self.integ = 0.0

    def reinit(self):
        self.integ = 0.0

    def brut(self, obs):
        x = obs[:self.n_in]
        for W, b in zip(self.W[:-1], self.b[:-1]):
            x = np.tanh(x @ W + b)
        return x @ self.W[-1] + self.b[-1]

    def commande(self, a, va, phi, phi_prec, gaz_prec, delta_ref=0.0, apercu=None):
        """apercu = (δ_ref(t+0,1), δ_ref(t+0,2), δ_ref(t+0,4)) en VALEURS ABSOLUES (rad), ou None."""
        e = (a - np.pi - delta_ref + np.pi) % (2 * np.pi) - np.pi
        self.integ = min(max(self.integ + e * TS, -INTEG_MAX), INTEG_MAX) if abs(e) < ZONE_INTEG else 0.0
        o = self.obs
        o[0] = np.cos(a); o[1] = np.sin(a); o[2] = va / 5.0; o[3] = phi / PHI_MAX
        o[4] = phi_prec / PHI_MAX; o[5] = gaz_prec / GAZ_MAX; o[6] = delta_ref / 0.5; o[7] = self.integ / 0.05
        if apercu is None:
            o[8:11] = 0.0
        else:
            for i in range(3):
                o[8 + i] = (apercu[i] - delta_ref) / APERCU_ECH
        u = np.clip(self.brut(o), -1.0, 1.0)
        return float(u[0] * PHI_MAX), float(min((u[1] + 1.0) * 0.5 * GAZ_MAX, self.gaz_max))


class Programme:
    """Consigne programmée connue d'avance : cible(t) (rad) passée dans une rampe (°/s), comme au banc
    (rampe 20 °/s pour CONSIGNES, 200 °/s pour SINUS). pas(t) avance la rampe d'un pas et renvoie (δ_ref, aperçu) ;
    l'aperçu prolonge la MÊME rampe sur 0,4 s avec cible(t + j·10 ms). Appeler une fois par décision, t croissant de 10 ms."""
    def __init__(self, cible, rampe_deg_s=200.0, d0=0.0):
        self.cible = cible; self.r = np.radians(rampe_deg_s) * TS; self.d = d0

    def _lim(self, d, c):
        return d + max(-self.r, min(self.r, c - d))

    def pas(self, t):
        self.d = self._lim(self.d, self.cible(t))
        d = self.d; fut = {}
        for j in range(1, APERCU_PAS[-1] + 1):
            d = self._lim(d, self.cible(t + j * TS))
            if j in APERCU_PAS:
                fut[j] = d
        return self.d, tuple(fut[j] for j in APERCU_PAS)


def exporter(params_acteur, chemin):
    d = {"n_couches": np.int32(len(params_acteur))}
    for i, c in enumerate(params_acteur):
        d[f"w{i}"] = np.asarray(c["w"], np.float32); d[f"b{i}"] = np.asarray(c["b"], np.float32)
    np.savez(chemin, **d)


if __name__ == "__main__":
    pol = Politique(sys.argv[1] if len(sys.argv) > 1 else "politique_suivi.npz")
    prog = Programme(lambda t: np.radians(15) * np.sin(2 * np.pi * 0.4 * t))
    n = 20000
    t = time.perf_counter()
    for k in range(n):
        dref, ap = prog.pas(k * TS)
        pol.commande(3.1, 0.1, 0.05, 0.04, 0.55, dref, ap)
    dt = (time.perf_counter() - t) / n
    print(f"inférence + aperçu : {dt*1e6:.1f} µs par décision sur ce CPU ({n} appels)")
