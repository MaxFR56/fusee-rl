"""Inférence de la politique en numpy pur (pas de JAX) — pour le Pi Zero 2 W à 100 Hz.
[rl_energie] Même interface et même observation que rl_jax : politique_eco.npz (λ_E 15, conseillée), politique_eco_l1.npz
(λ_E 1, plus de marge : tenue ~22 % de gaz), politique_eco_gaz40.npz (gaz plafonné à 40 % : appliquer AUSSI min(gaz, 0,40)
côté banc, la politique a été entraînée avec ce plafond).

    from politique_numpy import Politique
    pol = Politique("politique_eco.npz")
    phi_cmd, gaz = pol.commande(alpha_mes, alpha_point_est, phi_mes, phi_cmd_prec, gaz_prec, delta_ref=0.0)

Conventions (identiques à env_jax.py) : α = θ − π (0 en bas, rad, mesure du codeur), α̇ estimée (différence sur 10 ms +
filtre 1er ordre 15 ms, rad/s), φ mesuré (rad), commande précédente = celle envoyée au pas d'avant (un pas de retard),
gaz en fraction (0-0,80). Sortie : φ_cmd (rad, ±80°), gaz (fraction, 0-0,80).
La politique garde un état interne : l'intégrale de l'écart mesuré α − π − δ_ref quand il est < 20° (bornée à ±0,1 rad·s,
remise à 0 hors zone), comme env_jax.avancer. Appeler commande() exactement une fois par pas de 10 ms ; reinit() au départ.
Usage en script : python politique_numpy.py [politique.npz] → temps d'inférence sur ce CPU.
"""
import sys, time
import numpy as np

PHI_MAX, GAZ_MAX = np.radians(80.0), 0.80
TS, ZONE_INTEG, INTEG_MAX = 0.01, np.radians(20.0), 0.1


class Politique:
    def __init__(self, chemin="politique_eco.npz", gaz_max=GAZ_MAX):
        self.gaz_max = gaz_max
        z = np.load(chemin)
        n = int(z["n_couches"])
        self.W = [z[f"w{i}"].astype(np.float32) for i in range(n)]
        self.b = [z[f"b{i}"].astype(np.float32) for i in range(n)]
        self.obs = np.zeros(8, np.float32)
        self.integ = 0.0

    def reinit(self):
        self.integ = 0.0

    def brut(self, obs):
        x = obs
        for W, b in zip(self.W[:-1], self.b[:-1]):
            x = np.tanh(x @ W + b)
        return x @ self.W[-1] + self.b[-1]

    def commande(self, a, va, phi, phi_prec, gaz_prec, delta_ref=0.0):
        e = (a - np.pi - delta_ref + np.pi) % (2 * np.pi) - np.pi
        self.integ = min(max(self.integ + e * TS, -INTEG_MAX), INTEG_MAX) if abs(e) < ZONE_INTEG else 0.0
        o = self.obs
        o[0] = np.cos(a); o[1] = np.sin(a); o[2] = va / 5.0; o[3] = phi / PHI_MAX
        o[4] = phi_prec / PHI_MAX; o[5] = gaz_prec / GAZ_MAX; o[6] = delta_ref / 0.5; o[7] = self.integ / 0.05
        u = np.clip(self.brut(o), -1.0, 1.0)
        return float(u[0] * PHI_MAX), float(min((u[1] + 1.0) * 0.5 * GAZ_MAX, self.gaz_max))


def exporter(params_acteur, chemin):
    """params_acteur = liste de couches {"w", "b"} (format reseau.py) → npz."""
    d = {"n_couches": np.int32(len(params_acteur))}
    for i, c in enumerate(params_acteur):
        d[f"w{i}"] = np.asarray(c["w"], np.float32); d[f"b{i}"] = np.asarray(c["b"], np.float32)
    np.savez(chemin, **d)


if __name__ == "__main__":
    pol = Politique(sys.argv[1] if len(sys.argv) > 1 else "politique_eco.npz")
    rng = np.random.default_rng(0)
    for _ in range(1000):
        pol.commande(*rng.normal(size=5))
    n = 20000
    t = time.perf_counter()
    for _ in range(n):
        pol.commande(3.1, 0.1, 0.05, 0.04, 0.55)
    dt = (time.perf_counter() - t) / n
    print(f"inférence numpy : {dt*1e6:.1f} µs par décision sur ce CPU ({n} appels)")
