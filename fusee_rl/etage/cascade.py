"""Cascade PID de l'étage (volet étage), paramétrée pour un réglage par CMA-ES (comme la cascade du volet borne a posteriori).

Mêmes mesures bruitées que l'expert, mêmes bornes (poussée, cardan), même toucher. Aucune planification :
1. vertical : profil de freinage v_z,ref(h) = −√(v_c² + 2 a h) (hoverslam : T_min > poids, on ne peut pas attendre),
   accélération demandée a_z = a + k_vz (v_z,ref − v_z) + k_iz ∫(v_z,ref − v_z), poussée T = m (g + a_z) / cos(θ + δ) ;
2. horizontal : PID sur la position, a_x = −k_x x − k_vx v_x − k_ix ∫x, direction de poussée φ_d = a_x / g bornée à
   φ_haut (φ_bas sous h_vert) ;
3. attitude : PD θ → φ_d, moment converti en angle de cardan par inversion nominale (comme l'expert).
θ (12, tous > 0, réglés en log) : voir NOMS.
"""
import jax.numpy as jnp
import numpy as np

from . import modele as Mo

NOMS = ('a_frein', 'v_c', 'k_vz', 'k_iz', 'k_x', 'k_vx', 'k_ix', 'phi_haut_deg', 'phi_bas_deg', 'kp_att', 'kd_att', 'h_vert')
THETA0 = np.array([5.0, 0.7, 2.0, 0.2, 0.05, 0.4, 0.002, 15.0, 2.5, 1.0, 1.6, 3.0])


class CascadeEtage:
    nom = 'cascade PID (étage)'

    def __init__(self, p, theta, dt_ctrl=0.05):
        self.p, self.th, self.dt_ctrl, self.n_lent = p, theta, dt_ctrl, 1

    def init(self, s):
        return dict(iz=jnp.zeros(()), ix=jnp.zeros(()))

    def lent(self, e, s):
        return e

    def rapide(self, e, s):
        p, th = self.p, self.th
        a, vc, kvz, kiz, kx, kvx, kix, ph, pb, kp, kd, hv = [th[i] for i in range(12)]
        h = jnp.maximum(s[1], 0.0)
        vz_ref = -jnp.sqrt(vc ** 2 + 2 * a * h)
        ez = vz_ref - s[3]
        iz = jnp.clip(e['iz'] + ez * self.dt_ctrl, -20.0, 20.0)
        a_z = a + kvz * ez + kiz * iz
        T = s[8] * (p['g'] + a_z) / jnp.maximum(jnp.cos(s[4] + s[6]), 0.8)
        T = jnp.clip(T, p['T_min'], p['T_max'])
        ix = jnp.clip(e['ix'] + s[0] * self.dt_ctrl, -2000.0, 2000.0)
        a_x = -kx * s[0] - kvx * s[2] - kix * ix
        lim = jnp.radians(jnp.where(h < hv, pb, ph))
        phi_d = jnp.clip(a_x / p['g'], -lim, lim)
        l, J = Mo.bras_inertie(p, s[8])
        alpha = kp * (phi_d - s[4]) - kd * s[5]
        sd = jnp.clip(-alpha * J / (l * jnp.maximum(s[7], p['T_min'])), -jnp.sin(p['delta_max']), jnp.sin(p['delta_max']))
        un = jnp.array([jnp.arcsin(sd) / p['delta_max'], (T - p['T_min']) / (p['T_max'] - p['T_min'])])
        return un, dict(iz=iz, ix=ix)


def score_episodes(m):
    """Coût par épisode (à minimiser) : 100 par échec + écarts au toucher normalisés par les seuils (plafonnés) +
    ergols / 100 kg. Plafonné à 150 (le taux de succès domine)."""
    from . import evaluation as Ev
    s = Ev.succes(m)
    st = m['s_toucher']
    S = Mo.SEUILS
    c = m['toucher'] & ~m['perte']
    ecarts = ((st[..., 0] / S['x']) ** 2 + (np.maximum(np.abs(st[..., 3]) - 1.0, 0) / S['vz']) ** 2 + (st[..., 2] / S['vx']) ** 2
              + (np.degrees(st[..., 4]) / S['theta_deg']) ** 2 + (np.degrees(st[..., 5]) / S['om_degs']) ** 2)
    J = 100.0 * ~s + np.where(c, np.minimum(ecarts, 20.0), 30.0) + m['ergols'] / 100.0
    J = np.where(np.isfinite(J), J, 150.0)        # épisode divergent = pire score
    return np.minimum(J, 150.0), s
