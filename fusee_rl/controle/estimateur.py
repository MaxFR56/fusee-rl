"""Estimateur d'état commun à tous les contrôleurs (mêmes observations pour toutes les méthodes).

Filtre de Kalman linéaire à 7 états [p (3), v (3), biais du baromètre (1)], 100 Hz :
- prédiction par l'accéléromètre tourné par l'attitude de l'AHRS (a = R(q_m) f_b + g) ;
- mises à jour (masquées quand la mesure n'est pas disponible) : GPS position et vitesse (à chaque nouvel échantillon,
  10 Hz, retard compensé au premier ordre), baromètre (biais estimé), télémètre (hauteur, s'il est valide),
  flux optique (vitesse horizontale dans B, s'il est valide).
Attitude = quaternion de l'AHRS ; vitesse angulaire = gyromètre ; cardan = codeurs ; régimes = télémétrie ESC ;
vitesse du cardan = différence finie filtrée. Paramètres de bruit : valeurs NOMINALES de la fiche (le filtre ne connaît
pas les tirages). Disposition de l'observation : env.OBS_NOMS.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .. import dynamique as dy

NE = 7


class EtatEst(NamedTuple):
    s: jnp.ndarray          # (7,) [p, v, biais baro]
    P: jnp.ndarray          # (7, 7)
    gps_prec: jnp.ndarray   # (6,) dernier échantillon GPS vu
    d_prec: jnp.ndarray     # (2,) angles de cardan mesurés au pas précédent
    dd: jnp.ndarray         # (2,) vitesse de cardan filtrée


def init(obs, p):
    s = jnp.concatenate([obs[11:14], obs[14:17], jnp.zeros(1)])
    # si le télémètre est valide, il fixe la hauteur
    s = s.at[2].set(jnp.where(obs[18] > 0.5, obs[17] * dy.quat_rot(obs[6:10])[2, 2], obs[10]))
    P = jnp.diag(jnp.array([p['bruit_gps_h'] ** 2, p['bruit_gps_h'] ** 2, 0.3 ** 2,
                            0.2 ** 2, 0.2 ** 2, 0.2 ** 2, p['derive_baro'] ** 2]))
    d = obs[24:26] * p['cardan_course_cmd']
    return EtatEst(s=s, P=P, gps_prec=obs[11:17], d_prec=d, dd=jnp.zeros(2))


def pas(est: EtatEst, obs, p, dt):
    """Un pas de filtre. Renvoie (nouvel état du filtre, x_hat (20,) au format de dynamique.py, tension mesurée)."""
    q = obs[6:10]
    R = dy.quat_rot(q)
    g = p['gravite']
    acc_w = R @ obs[3:6] - jnp.array([0.0, 0.0, g])
    s, P = est.s, est.P
    # ---- prédiction
    F = jnp.eye(NE).at[0:3, 3:6].set(dt * jnp.eye(3))
    s = s.at[0:3].add(s[3:6] * dt + 0.5 * acc_w * dt * dt).at[3:6].add(acc_w * dt)
    sa = 0.5        # m/s^2 : bruit + biais de l'accéléromètre + vibrations + erreur d'attitude (0,5° x g)
    G = jnp.zeros((NE, 3)).at[0:3].set(0.5 * dt * dt * jnp.eye(3)).at[3:6].set(dt * jnp.eye(3))
    Qn = sa ** 2 * G @ G.T + jnp.diag(jnp.zeros(NE).at[6].set((0.02 ** 2) * dt))
    P = F @ P @ F.T + Qn
    # ---- mesures (10 lignes, masquées par une variance énorme)
    gps = obs[11:17]
    nouveau = jnp.any(jnp.abs(gps - est.gps_prec) > 0)
    d_g = p['retard_gps']
    z_gps_p = gps[0:3] + s[3:6] * d_g                   # compensation du retard (1er ordre)
    z_gps_v = gps[3:6] + acc_w * d_g
    cz = R[2, 2]
    tele_ok = obs[18] > 0.5
    z_tele = obs[17] * cz + s[5] * p['retard_flux']
    z_baro = obs[10] + s[5] * 0.02
    flux_ok = obs[21] > 0.5
    z_flux = obs[19:21]
    H = jnp.zeros((10, NE))
    H = H.at[0:3, 0:3].set(jnp.eye(3)).at[3:6, 3:6].set(jnp.eye(3))
    H = H.at[6, 2].set(1.0).at[6, 6].set(1.0)
    H = H.at[7, 2].set(1.0)
    H = H.at[8:10, 3:6].set(R.T[0:2, :])
    z = jnp.concatenate([z_gps_p, z_gps_v, z_baro[None], z_tele[None], z_flux])
    GROS = 1e8
    rv = jnp.concatenate([
        jnp.where(nouveau, jnp.array([p['bruit_gps_h'], p['bruit_gps_h'], p['bruit_gps_v']]) ** 2, GROS),
        jnp.where(nouveau, (p['bruit_gps_vit'] + 0.05) ** 2 * jnp.ones(3), GROS),
        jnp.array([p['bruit_baro'] ** 2]),
        jnp.where(tele_ok, (p['bruit_telemetre'] + 0.01) ** 2, GROS)[None],
        jnp.where(flux_ok, (p['bruit_flux'] + 0.03) ** 2, GROS) * jnp.ones(2)])
    y = z - H @ s
    S = H @ P @ H.T + jnp.diag(rv)
    K = jnp.linalg.solve(S, H @ P).T
    s = s + K @ y
    P = (jnp.eye(NE) - K @ H) @ P
    P = 0.5 * (P + P.T)
    # ---- reste de l'état
    d = obs[24:26] * p['cardan_course_cmd']
    dd = 0.6 * est.dd + 0.4 * (d - est.d_prec) / dt
    w = obs[22:24] * 3000.0
    Vb = obs[26] * 25.0
    # case 19 (l'état de charge n'est pas estimé) : excès de force spécifique (g) par rapport à la poussée estimée,
    # |f| - T_hat / m ; un choc au contact du sol (5-10 g à 0,5 m/s) dépasse largement le seuil de 1,5 g (détection du toucher indépendante de la hauteur)
    kT = p['kT_haut'] * p['K_obstruction'] * jnp.array([p['coax_poussee_haut'], p['coax_poussee_bas']])
    exces = (jnp.linalg.norm(obs[3:6]) - jnp.sum(kT * w * w) / p['masse']) / g
    xh = jnp.concatenate([s[0:3], s[3:6], q, obs[0:3], d, dd, w, exces[None]])
    return EtatEst(s=s, P=P, gps_prec=gps, d_prec=d, dd=dd), xh, Vb
