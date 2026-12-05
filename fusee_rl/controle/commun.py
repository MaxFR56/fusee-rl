"""Briques communes aux contrôleurs du volet commande optimale (toutes en JAX, vmappables).

- modèle de poussée NOMINAL (le contrôleur ne connaît pas les paramètres tirés au hasard) ;
- mixeur : (poussée totale T, couple de roulis M_z) -> gaz des deux moteurs, par inversion du modèle moteur ;
- boucle d'attitude : vecteur poussée désiré (monde) -> angles de cardan et poussée (cascade, guidage) ;
- profil de descente et cône de glissement, communs à toutes les méthodes (même tâche, même référence).
Conventions : docs/modele.md (corps : origine au pivot, z vers le nez ; cardan dx autour de x_B, dy autour de y du cadre).
"""
import jax
import jax.numpy as jnp

from .. import dynamique as dy


# ------------------------------------------------------------------ modèle de poussée nominal
def coefs_rotors(p):
    """kT (poussée = kT w^2) et kQ (couple = kQ w^2) effectifs des rotors haut et bas."""
    kT = p['kT_haut'] * p['K_obstruction'] * jnp.array([p['coax_poussee_haut'], p['coax_poussee_bas']])
    kQ = p['kQ_haut'] * jnp.array([1.0, p['coax_couple_bas']])
    return kT, kQ


def poussee_max(p, Vb):
    """Poussée statique maximale (N) à la tension Vb (régimes établis plein gaz, sans effet d'avance)."""
    kT, kQ = coefs_rotors(p)
    w, _ = dy.moteur_regime_etabli(p, jnp.ones(2), Vb, kQ)
    return jnp.sum(kT * w * w)


def gaz_de_regime(p, w, Vb):
    """Gaz donnant le régime établi w (inversion de d(u) Vb = R I + Kt w, Kt I = Q0 + kQ w^2)."""
    _, kQ = coefs_rotors(p)
    d = (p['R_moteur_eff'] * (p['Q0_moteur'] + kQ * w * w) / p['Kt_moteur'] + p['Kt_moteur'] * w) / jnp.maximum(Vb, 5.0)
    return (d - p['d0_rapport_cyclique']) / p['d1_rapport_cyclique']


def mixeur(p, T, Mz, Vb, gaz_min=0.08):
    """(T (N), M_z (N.m) autour de z_B) -> gaz (haut, bas).
    M_z = kQ_h w_h^2 - kQ_b w_b^2 (hélice haute CW vue de dessus, cf. dynamique.py) ; T = kT_h w_h^2 + kT_b w_b^2."""
    kT, kQ = coefs_rotors(p)
    det = -kT[0] * kQ[1] - kT[1] * kQ[0]
    wh2 = (-kQ[1] * T - kT[1] * Mz) / det
    wb2 = (-kQ[0] * T + kT[0] * Mz) / det
    w = jnp.sqrt(jnp.maximum(jnp.array([wh2, wb2]), 0.0))
    return jnp.clip(gaz_de_regime(p, w, Vb), gaz_min, 1.0)


def poussee_mesuree(p, w):
    """Poussée estimée à partir des régimes mesurés (télémétrie ESC), modèle statique nominal."""
    kT, _ = coefs_rotors(p)
    return jnp.sum(kT * w * w)


# ------------------------------------------------------------------ attitude
def axe_corps(q):
    """Axe z du corps dans le monde."""
    return dy.quat_rot(q)[:, 2]


def lacet(q):
    return jnp.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))


def limiter_inclinaison(F, theta_max):
    """Incline au plus de theta_max le vecteur F (monde) par rapport à la verticale, en gardant sa composante verticale
    (priorité à la sustentation) ; F_z est d'abord rendu >= 10 % de sa norme."""
    Fz = jnp.maximum(F[2], 0.1 * jnp.linalg.norm(F) + 1e-3)
    Fh = F[0:2]
    nh = jnp.linalg.norm(Fh) + 1e-9
    nh_max = Fz * jnp.tan(theta_max)
    Fh = Fh * jnp.minimum(1.0, nh_max / nh)
    return jnp.concatenate([Fh, Fz[None]])


def boucle_attitude(p, x, F_des, gains, theta_max, T_max):
    """Vecteur poussée désiré F_des (monde, N) -> (dx_c, dy_c (rad), T (N)) : commande d'attitude PD en axes corps,
    angle de cardan par inversion du moment TVC (M = r_piv x T a(d)). gains = (kp (1/s^2), kd (1/s), kd_lacet)."""
    kp, kd = gains[0], gains[1]
    F_des = limiter_inclinaison(F_des, theta_max)
    R = dy.quat_rot(x[dy.IQ])
    b3 = R[:, 2]
    b3d = F_des / (jnp.linalg.norm(F_des) + 1e-9)
    # erreur d'attitude (rotation de b3 vers b3d), exprimée dans B
    e_w = jnp.cross(b3, b3d)
    s = jnp.linalg.norm(e_w)
    c = jnp.dot(b3, b3d)
    ang = jnp.arctan2(s, c)
    e_b = R.T @ (e_w / (s + 1e-9) * ang)
    om = x[dy.IOM]
    alpha = kp * e_b[0:2] - kd * om[0:2]
    I = p['inertie_cdg']
    M = jnp.array([I[0, 0] * alpha[0], I[1, 1] * alpha[1]])
    T = jnp.clip(jnp.dot(F_des, b3), 0.15 * T_max, T_max)
    l = p['cdg'][2]
    # M_x = -l T sin(dx) cos(dy), M_y = -l T sin(dy)
    sdy = jnp.clip(-M[1] / (l * T), -0.99, 0.99)
    dyc = jnp.arcsin(sdy)
    sdx = jnp.clip(-M[0] / (l * T * jnp.cos(dyc)), -0.99, 0.99)
    dxc = jnp.arcsin(sdx)
    course = p['cardan_course_cmd']
    return jnp.clip(dxc, -course, course), jnp.clip(dyc, -course, course), T


def couple_lacet(p, x, integ, dt, kp=8.0, ki=16.0):
    """Roulis autour de l'axe (le cap n'importe pas) : PI sur w_z, M_z = -I_zz (kp w_z + ki int w_z), borné à 0,03 N.m
    (environ ±10 % de différentiel de régime) ; l'intégrale compense le déséquilibre des couples d'hélices (kQ, coaxial).
    Renvoie (M_z, nouvelle intégrale)."""
    wz = x[dy.IOM][2]
    integ = jnp.clip(integ + wz * dt, -0.15, 0.15)
    Mz = -p['inertie_cdg'][2, 2] * (kp * wz + ki * integ)
    return jnp.clip(Mz, -0.03, 0.03), integ


# ------------------------------------------------------------------ tâche d'atterrissage (référence commune)
def hauteur_cdg_au_sol(p):
    """Altitude du CdG quand la fusée est posée sur ses 3 patins (m)."""
    return p['cdg'][2] - p['pied_z']


class Tache:
    """Paramètres de la tâche (communs à toutes les méthodes, figés avant les essais)."""
    v_desc_max = 3.0          # m/s, vitesse de descente maximale (reste loin de l'anneau tourbillonnaire : v_h ~ 20 m/s)
    a_frein = 2.0             # m/s^2, décélération du profil de descente
    h_final = 0.6             # m : sous cette hauteur, descente à v_contact constante
    v_contact = 0.4           # m/s, vitesse de descente visée au contact
    tan_cone = jnp.tan(jnp.radians(55.0))   # cône de descente du contrôleur : h >= tan(55°) ||p_xy|| (h : hauteur au-dessus du sol)
    v_h_max = 2.0             # m/s, vitesse horizontale maximale (EmboRockETH : 3 m/s ; 2 m/s ici : moments aéro en descente)
    incl_max = jnp.radians(25.0)           # le contrôleur se limite à 25° (contrainte : 35°) : marge pour les moments aéro
    incl_max_bas = jnp.radians(10.0)       # sous 1 m
    h_coupure = 0.04          # m : sous cette hauteur estimée, ralenti puis coupure


def vz_reference(h, dxy, vxy=0.0, tache=Tache):
    """Vitesse verticale de référence (m/s, < 0 en descente) en fonction de la hauteur h et de la distance horizontale :
    profil de freinage sqrt(v_c^2 + 2 a (h - h_final)), plafonné ; on ne descend pas hors du cône de glissement (on se rapproche
    d'abord) : facteur 0 quand on est hors du cône de plus de 1 m, 1 dedans."""
    vd = jnp.minimum(jnp.sqrt(tache.v_contact ** 2 + 2 * tache.a_frein * jnp.maximum(h - tache.h_final, 0.0)), tache.v_desc_max)
    marge = h - tache.tan_cone * dxy
    s = jnp.clip(1.0 + marge, 0.0, 1.0)
    # dans les 3 derniers mètres, on ne descend que si la vitesse horizontale est faible (translation finie avant)
    s = s * jnp.where(h < 3.0, jnp.clip(1.5 - vxy, 0.0, 1.0), 1.0)
    # sous 0,5 m on descend toujours (pas d'attente au ras du sol)
    s = jnp.where(h < 0.5, jnp.maximum(s, 0.5), s)
    return -vd * s


def incl_max_hauteur(h, tache=Tache):
    """Inclinaison maximale permise par le contrôleur : 10° sous 1,2 m (contrainte : 10° sous 1 m, marge 0,2 m),
    rampe jusqu'à incl_max à 2 m."""
    return tache.incl_max_bas + (tache.incl_max - tache.incl_max_bas) * jnp.clip((h - 1.2) / 0.8, 0.0, 1.0)
