"""Dynamique 6 DDL de la fusée TVC (JAX). Notations : docs/modele.md.

Repère monde W : z vers le haut, origine au sol (cible). Repère corps B : origine au PIVOT du cardan, z = axe vers le nez.
État x (NX = 20) :
  0:3   p     position du CdG dans W (m)
  3:6   v     vitesse du CdG dans W (m/s)
  6:10  q     quaternion corps -> monde (w, x, y, z)
  10:13 om    vitesse angulaire du corps, dans B (rad/s)
  13:15 d     angles de cardan (dx autour de x_B : cadre ; dy autour de y du cadre : bloc moteur) (rad)
  15:17 dd    vitesses de cardan (rad/s)
  17:19 w     régimes des hélices (haute, basse) (rad/s, >= 0)
  19    soc   état de charge de la batterie (0-1)
Commande appliquée u (NU = 4, après retards) : [dx_cmd, dy_cmd (rad), gaz_haut, gaz_bas (0-1)].
Vent : vecteur vitesse de l'air dans W (m/s).
"""
import jax
import jax.numpy as jnp

NX, NU = 20, 4
IP, IV, IQ, IOM, ID, IDD, IW, ISOC = slice(0, 3), slice(3, 6), slice(6, 10), slice(10, 13), slice(13, 15), slice(15, 17), slice(17, 19), 19
N_SOUS_TRONCON = 6


# ------------------------------------------------------------------ quaternions
def quat_mul(a, b):
    w1, x1, y1, z1 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    w2, x2, y2, z2 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return jnp.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                      w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                      w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                      w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], axis=-1)


def quat_rot(q):
    """Matrice de rotation corps -> monde."""
    w, x, y, z = q[0], q[1], q[2], q[3]
    return jnp.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def quat_axe_angle(axe, angle):
    axe = axe / jnp.linalg.norm(axe)
    return jnp.concatenate([jnp.array([jnp.cos(angle / 2)]), jnp.sin(angle / 2) * axe])


def inclinaison(q):
    """Angle entre l'axe de la fusée et la verticale (rad)."""
    return jnp.arccos(jnp.clip(1 - 2 * (q[1] ** 2 + q[2] ** 2), -1.0, 1.0))


# ------------------------------------------------------------------ géométrie dérivée des paramètres
def direction_poussee(d):
    """a(d) = Rx(dx) Ry(dy) e_z dans B, et ses dérivées partielles."""
    cx, sx, cy, sy = jnp.cos(d[0]), jnp.sin(d[0]), jnp.cos(d[1]), jnp.sin(d[1])
    a = jnp.array([sy, -sx * cy, cx * cy])
    da_dx = jnp.array([0.0, -cx * cy, -sx * cy])
    da_dy = jnp.array([cy, sx * sy, -cx * sy])
    return a, da_dx, da_dy


def bandes(p):
    """Bandes aérodynamiques du fuselage : z (m, repère pivot), surface latérale D L (m2)."""
    t = p['troncons']
    k = (jnp.arange(N_SOUS_TRONCON) + 0.5) / N_SOUS_TRONCON
    z = t[:, 0:1] + k[None, :] * (t[:, 1:2] - t[:, 0:1])
    s = (t[:, 1:2] - t[:, 0:1]) / N_SOUS_TRONCON * t[:, 2:3] * jnp.ones_like(k)[None, :]
    return z.reshape(-1), s.reshape(-1)


def points_contact(p):
    """Points de contact possibles (repère pivot) : 3 pieds, 12 points de l'anneau de la jupe, 1 nez."""
    ap = p['aileron_angles']
    pieds = jnp.stack([p['pied_rayon'] * jnp.cos(ap), p['pied_rayon'] * jnp.sin(ap), p['pied_z'] * jnp.ones(3)], -1)
    aj = jnp.arange(12) * (2 * jnp.pi / 12)
    jupe = jnp.stack([p['jupe_rayon'] * jnp.cos(aj), p['jupe_rayon'] * jnp.sin(aj), p['jupe_z'] * jnp.ones(12)], -1)
    nez = jnp.array([[0.0, 0.0, 1.0]]) * p['nez_z']
    return jnp.concatenate([pieds, jupe, nez], 0)


def ocv(p, soc):
    """Tension à vide du pack (V) : table OCV(SoC) par cellule (fiche de paramètres)."""
    return p['n_cellules'] * jnp.interp(jnp.clip(soc, 0.0, 1.0), p['ocv_soc'], p['ocv_cellule'])


def moteur_regime_etabli(p, u, Vb, kq):
    """Régime établi des moteurs (modèle physique identifié au banc du pendule, fiche de paramètres) :
    tension moteur d(u) Vb = R I + Kt w, couple Kt I = Q0 + kQ w^2  ->  (R kQ/Kt) w^2 + Kt w + R Q0/Kt - d Vb = 0."""
    d = jnp.where(u > p['u_seuil_demarrage'], p['d0_rapport_cyclique'] + p['d1_rapport_cyclique'] * jnp.clip(u, 0.0, 1.0), 0.0)
    R, Kt = p['R_moteur_eff'], p['Kt_moteur']
    a = R * kq / Kt
    c = R * p['Q0_moteur'] / Kt - d * Vb
    w = (-Kt + jnp.sqrt(jnp.maximum(Kt * Kt - 4 * a * c, 0.0))) / (2 * a)
    return jnp.maximum(w, 0.0), d


def courant_batterie(p, w, kq, Vb):
    """Courant batterie (A) : puissance électrique des moteurs (R I^2 + Kt w I, I = (Q0 + kQ w^2)/Kt) / Vb + avionique."""
    Im = jnp.where(w > 1.0, (p['Q0_moteur'] + kq * w * w) / p['Kt_moteur'], 0.0)
    pe = jnp.sum(p['R_moteur_eff'] * Im * Im + p['Kt_moteur'] * w * Im)
    return pe / jnp.maximum(Vb, 1.0) + p['courant_avionique']


def tension_batterie(p, soc, w, kq):
    """Tension du pack sous charge : Vb = OCV - R_int I(Vb), point fixe (2 itérations suffisent : R_int I << OCV)."""
    e = ocv(p, soc)
    Vb = e
    for _ in range(3):
        Vb = e - p['r_interne'] * courant_batterie(p, w, kq, Vb)
    return Vb, courant_batterie(p, w, kq, Vb)


def facteur_vrs(p, v_in, T0):
    """Variation relative de l'écoulement à travers le disque, Delta lambda (m/s), selon la vitesse axiale v_in
    (> 0 en montée). Montée : loi d'avance du pendule (Delta lambda = v_in). Descente : vitesse induite empirique
    de Leishman (anneau tourbillonnaire), normalisée pour valoir v_h en stationnaire. Renvoie (Delta lambda, intensité
    de l'anneau tourbillonnaire 0-1 pour le bruit de poussée)."""
    vh = jnp.sqrt(jnp.maximum(T0, 0.5) / (2 * jnp.maximum(p['rho_air'], 0.05) * p['A_disque']))
    x = jnp.clip(v_in / vh, -2.0, 0.0)
    k = p['vrs_leishman_k']
    vi = (k[0] + k[1] * x + k[2] * x ** 2 + k[3] * x ** 3 + k[4] * x ** 4) / k[0] * vh
    dl = jnp.where(v_in >= 0, v_in, jnp.maximum(v_in, -2.0 * vh) + vi - vh)
    intens = jnp.exp(-0.5 * ((v_in / vh + 0.75) / 0.3) ** 2)       # bosse centrée sur V_c = -0,75 v_h
    return dl, intens


# ------------------------------------------------------------------ modèle
def derivee(x, u, vent, p, aux=False, bruit_T=0.0):
    """dx/dt = f(x, u, vent ; p). bruit_T : perturbation de poussée normalisée (pondérée par l'intensité de l'anneau
    tourbillonnaire et vrs_bruit). Avec aux=True renvoie aussi un dict de grandeurs internes."""
    g = p['gravite']
    m = p['masse']
    cdg = p['cdg']
    I = p['inertie_cdg']
    pos, vel, q, om = x[IP], x[IV], x[IQ], x[IOM]
    d, dd, w, soc = x[ID], x[IDD], jnp.maximum(x[IW], 0.0), x[ISOC]
    qn = q / jnp.linalg.norm(q)
    R = quat_rot(qn)
    v_air_b = R.T @ (vel - vent)             # vitesse du CdG par rapport à l'air, dans B

    def v_point(r):                           # r : point dans B relatif au CdG
        return v_air_b + jnp.cross(om, r)

    # ---- servos du cardan (cascade position -> vitesse, saturations) + butées
    dc = jnp.clip(u[0:2], -p['cardan_course_cmd'], p['cardan_course_cmd'])
    dd_des = jnp.clip((dc - d) / p['servo_tau'], -p['servo_vitesse_max'], p['servo_vitesse_max'])
    ddd = jnp.clip(p['servo_kv'] * (dd_des - dd), -p['servo_acc_max'], p['servo_acc_max'])
    hors = jnp.abs(d) - p['cardan_butee']
    ddd = ddd + jnp.where(hors > 0, -5e4 * hors * jnp.sign(d) - 300.0 * dd, 0.0)
    a, da_dx, da_dy = direction_poussee(d + p['cardan_decalage'])
    a_point = da_dx * dd[0] + da_dy * dd[1]

    # ---- moteurs / hélices (modèle physique, facteurs coaxiaux, avance / anneau tourbillonnaire)
    kT = p['kT_haut'] * p['K_obstruction'] * jnp.array([p['coax_poussee_haut'], p['coax_poussee_bas']])
    kQ = p['kQ_haut'] * jnp.array([1.0, p['coax_couple_bas']])
    sens = jnp.array([p['sens_haut'], p['sens_bas']])
    r_piv = -cdg
    T0 = kT * w * w                           # poussées statiques (N)
    v_in = jnp.dot(v_point(r_piv), a)        # > 0 en montée (l'air entre plus vite dans les hélices)
    dl, intens_vrs = facteur_vrs(p, v_in, jnp.sum(T0))
    f_in = jnp.clip(1.0 - dl / (p['kp_avance'] * jnp.maximum(w, 50.0)), 0.0, 1.5)
    f_in = f_in * (1.0 + p['vrs_bruit'] * intens_vrs * bruit_T)
    T = T0 * f_in                            # poussées (N)
    Q = kQ * w * w                           # couples aérodynamiques transmis au corps (N.m)
    V, I_bat = tension_batterie(p, soc, w, kQ)
    w_ss, _ = moteur_regime_etabli(p, u[2:4], V, kQ)
    w_point = (w_ss - w) / p['tau_moteur']
    Tt = jnp.sum(T)

    F_b = Tt * a                             # poussée au pivot
    M_b = jnp.cross(r_piv, F_b)
    M_b = M_b - jnp.sum(sens * Q) * a        # couple de roulis : réaction de l'air sur les hélices
    # traînée de quantité de mouvement (air ingéré par les hélices), au point z_ram
    r_ram = jnp.array([0.0, 0.0, p['z_ram']]) - cdg
    vr = v_point(r_ram)
    T_ref = p['masse'] * p['gravite']
    F_ram = -p['c_ram'] * jnp.sqrt(jnp.maximum(Tt, 0.0) * T_ref) * (vr - jnp.dot(vr, a) * a)   # ~ débit d'air (ṁ ∝ √T)
    F_b = F_b + F_ram
    M_b = M_b + jnp.cross(r_ram, F_ram)

    # ---- aérodynamique du fuselage (bandes en écoulement transverse + traînée axiale)
    rho = p['rho_air']
    zb, sb = bandes(p)
    rb = jnp.stack([jnp.zeros_like(zb), jnp.zeros_like(zb), zb], -1) - cdg
    vb = v_air_b[None, :] + jnp.cross(om[None, :], rb)
    vperp = vb.at[:, 2].set(0.0)
    nperp = jnp.sqrt(jnp.sum(vperp ** 2, -1) + 1e-9)
    Fb_bandes = -0.5 * rho * p['cd_transverse'] * (sb * nperp)[:, None] * vperp
    ua = v_air_b[2]
    a_ref = p['A_ref']
    s_mont = 0.5 * (1.0 + jnp.tanh(ua / 0.5))          # 1 : air venant du nez (montée), 0 : du culot (descente)
    cd_ax = s_mont * p['cd_axial'] + (1 - s_mont) * p['cd_axial_descente']
    F_ax = jnp.array([0.0, 0.0, -0.5 * rho * cd_ax * a_ref * jnp.abs(ua) * ua])
    F_aero = jnp.sum(Fb_bandes, 0) + F_ax
    M_aero = jnp.sum(jnp.cross(rb, Fb_bandes), 0)
    # portance potentielle du corps (Barrowman, hors ailerons) : F_i = -1/2 rho A_ref CNa_i |V| v_perp(z_i)
    vnorm = jnp.sqrt(jnp.sum(v_air_b ** 2) + 1e-9)
    for comp, poids in ((p['barrowman_montee'], s_mont), (p['barrowman_descente'], 1 - s_mont)):
        rz = jnp.stack([jnp.zeros(comp.shape[0]), jnp.zeros(comp.shape[0]), comp[:, 1]], -1) - cdg
        vz = v_air_b[None, :] + jnp.cross(om[None, :], rz)
        vzp = vz.at[:, 2].set(0.0)
        Fz = -0.5 * rho * a_ref * (poids * p['barrowman_echelle'] * comp[:, 0] * vnorm)[:, None] * vzp
        F_aero = F_aero + jnp.sum(Fz, 0)
        M_aero = M_aero + jnp.sum(jnp.cross(rz, Fz), 0)
    # ailerons : plaques planes radiales, corde selon z (force normale : portance linéaire ∝ v_n |v_z| + écoulement transverse)
    ang = p['aileron_angles']
    er = jnp.stack([jnp.cos(ang), jnp.sin(ang), jnp.zeros_like(ang)], -1)
    nf = jnp.stack([-jnp.sin(ang), jnp.cos(ang), jnp.zeros_like(ang)], -1)
    rf = p['aileron_centre'][0] * er + jnp.array([0.0, 0.0, 1.0]) * p['aileron_centre'][1] - cdg
    vf = v_air_b[None, :] + jnp.cross(om[None, :], rf)
    vn = jnp.sum(vf * nf, -1)
    vax = jnp.abs(vf[:, 2])                    # composante selon la corde (axe) : seule elle crée de la portance
    cna_1 = p['aileron_cna'] * a_ref / (1.5 * p['aileron_aire'])   # C_Na des 3 ailerons (réf. A_ref) -> par aileron
    Ff = (-0.5 * rho * p['aileron_aire'] * (cna_1 * vn * vax + p['cd_transverse'] * jnp.abs(vn) * vn))[:, None] * nf
    F_aero = F_aero + jnp.sum(Ff, 0)
    M_aero = M_aero + jnp.sum(jnp.cross(rf, Ff), 0)
    F_b = F_b + F_aero
    M_b = M_b + M_aero

    # ---- contact au sol (z = 0) : ressort-amortisseur unilatéral + frottement de Coulomb régularisé
    rc = points_contact(p) - cdg
    Pc = pos[None, :] + rc @ R.T
    Vc = vel[None, :] + jnp.cross(om[None, :], rc) @ R.T
    pen = -Pc[:, 2]
    en_contact = pen > 0
    Fn = jnp.where(en_contact, jnp.maximum(p['sol_k'] * pen - p['sol_c'] * Vc[:, 2], 0.0), 0.0)
    vt = Vc[:, 0:2]
    Ft = -p['sol_mu'] * Fn[:, None] * vt / jnp.sqrt(jnp.sum(vt * vt, -1, keepdims=True) + p['sol_eps'] ** 2)
    Fc_w = jnp.concatenate([Ft, Fn[:, None]], -1)
    Fc_b = Fc_w @ R                          # (R^T F) ligne par ligne
    M_b = M_b + jnp.sum(jnp.cross(rc, Fc_b), 0)
    F_contact_w = jnp.sum(Fc_w, 0)

    # ---- équations du mouvement
    F_w = R @ F_b + F_contact_w
    acc = F_w / m + jnp.array([0.0, 0.0, -g])
    hs = jnp.sum(sens * w)
    h_r = p['J_rotor'] * hs * a
    h_r_point = p['J_rotor'] * (jnp.sum(sens * w_point) * a + hs * a_point)
    ey_c = jnp.array([0.0, jnp.cos(d[0]), jnp.sin(d[0])])            # axe y du cadre dans B
    ex = jnp.array([1.0, 0.0, 0.0])
    h_g = p['inertie_mobile_x'] * dd[0] * ex + p['inertie_mobile_y'] * dd[1] * ey_c
    h_g_point = (p['inertie_mobile_x'] * ddd[0] * ex
                 + p['inertie_mobile_y'] * (ddd[1] * ey_c + dd[1] * dd[0] * jnp.cross(ex, ey_c)))
    L = I @ om + h_r + h_g
    om_point = jnp.linalg.solve(I, M_b - jnp.cross(om, L) - h_r_point - h_g_point)
    q_point = 0.5 * quat_mul(qn, jnp.concatenate([jnp.zeros(1), om]))
    soc_point = -I_bat / (3600.0 * p['capacite'])

    xp = jnp.concatenate([vel, acc, q_point, om_point, dd, ddd, w_point, soc_point[None]])
    if not aux:
        return xp
    info = dict(T=T, Q=Q, V=V, w_ss=w_ss, v_in=v_in, intens_vrs=intens_vrs, I_bat=I_bat, a=a, F_aero_b=F_aero, M_aero_b=M_aero, F_ram_b=F_ram,
                F_contact_w=F_contact_w, n_contact=jnp.sum(en_contact), contact_pieds=en_contact[:3],
                contact_autre=jnp.any(en_contact[3:]), acc_specifique_b=R.T @ (acc + jnp.array([0.0, 0.0, g])),
                pen_max=jnp.max(pen), M_tvc_b=jnp.cross(r_piv, Tt * a))
    return xp, info


def normaliser(x):
    q = x[IQ]
    return x.at[IQ].set(q / jnp.linalg.norm(q)).at[IW].set(jnp.maximum(x[IW], 0.0))


def pas_rk4(x, u, vent, p, dt, bruit_T=0.0):
    """Un pas RK4 à commande et vent constants, puis renormalisation du quaternion."""
    k1 = derivee(x, u, vent, p, bruit_T=bruit_T)
    k2 = derivee(x + 0.5 * dt * k1, u, vent, p, bruit_T=bruit_T)
    k3 = derivee(x + 0.5 * dt * k2, u, vent, p, bruit_T=bruit_T)
    k4 = derivee(x + dt * k3, u, vent, p, bruit_T=bruit_T)
    return normaliser(x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4))


def etat_initial(pos=(0.0, 0.0, 5.0), vel=(0.0, 0.0, 0.0), q=(1.0, 0.0, 0.0, 0.0), om=(0.0, 0.0, 0.0),
                 w=(0.0, 0.0), soc=1.0, d=(0.0, 0.0)):
    return jnp.concatenate([jnp.asarray(pos, jnp.float32), jnp.asarray(vel, jnp.float32), jnp.asarray(q, jnp.float32),
                            jnp.asarray(om, jnp.float32), jnp.asarray(d, jnp.float32), jnp.zeros(2),
                            jnp.asarray(w, jnp.float32), jnp.array([soc], jnp.float32)])


def energie_mecanique(x, p):
    """Énergie cinétique (translation + rotation du corps) + potentielle (J), hors rotors."""
    om = x[IOM]
    return (0.5 * p['masse'] * jnp.sum(x[IV] ** 2) + 0.5 * om @ p['inertie_cdg'] @ om
            + p['masse'] * p['gravite'] * x[2])
