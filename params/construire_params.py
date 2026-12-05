# -*- coding: utf-8 -*-
"""Fiche de paramètres unique de la fusée TVC -> params/fusee_params.json (+ fusee_params.md lisible).

Chaîne complète (rejouable) :
  1. (FreeCAD, seulement si la CAO change)  FUSEE_TVC_CAO=<chemin vers le projet CAO> freecadcmd params/extraire_cad.py
                                            FUSEE_TVC_CAO=<chemin vers le projet CAO> freecadcmd params/extraire_profil.py
  2. python3 params/construire_params.py    (relance masses_cad, propulsion, aero puis assemble la fiche)

Format (le même que params_provisoires_b.py) :
  {"meta": {...}, "parametres": {nom: {"valeur", "unite", "source", "type_source", "plage": [min, max] | null, "note"?}}}
type_source ∈ {CAO, mesure pendule, fiche, littérature, estimation, calcul}. Repère corps : origine = centre du cardan,
z = axe de la fusée vers le nez, x/y = axes des pivots du cardan (cadre autour de x, bloc moteur autour de y). SI partout.
"""
import json, math, os, sys, datetime
import numpy as np

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ICI)
import masses_cad, propulsion, aero  # noqa: E402

G0 = 9.80665
# ---------------------------------------------------------------- servos Feetech STS3032 + biellettes (CAO)
SERVO = dict(couple_bloque=4.5 * G0 / 100, couple_nominal=1.5 * G0 / 100, vitesse_vide=math.radians(60) / 0.09,
             resolution=2 * math.pi / 4096, courant_bloque=1.2, tension=(4.8, 6.0))
Z_BIEL, R_BRAS = 0.022, 0.015       # levier du cardan (hauteur des biellettes) et bras de servo : sin φ = (22/15) sin θ


def theta_vers_phi(th):
    return math.asin(Z_BIEL / R_BRAS * math.sin(th))


def dtheta_dphi(th):
    ph = theta_vers_phi(th)
    return R_BRAS * math.cos(ph) / (Z_BIEL * math.cos(th))


def main():
    mc = masses_cad.main(4000)
    pr = propulsion.main()
    ae = aero.main()
    P = {}

    def par(nom, valeur, unite, type_source, source, plage=None, rel=None, note=None):
        v = np.asarray(valeur, dtype=float)
        if plage is None and rel is not None and v.ndim == 0:
            plage = [float(v) * (1 - rel), float(v) * (1 + rel)]
        source = source.replace('%%', '%'); note = note.replace('%%', '%') if note else note
        d = dict(valeur=v.tolist(), unite=unite, type_source=type_source, source=source,
                 plage=None if plage is None else sorted(float(x) for x in plage))
        if note:
            d['note'] = note
        P[nom] = d

    f = mc['fusee']; st = mc['monte_carlo']['stats']; car = mc['cardan']
    # ======================================================== masses et inerties
    par('masse', f['masse_kg'], 'kg', 'CAO', 'masses_cad.py : volume CAO x matériau par pièce, catalogue, câblage V2l',
        [f['masse_kg'] * 0.95, f['masse_kg'] * 1.05],
        note='MC 95 %% : %.3f-%.3f kg (σ = %.1f g) ; plage élargie à ±5 %% (biais de modèle : remplissage, colle, fils) tant que la fusée n\'est pas pesée' % (
            st['masse_g']['p2.5'] * 1e-3, st['masse_g']['p97.5'] * 1e-3, st['masse_g']['ecart_type']))
    par('cdg', f['cdg_m'], 'm', 'CAO', 'masses_cad.py (cardan au neutre)',
        note='σ MC : x %.2f mm, y %.2f mm, z %.2f mm' % (st['cdg_x_mm']['ecart_type'], st['cdg_y_mm']['ecart_type'], st['cdg_z_mm']['ecart_type']))
    par('inertie_cdg', f['inertie_au_cdg_kg_m2'], 'kg.m2', 'CAO', 'masses_cad.py, au CdG, axes corps',
        note='σ MC : Ixx %.1f %%, Iyy %.1f %%, Izz %.1f %%' % tuple(100 * st[k]['ecart_type'] / st[k]['moy'] for k in ('Ixx_g_mm2', 'Iyy_g_mm2', 'Izz_g_mm2')))
    P['inertie_cdg']['incertitude_rel'] = 0.08
    par('inerties_principales', f['inerties_principales_kg_m2'], 'kg.m2', 'calcul', 'valeurs propres de inertie_cdg')
    par('incertitude_cdg_z', 0.005, 'm', 'estimation', 'MC σ_z %.1f mm x ~2 + remplissage/colle/peinture non modélisés' % st['cdg_z_mm']['ecart_type'], [0.002, 0.010])
    par('incertitude_cdg_xy', 0.002, 'm', 'estimation', 'balourd latéral (CdG CAO à (%.1f, %.1f) mm de l\'axe) ; fils et cartes réels' % (f['cdg_m'][0] * 1e3, f['cdg_m'][1] * 1e3), [0.0, 0.004])
    b, c, mob, corps = car['bloc_moteur'], car['cadre'], car['partie_mobile'], car['corps_sans_partie_mobile']
    par('masse_mobile', mob['masse_kg'], 'kg', 'CAO', 'bloc moteur (%.1f g) + cadre de cardan (%.1f g)' % (b['masse_kg'] * 1e3, c['masse_kg'] * 1e3), rel=0.05)
    par('cdg_mobile', mob['cdg_m'], 'm', 'CAO', 'bloc + cadre, par rapport au centre du cardan (équilibré à < 1 mm)')
    par('masse_bloc_moteur', b['masse_kg'], 'kg', 'CAO', 'sous-assemblage Bloc moteur + rotule/vis du levier Y + ½ biellette Y + fils de phase mobiles', rel=0.05)
    par('cdg_bloc_moteur', b['cdg_m'], 'm', 'CAO', 'repère corps, cardan au neutre')
    par('inertie_bloc_moteur_cdg', b['inertie_au_cdg_kg_m2'], 'kg.m2', 'CAO', 'au CdG du bloc, axes corps (rotors à l\'arrêt)', note='±15 %')
    par('masse_cadre', c['masse_kg'], 'kg', 'CAO', 'cadre + roulements Y + vis pivots Y + inserts + rotule X + ½ biellette X', rel=0.08)
    par('cdg_cadre', c['cdg_m'], 'm', 'CAO', '')
    par('inertie_cadre_cdg', c['inertie_au_cdg_kg_m2'], 'kg.m2', 'CAO', 'au CdG du cadre, axes corps', note='±15 %')
    par('inertie_mobile_x', mob['J_axe_X_bloc_plus_cadre_kg_m2'], 'kg.m2', 'CAO', 'bloc + cadre autour de l\'axe X des pivots (servo X)', rel=0.15)
    par('inertie_mobile_y', mob['J_axe_Y_bloc_seul_kg_m2'], 'kg.m2', 'CAO', 'bloc seul autour de l\'axe Y des pivots (servo Y)', rel=0.15)
    par('masse_corps', corps['masse_kg'], 'kg', 'CAO', 'fusée sans bloc ni cadre', rel=0.03)
    par('cdg_corps', corps['cdg_m'], 'm', 'CAO', '')
    par('inertie_corps_cdg', corps['inertie_au_cdg_kg_m2'], 'kg.m2', 'CAO', 'corps seul, à son CdG', note='±6 %')
    par('pivot_cardan', [0.0, 0.0, 0.0], 'm', 'CAO', 'les 2 axes se coupent au centre ; paliers X à ±37,5 mm, Y à ±25 mm (684ZZ)')
    par('cdg_au_dessus_du_cardan', f['cdg_au_dessus_du_cardan_m'], 'm', 'CAO', 'bras de levier de la poussée vectorisée',
        [st['cdg_z_mm']['p2.5'] * 1e-3 - 0.003, st['cdg_z_mm']['p97.5'] * 1e-3 + 0.003])
    ro = mc['rotors']
    par('J_rotor', ro['J_total_un_rotor_kg_m2'], 'kg.m2', 'CAO', 'rotor moteur %.2g (estimé : cloche/aimants/arbre 14 g) + hélice %.2g (STEP Gemfan à 4,3 g) + écrou' % (ro['J_rotor_moteur_kg_m2'], ro['J_helice_kg_m2']),
        rel=0.25, note='inertie réelle pour gyroscopie et couple de réaction ; à ne pas confondre avec J_r_eff (8,6e-6) qui reproduit τ au banc')
    par('J_rotor_eff_dynamique', propulsion.M['Jr_eff'], 'kg.m2', 'mesure pendule', 'banc 29/10 : τ ≈ 34 ms (J_r et R non séparables)', rel=0.3)
    par('masse_tournante_rotor', ro['masse_tournante_un_rotor_kg'], 'kg', 'estimation', 'rotor 14 g + hélice 4,3 g + écrou 2,5 g', rel=0.15)
    # ======================================================== propulsion
    M = propulsion.M; cx = pr['coaxial']
    par('kT_haut', M['kT'], 'N.s2/rad2', 'mesure pendule', 'banc 21/10, 213 paliers, T = k_T Ω² (hélice isolée)', rel=0.08,
        note='plus κ_T,haut = %.2f et K_obstruction = %.2f dans le simulateur' % (cx['kappa_T_haut'], cx['K_obstruction']))
    par('kQ_haut', M['kQ'], 'N.m.s2/rad2', 'mesure pendule', 'banc (courant ESC, K_t I = Q_0 + k_Q Ω²)', rel=0.2)
    par('Q0_moteur', M['Q0'], 'N.m', 'mesure pendule', 'pertes à tout régime (banc)', rel=0.3)
    par('coax_poussee_haut', cx['kappa_T_haut'], '-', 'littérature', 'h/D = 0,77 : effet de la basse sur la haute faible (Coleman 1997)', cx['incertitudes']['kappa_T_haut'])
    par('coax_poussee_bas', round(cx['kappa_T_bas'], 3), '-', 'calcul', 'tranche de Froude + avance du pendule ; littérature 0,7-0,85', cx['incertitudes']['kappa_T_bas'])
    par('coax_couple_bas', cx['kappa_Q_bas'], '-', 'estimation', 'Froude seul %.2f, + récupération du tourbillon contrarotatif' % cx['kappa_Q_bas_froude'], cx['incertitudes']['kappa_Q_bas'])
    par('K_obstruction', cx['K_obstruction'], '-', 'mesure pendule', 'cage du banc −1 à −3,6 %% ; moyeu, moteur bas, cadre dans le flux', cx['incertitudes']['K_obstruction'])
    par('sens_haut', -1.0, '-', 'CAO', 'hélice haute CW vue de dessus : Ω_haut selon −z')
    par('sens_bas', 1.0, '-', 'CAO', 'hélice basse CCW vue de dessus : Ω_bas selon +z')
    par('Kt_moteur', M['Kt'], 'N.m/A', 'fiche', '1/KV, KV = 1900 tr/min/V')
    par('R_moteur_eff', M['R'], 'ohm', 'mesure pendule', 'moteur 59 mΩ (fiche) + ESC + fils, via τ au banc', [0.08, 0.13])
    par('d0_rapport_cyclique', M['d0'], '-', 'mesure pendule', 'd(u) = d0 + d1 u, 213 paliers', rel=0.3)
    par('d1_rapport_cyclique', M['d1'], '-', 'mesure pendule', 'idem', rel=0.05)
    par('u_seuil_demarrage', M['u_seuil'], '-', 'mesure pendule', 'd = 0 sous 2,5-5 %', [0.025, 0.05])
    par('kp_avance', M['kp'], 'm/rad', 'mesure pendule', 'T = T_ss max(0, 1 − V_in/(k_p Ω)) ; pas effectif 123 mm/tr (nominal 118)', rel=0.3)
    dyn = pr['dynamique']
    par('tau_moteur', dyn['tau_m_s'], 's', 'mesure pendule', dyn['source'], dyn['tau_m_plage_s'])
    par('retard_moteur', dyn['t_d_s'], 's', 'mesure pendule', 'pendule t_d 10 ms ; régime 2-5 ms au banc', dyn['t_d_plage_s'])
    par('kv_eff', 1900 * 2 * math.pi / 60, 'rad/s/V', 'fiche', 'KV à vide (le régime en charge suit du modèle physique)', rel=0.05)
    par('rayon_helice', M['R_helice'], 'm', 'fiche', 'Gemfan 51466 : 5,1"')
    par('A_disque', pr['A_disque_m2'], 'm2', 'calcul', 'π (R² − R_moyeu²), moyeu 8 mm')
    par('z_helice_haut', 0.0496, 'm', 'CAO', 'repère bloc moteur (tourne avec le cardan)')
    par('z_helice_bas', -0.0496, 'm', 'CAO', 'idem')
    par('rpm_max_6S', pr['saturations']['rpm_max_estime'], 'tr/min', 'calcul', 'modèle physique à 22,2 V, plein gaz', rel=0.05)
    pn = pr['points_de_fonctionnement']['points']
    par('poussee_max_totale', pn['nominale (SoC 50 %)']['T_max_N'], 'N', 'calcul', 'plein gaz, SoC 50 %%, chute de tension et pertes coaxiales comprises',
        [pn['basse (SoC 20 %)']['T_max_N'] * 0.92, pn['pleine (SoC 100 %)']['T_max_N'] * 1.05])
    par('poussee_sur_poids_max', pn['nominale (SoC 50 %)']['T_max_sur_poids'], '-', 'calcul', 'idem (pleine : %.2f, basse : %.2f)' % (
        pn['pleine (SoC 100 %)']['T_max_sur_poids'], pn['basse (SoC 20 %)']['T_max_sur_poids']),
        [pn['basse (SoC 20 %)']['T_max_sur_poids'] * 0.9, pn['pleine (SoC 100 %)']['T_max_sur_poids'] * 1.05])
    par('gaz_vol_stationnaire', [pn['nominale (SoC 50 %)']['u_haut'], pn['nominale (SoC 50 %)']['u_bas']], '-', 'calcul',
        'u (haut, bas) à SoC 50 %%, couple de lacet nul', [pn['pleine (SoC 100 %)']['u_haut'], pn['basse (SoC 20 %)']['u_bas']])
    par('courant_vol_stationnaire', pn['nominale (SoC 50 %)']['I_batterie_A'], 'A', 'calcul', 'batterie, 2 moteurs + 0,6 A avionique', rel=0.15)
    par('autonomie_vol_stationnaire', pr['autonomie_vol_stationnaire_s'], 's', 'calcul', '80 %% de 1300 mAh', rel=0.2)
    par('I_moteur_max', 45.0, 'A', 'fiche', 'EMAX crête 6S ; ESC Tekko32 65 A continus/voie')
    par('rapport_trim_lacet', math.sqrt(1 / cx['kappa_Q_bas']), '-', 'calcul', 'Ω_bas/Ω_haut pour couple de lacet nul', [math.sqrt(1 / 1.05), math.sqrt(1 / 0.85)])
    par('dN_lacet_d_epsilon', pr['lacet']['dN_d_epsilon_Nm'], 'N.m', 'calcul', 'couple de lacet par unité de ΔΩ/Ω antisymétrique (vol stationnaire)', rel=0.25)
    # batterie
    bt = pr['batterie']
    par('n_cellules', 6, '-', 'fiche', 'Tattu R-Line V4 1300 6S 130C')
    par('capacite', bt['C_Ah'], 'A.h', 'fiche', 'nominale', bt['incertitudes']['C_Ah_utile'])
    par('r_interne', bt['R_pack'], 'ohm', 'estimation', '6 x 5,5 mΩ (4-8 mΩ relevés, neuf) + 6 mΩ connectique', bt['incertitudes']['R_pack_ohm'],
        note='le jeu de base avait 0,12 Ω (trop pessimiste pour une 130C) ; vieillissement/froid : x2')
    par('ocv_soc', bt['SoC'], '-', 'littérature', 'grille de SoC pour ocv_cellule')
    par('ocv_cellule', bt['OCV_element_V'], 'V', 'littérature', 'courbe OCV LiPo typique au repos', note='±30 mV')
    par('ocv_vide', 3.5, 'V/cellule', 'littérature', 'SoC ~5 %')
    par('ocv_plein', 4.2, 'V/cellule', 'fiche', '')
    # ======================================================== cardan et servos
    th15, th19 = math.radians(15), math.radians(19)
    par('cardan_course_cmd', th15, 'rad', 'CAO', '±15° en commande (CAO, THETA)')
    par('cardan_butee', th19, 'rad', 'CAO', 'butée mécanique ≥ 19° (mesure sur la CAO : premier contact 20-26°)')
    par('biellette_rapport', Z_BIEL / R_BRAS, '-', 'CAO', 'sin φ_servo = (Z_biel/R_bras) sin θ_cardan, levier 22 mm / bras 15 mm',
        note='PAS 1:1 : le servo tourne de %.1f° pour 15° de cardan (%.1f° pour 19°)' % (math.degrees(theta_vers_phi(th15)), math.degrees(theta_vers_phi(th19))))
    wv = SERVO['vitesse_vide']
    par('servo_vitesse_vide', wv, 'rad/s', 'fiche', 'STS3032 : 0,09 s/60° à 6 V (667°/s, arbre du servo)', rel=0.1)
    par('servo_vitesse_max', wv * dtheta_dphi(0.0) * 0.8, 'rad/s', 'calcul', 'au cardan : vitesse à vide x (15/22) x 0,8 (charge, PD)', [wv * dtheta_dphi(th15) * 0.6, wv * dtheta_dphi(0.0)],
        note='%.0f°/s au neutre ; rapport dθ/dφ = %.3f au neutre, %.3f à 15°' % (math.degrees(wv * dtheta_dphi(0) * 0.8), dtheta_dphi(0), dtheta_dphi(th15)))
    par('servo_couple_bloque', SERVO['couple_bloque'], 'N.m', 'fiche', '4,5 kg·cm à 6 V (1,2 A)')
    par('cardan_couple_max', SERVO['couple_bloque'] * Z_BIEL / R_BRAS, 'N.m', 'calcul', 'couple bloqué ramené au cardan (x 22/15)', rel=0.2)
    Jx = mob['J_axe_X_bloc_plus_cadre_kg_m2']
    par('servo_acc_max', 1500.0, 'rad/s2', 'estimation', 'couple bloqué/J = %.0f rad/s² ; pendule (ST3025) A = 2140 ; marge pour frottement et courant' % (SERVO['couple_bloque'] * Z_BIEL / R_BRAS / Jx), [800.0, 3000.0])
    par('servo_omega', 195.0, 'rad/s', 'mesure pendule', 'ω_s du PD interne Feetech (ST3025 identifié sur le pendule) ; STS3032 même firmware', [140.0, 250.0])
    par('servo_tau', 0.020, 's', 'mesure pendule', '1er ordre équivalent (2ζ/ω_s ~ 10-20 ms + saturation de vitesse)', [0.012, 0.035])
    par('servo_kv', 200.0, '1/s', 'mesure pendule', 'gain P en vitesse (≈ ω_s) — compatibilité avec le jeu de base', [140.0, 250.0])
    par('servo_retard', 0.015, 's', 'mesure pendule', 'pendule : 23 ms commande→tête dont ~10 ms de période de l\'ESP32 ; bus 1 Mbit/s', [0.008, 0.030])
    par('servo_quantum', SERVO['resolution'] * dtheta_dphi(0.0), 'rad', 'fiche', '4096 pas/tr (0,088°) x 15/22 -> %.3f° au cardan' % math.degrees(SERVO['resolution'] * dtheta_dphi(0.0)))
    par('servo_jeu', math.radians(0.5) * dtheta_dphi(0.0), 'rad', 'estimation', 'jeu réducteur 0,3-1,3° (STS3215, pendule) x 15/22 + rotules', [0.0, math.radians(1.3) * dtheta_dphi(0.0)])
    # couples parasites sur le cardan (vérification de la marge du servo)
    Hnet = ro['J_total_un_rotor_kg_m2'] * abs(pn['nominale (SoC 50 %)']['rpm_bas'] - pn['nominale (SoC 50 %)']['rpm_haut']) * 2 * math.pi / 60
    par('H_net_rotors_vol', Hnet, 'N.m.s', 'calcul', 'J_rotor (Ω_bas − Ω_haut) au trim ; gyroscopie ≈ H x ω_corps (≈ %.4f N·m à 3 rad/s)' % (3 * Hnet), rel=1.0)
    par('reaction_cardan_typique', Jx * 1500.0, 'N.m', 'calcul', 'J_mobile x servo_acc_max : couple de réaction sur le corps, à modéliser (vs M_TVC 15° = %.2f N·m)' % ae['comparaison_moments']['M_TVC_15deg_vol_stationnaire_Nm'], rel=0.5)
    # ======================================================== aéro
    g = ae['geometrie']; br = ae['barrowman']; tr = ae['trainee']; am = ae['amortissement_tangage']
    par('troncons', [[g['z_bas'], g['z_transition_bas'], 2 * g['r_bas']], [g['z_transition_bas'], g['z_transition_haut'], (g['r_bas'] + g['r_tube'])],
                     [g['z_transition_haut'], g['z_nez_base'], 2 * g['r_tube']], [g['z_nez_base'], g['z_nez_pointe'], g['r_tube']]],
        'm', 'CAO', '[z_bas, z_haut, Ø moyen] : jupe+cage Ø164, cône d\'admission, tubes Ø65, nez (profil_ext.json)')
    par('d_ref', ae['reference']['d_ref_m'], 'm', 'CAO', 'Ø de référence aéro (bas)')
    par('A_ref', ae['reference']['A_ref_m2'], 'm2', 'calcul', 'π d_ref²/4')
    par('A_laterale', ae['surfaces']['A_laterale_enveloppe_m2'], 'm2', 'CAO', 'surface projetée latérale (enveloppe, sans ailerons)')
    par('z_A_laterale', ae['surfaces']['z_centre_A_laterale_m'], 'm', 'CAO', 'centre de la surface latérale')
    par('cd_transverse', tr['transverse_Cd_cylindre']['valeur'], '-', 'littérature', tr['transverse_Cd_cylindre']['note'], tr['transverse_Cd_cylindre']['plage'])
    par('cd_axial', tr['axiale_CD_ref_Aref']['montee'], '-', 'estimation', tr['axiale_CD_ref_Aref']['source'], tr['axiale_CD_ref_Aref']['plage'],
        note='descente culot en avant : %.1f' % tr['axiale_CD_ref_Aref']['descente_culot'])
    par('aileron_n', 3, '-', 'CAO', '')
    par('aileron_angles', [math.radians(a) for a in (80, 200, 320)], 'rad', 'CAO', '')
    par('aileron_aire', ae['surfaces']['A_un_aileron_m2'], 'm2', 'CAO', 'trapèze racine 62 / saumon 26 mm, envergure 67 mm')
    fb = [x for x in br['montee_nez_en_avant']['composantes'] if 'ailerons' in x[0]][0]
    par('aileron_centre', [0.5 * (0.0826 + 0.150), fb[2]], 'm', 'calcul', '[rayon, z] du centre de poussée des ailerons (Barrowman, montée)')
    par('aileron_cna', ae['ailerons_barrowman']['cna_ailerons_seuls'] * ae['ailerons_barrowman']['K_interference'], '1/rad', 'littérature', 'Barrowman, 3 ailerons + interférence, réf. A_ref', rel=0.25)
    for nom, k in (('montee', 'montee_nez_en_avant'), ('descente', 'descente_culot_en_avant')):
        par('CN_alpha_%s' % nom, br[k]['C_N_alpha_total_par_rad'], '1/rad', 'littérature', 'Barrowman (réf. A_ref) : ' + ', '.join('%s %.2f@z=%.3f' % tuple(x) for x in br[k]['composantes']), rel=0.3 if nom == 'montee' else 0.6)
        par('z_cp_%s' % nom, br[k]['z_cp_m'], 'm', 'littérature', 'centre de poussée aéro, Barrowman', note='marge statique %.2f calibre(s), %s' % (br[k]['marge_statique_calibres'], 'STABLE' if br[k]['statiquement_stable'] else 'INSTABLE'))
        par('somme_CNa_dz_%s' % nom, br[k]['somme_CNa_dz_m'], 'm', 'calcul', 'M_aéro = q A_ref α Σ C_Nα,i (z_i − z_cg)', rel=0.4 if nom == 'montee' else 0.7)
    par('amort_tangage_aero', 0.5 * aero.RHO * ae['reference']['A_ref_m2'] * br['montee_nez_en_avant']['somme_CNa_dz2_m2'], 'kg/m', 'calcul',
        'M_q = −c V q avec c = ½ρ A_ref Σ|C_Nα,i|Δz_i² (%.4f N·m·s/rad à 10 m/s)' % am['c_barrowman_Nms_rad'][2], rel=0.5)
    par('amort_tangage_quadratique', am['k_rotation_quadratique_Nms2_rad2'], 'N.m.s2/rad2', 'calcul', 'traînée transverse en rotation pure : −k |q| q', rel=0.5)
    tq = pr['trainee_quantite_mouvement']
    par('c_ram', tq['k_md_vol_N_s_m'] / (f['masse_kg'] * G0), 's/m', 'calcul', 'traînée de quantité de mouvement : F = −c_ram T v_perp (k_md = ṁ = %.3f N·s/m en stationnaire)' % tq['k_md_vol_N_s_m'],
        [tq['plage'][0] / (f['masse_kg'] * G0), tq['plage'][1] / (f['masse_kg'] * G0)], note='forme linéaire en T de le jeu de base ; plus fidèle : ∝ sqrt(T)')
    par('z_ram', 0.05, 'm', 'estimation', 'entre le plan des hélices (z = 0) et l\'admission (z ≈ 0,10)', [0.0, 0.10])
    ea = pr['ecoulement_axial']
    par('v_h', ea['v_h_m_s'], 'm/s', 'calcul', 'vitesse induite idéale du coaxial en stationnaire (charge du disque ~960 N/m²)', rel=0.1)
    par('vrs_plage_descente', [0.3 * ea['v_h_m_s'], 1.5 * ea['v_h_m_s']], 'm/s', 'littérature', 'anneau tourbillonnaire : descente axiale 0,3-1,5 v_h (Leishman ; Johnson 2005)',
        note='les descentes visées (10-20 m/s) sont DANS cette plage')
    par('vrs_leishman_k', ea['leishman_k'], '-', 'littérature', 'v_i/v_h = κ + k1 x + … + k4 x⁴, x = V_c/v_h ∈ [−2, 0]')
    par('rho_air', 1.225, 'kg/m3', 'littérature', 'ISA niveau de la mer', [1.10, 1.25])
    # ======================================================== géométrie sol (reprise de le jeu de base, vérifiée CAO)
    par('pied_rayon', 0.150, 'm', 'CAO', 'axe du fuseau de saumon des ailerons (patins)')
    par('pied_z', -0.106, 'm', 'CAO', 'petit plat d\'appui au sol (z = −106 mm)')
    par('jupe_rayon', 0.0826, 'm', 'CAO', 'rayon extérieur de la jupe')
    par('jupe_z', g['z_bas'], 'm', 'CAO', 'bas de la jupe')
    par('nez_z', g['z_nez_pointe'], 'm', 'CAO', 'pointe du nez (caméra)')
    par('gravite', G0, 'm/s2', 'littérature', 'standard')
    h_sol = f['cdg_m'][2] + 0.106
    par('angle_basculement_sol', math.atan(0.150 * math.cos(math.radians(60)) / h_sol), 'rad', 'calcul', '3 patins à r = 150 mm, CdG à %.0f mm du sol' % (h_sol * 1e3))

    meta = {'version': 'v1, %s' % datetime.date.today().strftime('%d/%m/%Y'),
            'repere': 'corps : origine = centre du cardan, z = axe vers le nez, x/y = axes des pivots (cadre autour de x par rapport au corps, bloc autour de y par rapport au cadre), cardan au neutre',
            'unites': 'SI', 'source_cao': mc['source_cad'],
            'chaine': 'params/extraire_cad.py + extraire_profil.py (FreeCAD) -> masses_cad.py, propulsion.py, aero.py -> construire_params.py',
            'compatibilite': 'mêmes noms que params/fusee_params_provisoire.json + ajouts',
            'detail': {'masses': 'params/masses_cad.json', 'propulsion': 'params/propulsion.json', 'aero': 'params/aero.json'}}
    out = {'meta': meta, 'parametres': P}
    json.dump(out, open(os.path.join(ICI, 'fusee_params.json'), 'w'), indent=1, ensure_ascii=False)
    ecrire_md(out, mc, pr, ae)
    return out


def fmt(v):
    if isinstance(v, list):
        if v and isinstance(v[0], list):
            return '[' + '; '.join('[' + ', '.join('%.4g' % x for x in r) + ']' for r in v) + ']'
        return '[' + ', '.join('%.4g' % x for x in v) + ']'
    return '%.4g' % v


def ecrire_md(out, mc, pr, ae):
    L = ['# Fiche de paramètres de la fusée TVC (`fusee_params.json`)', '',
         'Générée par `params/construire_params.py` (%s). Repère : %s. Unités SI.' % (out['meta']['version'], out['meta']['repere']), '',
         'Sources : **CAO** (projet CAO de la fusée, commit %s), **mesure pendule** (dossier `pendule/` et `donnees/`, banc 10/2026 et pendule 11/2026), **fiche** fabricant, '
         '**littérature**, **calcul** (dérivé des précédents), **estimation**.' % mc['source_cad']['commit_fusee_tvc'], '',
         '| paramètre | valeur | unité | plage (aléa. de domaine) | type | source / note |', '|---|---|---|---|---|---|']
    for k, p in out['parametres'].items():
        pl = '—' if p['plage'] is None else '%s … %s' % (fmt(p['plage'][0]), fmt(p['plage'][1]))
        src = p['source'] + ((' — ' + p['note']) if p.get('note') else '')
        L.append('| `%s` | %s | %s | %s | %s | %s |' % (k, fmt(p['valeur']), p['unite'], pl, p['type_source'], src.replace('|', '/')))
    L += ['', '## Masses par poste (g)', '', '| poste | masse | ± |', '|---|---:|---:|']
    for k, v in mc['par_poste_g'].items():
        L.append('| %s | %.1f | %.1f |' % (k, v['masse_g'], v['incertitude_g']))
    L.append('| **total** | **%.1f** | σ MC %.1f |' % (mc['fusee']['masse_kg'] * 1e3, mc['monte_carlo']['stats']['masse_g']['ecart_type']))
    open(os.path.join(ICI, 'fusee_params.md'), 'w').write('\n'.join(L) + '\n')


if __name__ == '__main__':
    o = main()
    print('fusee_params.json :', len(o['parametres']), 'paramètres')
