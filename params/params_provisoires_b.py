#!/usr/bin/env python3
"""Jeu de paramètres de base du simulateur (params/fusee_params_provisoire.json). params/fusee_params.json le remplace
pour toutes les grandeurs qu'il définit ; les 31 restantes (capteurs, vent, sol) viennent d'ici.

Sources : masse_fusee.json du projet CAO (lecture seule, variable FUSEE_TVC_CAO), cotes des scripts de la CAO,
identifications du pendule (pendule/modele/), estimations.
Format : {"meta": {...}, "parametres": {nom: {"valeur", "unite", "source", "plage": [min, max]}}}
Repère corps : origine au PIVOT du cardan, z = axe de la fusée vers le nez (repère de la CAO, en m).
Sortie : params/fusee_params_provisoire.json
"""
import json, math, os
import numpy as np

ICI = os.path.dirname(os.path.abspath(__file__))
# chemin vers le projet CAO de la fusée (non publié)
CAO = os.path.join(os.environ.get('FUSEE_TVC_CAO', os.path.join(ICI, '..', '..', 'fusee-tvc')), 'cad', 'assemblages', 'masse_fusee.json')
d = json.load(open(CAO))

P = {}


def par(nom, valeur, unite, source, plage=None, rel=None):
    v = np.asarray(valeur, dtype=float)
    if plage is None and rel is not None:
        plage = [float(np.min(v)) * (1 - rel), float(np.max(v)) * (1 + rel)] if v.ndim == 0 else None
    P[nom] = dict(valeur=v.tolist(), unite=unite, source=source, plage=plage)


# ---------------------------------------------------------------- masses et inerties (CAO)
m = d['masse_totale_g'] / 1000
par('masse', m, 'kg', 'CAO masse_fusee.json (PETG TVC 70 %)', [m * 0.93, m * 1.07])
par('cdg', np.array(d['cdg_mm']) / 1000, 'm', 'CAO : CdG dans le repère corps (origine pivot)')
par('inertie_cdg', d['inertie_au_cdg_kg_m2'], 'kg.m2', 'CAO, au CdG, axes corps', None)
P['inertie_cdg']['incertitude_rel'] = 0.15
par('incertitude_cdg_z', 0.010, 'm', 'estimation (± sur le CdG axial : remplissage, câblage)')
par('incertitude_cdg_xy', 0.003, 'm', 'estimation (balourd latéral ±)')

# partie mobile du cardan (bloc moteur + cadre) : masses ponctuelles de la CAO + inerties propres
rows = [r for r in d['detail'] if r[0].startswith('TVC / Bloc moteur')]
mb = sum(r[1] for r in rows) / 1000
cb = sum(r[1] * np.array(r[2]) for r in rows) / sum(r[1] for r in rows) / 1000
par('masse_mobile', mb, 'kg', 'CAO : TVC / Bloc moteur (27 pièces)')
par('cdg_mobile', cb, 'm', 'CAO : CdG du bloc moteur / pivot (quasi centré : équilibré)')
par('inertie_mobile_x', 1.7e-4, 'kg.m2', 'CAO masses ponctuelles 1,43e-4 + inerties propres (moteurs, hélices) + cadre 7e-6', rel=0.3)
par('inertie_mobile_y', 1.6e-4, 'kg.m2', 'idem sans le cadre', rel=0.3)

# ---------------------------------------------------------------- propulsion (pendule + fabricant)
par('kT_haut', 1.57e-6, 'N.s2/rad2', 'pendule (modèle fidèle, KTH, même 2207 + 51466) : T = kT w^2', rel=0.15)
par('coax_poussee_bas', 0.78, '-', 'littérature coaxiaux (Leishman, Coleman) : hélice basse dans le sillage, 0,7-0,85', [0.68, 0.88])
par('kQ_haut', 1.62e-8, 'N.m.s2/rad2', 'pendule (modèle fidèle, KQ) : Q = kQ w^2', rel=0.2)
par('coax_couple_bas', 0.92, '-', 'estimation (hélice basse : moins de poussée, couple presque égal)', [0.8, 1.05])
par('sens_haut', -1.0, '-', 'hélice haute CW vue de dessus : vecteur rotation -z')
par('sens_bas', 1.0, '-', 'hélice basse CCW')
par('J_rotor', 8.6e-6, 'kg.m2', 'pendule (J_R rotor + hélice 51466)', rel=0.2)
par('kp_avance', 0.0195, 'm', 'pendule (k_p) : T = T0 (1 - v_in / (kp w))', rel=0.3)
par('tau_moteur', 0.035, 's', 'pendule (tau_m, 3S) ; 6S probablement un peu plus rapide', [0.02, 0.05])
par('retard_moteur', 0.004, 's', 'estimation (ESC DShot + mise à jour)', [0.0, 0.01])
par('kv_eff', 149.0, 'rad/s/V', '1900 KV = 199 rad/s/V à vide x 0,75 en charge -> 3310 rad/s à 22,2 V', rel=0.08)
par('z_helice_haut', 0.0496, 'm', 'CAO (le long de l\'axe de poussée, depuis le pivot)')
par('z_helice_bas', -0.0496, 'm', 'CAO')
par('rayon_helice', 0.0648, 'm', 'Gemfan 51466 : 5,1 pouces')

# modèle physique du moteur (banc du pendule, repris dans la fiche de paramètres)
par('Q0_moteur', 0.01, 'N.m', 'pendule (Q0)', [0.007, 0.013])
par('Kt_moteur', 60 / (2 * math.pi * 1900), 'N.m/A', '1/KV')
par('R_moteur_eff', 0.11, 'ohm', 'pendule (R_EFF)', [0.08, 0.13])
par('d0_rapport_cyclique', 0.037, '-', 'pendule')
par('d1_rapport_cyclique', 0.905, '-', 'pendule')
par('u_seuil_demarrage', 0.04, '-', 'pendule')
par('coax_poussee_haut', 0.98, '-', 'littérature (Coleman)', [0.93, 1.0])
par('K_obstruction', 0.96, '-', 'pendule (cage)', [0.92, 1.0])
par('A_disque', math.pi * (0.0647 ** 2 - 0.008 ** 2), 'm2', 'calcul')
par('courant_avionique', 0.6, 'A', 'estimation (ESP32, capteurs, servos au repos, VTX)')
par('vrs_leishman_k', [1.15, -1.125, -1.372, -1.718, -0.655], '-', 'Leishman : v_i/v_h = k0 + k1 x + ... + k4 x^4, x in [-2, 0]')
par('vrs_bruit', 0.25, '-', 'amplitude relative du bruit de poussée au coeur de l\'anneau tourbillonnaire (fiche de paramètres : ±20-30 %)', [0.1, 0.35])
par('vrs_bruit_tau', 0.15, 's', 'temps de corrélation du bruit de poussée (estimation)')
par('cardan_decalage', [0.0, 0.0], 'rad', 'défaut d\'alignement du cardan (jeu, montage) : tiré dans ±servo_jeu/2 par épisode')
par('servo_jeu', 0.006, 'rad', 'fiche de paramètres (jeu réducteur + rotules)')

# ---------------------------------------------------------------- batterie 6S 1300 mAh
par('n_cellules', 6.0, '-', 'Tattu 1300 mAh 6S')
par('capacite', 1.3, 'A.h', 'fiche', rel=0.05)
par('r_interne', 0.12, 'ohm', 'estimation 20 mohm/cellule', [0.08, 0.2])
par('ocv_vide', 3.5, 'V/cellule', 'OCV linéaire en SOC (simplifié)')
par('ocv_plein', 4.2, 'V/cellule', 'OCV linéaire en SOC (simplifié)')
par('ocv_soc', [0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1], '-', 'grille')
par('ocv_cellule', [3.3, 3.5, 3.6, 3.68, 3.73, 3.77, 3.81, 3.86, 3.92, 4.0, 4.08, 4.2], 'V', 'LiPo typique')
par('rendement_moteur', 0.75, '-', 'estimation moteur + ESC', [0.65, 0.85])

# ---------------------------------------------------------------- servos STS3032 + cardan
par('cardan_course_cmd', math.radians(15.0), 'rad', 'contexte : ±15° en commande')
par('cardan_butee', math.radians(19.0), 'rad', 'contexte : butée mécanique 19°')
par('servo_tau', 0.03, 's', 'estimation (pendule : servo bus ~ 1er ordre 25-35 ms)', [0.02, 0.05])
par('servo_vitesse_max', math.radians(60) / 0.12, 'rad/s', 'STS3032 ~0,12 s/60° à 6-7,4 V (fiche, estimation)', [6.0, 10.0])
par('servo_kv', 200.0, '1/s', 'boucle de vitesse interne (modèle)')
par('servo_acc_max', 1200.0, 'rad/s2', 'couple utile ~0,2 N.m / inertie mobile 1,7e-4', [600.0, 1800.0])
par('servo_retard', 0.020, 's', 'pendule : 23 ms commande -> tête (bus série)', [0.010, 0.035])
par('servo_quantum', math.radians(360 / 4096), 'rad', 'STS3032 : codeur 12 bits')

# ---------------------------------------------------------------- aérodynamique (CAO : enveloppe)
# tronçons [z_bas, z_haut, diamètre] (m) : jupe + cage Ø164,4 ; cône d'entrée ; tube Ø65,4 ; nez
par('troncons', [[-0.088, 0.100, 0.1644], [0.100, 0.130, 0.115], [0.130, 0.400, 0.0654], [0.400, 0.470, 0.040]],
    'm', 'CAO (Z_JUPE, Z_CAGE_HAUT, Z_NEZ, R_OUT) ; cône et nez simplifiés')
par('cd_transverse', 1.2, '-', 'cylindre en écoulement transverse (Hoerner), Re ~ 1e5', [0.8, 1.3])
par('cd_axial', 0.9, '-', 'corps ouvert (cage d\'admission) : estimation, réf. A_ref (montée)', [0.6, 1.4])
par('cd_axial_descente', 1.1, '-', 'params/aero.json : descente culot en avant', [0.7, 1.5])
par('A_ref', math.pi * 0.1652 ** 2 / 4, 'm2', 'Ø164 (A_ref de Barrowman)')
# composantes de Barrowman hors ailerons [C_Na (réf. A_ref, 1/rad), z (m)] ; params/aero.json si présent
_ae = os.path.join(ICI, 'aero.json')
if os.path.exists(_ae):
    _b = json.load(open(_ae))['barrowman']
    _m = [[c[1], c[2]] for c in _b['montee_nez_en_avant']['composantes'] if 'aileron' not in c[0]]
    _d = [[c[1], c[2]] for c in _b['descente_culot_en_avant']['composantes'] if 'aileron' not in c[0]]
    _src = 'params/aero.json (Barrowman)'
else:
    _m, _d, _src = [[0.313, 0.425], [1.687, 0.128], [0.0, 0.0]], [[2.0, -0.088], [-1.687, 0.128], [-0.313, 0.42]], 'Barrowman (fiche de paramètres)'
_m = (_m + [[0.0, 0.0]] * 3)[:3]
par('barrowman_montee', _m, '[1/rad, m]', _src + ' : nez, transition (montée, nez en avant)')
par('barrowman_descente', _d, '[1/rad, m]', _src + ' : culot, rétreint, nez (descente, culot en avant ; hors domaine, ±60 %)')
par('barrowman_echelle', 1.0, '-', 'facteur sur les composantes de Barrowman (randomisation)', [0.4, 1.6])
par('aileron_n', 3.0, '-', 'CAO : 3 ailerons')
par('aileron_angles', [math.radians(a) for a in (80.0, 200.0, 320.0)], 'rad', 'CAO A_AILERONS')
par('aileron_aire', 0.5 * (0.062 + 0.026) * 0.065, 'm2', 'CAO : emplanture 62, saumon 26, envergure 65 (r 85 -> 150)')
par('aileron_centre', [0.112, -0.060], 'm', 'CAO : [rayon, z] du centre de surface (approx.)')
par('aileron_cna', 1.037, '1/rad', 'Barrowman, 3 ailerons + interférence, réf. A_ref (fiche de paramètres)', [0.78, 1.3])
par('c_ram', 0.026, 's/m', 'traînée de quantité de mouvement des hélices = 1/(2 v_i), v_i ~ 19 m/s', [0.01, 0.04])
par('z_ram', 0.05, 'm', 'point d\'application (entrée d\'air, cage) — estimation', [0.0, 0.10])
par('rho_air', 1.225, 'kg/m3', 'ISA niveau de la mer', [1.10, 1.25])

# ---------------------------------------------------------------- sol (pieds des ailerons, anneau de la jupe, nez)
par('pied_rayon', 0.150, 'm', 'CAO aileron R_saumon')
par('pied_z', -0.106, 'm', 'CAO aileron Z_sol (masse_fusee.py utilise -0,104)')
par('jupe_rayon', 0.0826, 'm', 'CAO R_coque')
par('jupe_z', -0.088, 'm', 'CAO Z_JUPE')
par('nez_z', 0.470, 'm', 'CAO Z_NEZ + L_NEZ (tube haut)')
par('sol_k', 1.0e4, 'N/m', 'raideur par point (patin PETG sur sol dur, ~1 mm sous charge statique)', [5e3, 2e4])
par('sol_c', 60.0, 'N.s/m', 'amortissement par point (zeta ~ 0,5)', [30.0, 100.0])
par('sol_mu', 0.6, '-', 'frottement PETG / béton-herbe', [0.3, 0.9])
par('sol_eps', 0.08, 'm/s', 'régularisation du frottement de Coulomb (stabilité RK4 à 500 Hz : lacet au sol)')

# ---------------------------------------------------------------- capteurs (fiches ; écarts-types par échantillon)
par('bruit_gyro', 0.004, 'rad/s', 'ICM-42688-P ~2,8 mdps/rtHz x rt(100 Hz) + vibrations', [0.002, 0.02])
par('biais_gyro', 0.005, 'rad/s', 'résiduel après calibration')
par('bruit_acc', 0.05, 'm/s2', 'ICM-42688 + vibrations moteur', [0.02, 0.3])
par('biais_acc', 0.1, 'm/s2', 'résiduel')
par('bruit_attitude', math.radians(0.5), 'rad', 'BNO085 vecteur de rotation (fusion)')
par('bruit_baro', 0.05, 'm', 'BMP390 (suréchantillonnage x8)', [0.02, 0.2])
par('derive_baro', 0.5, 'm', 'écart-type de la dérive lente (météo, souffle des hélices)')
par('bruit_gps_h', 0.5, 'm', 'u-blox M10 (CEP ~1,5 m ; bruit court terme)', [0.3, 1.5])
par('bruit_gps_v', 1.0, 'm', 'u-blox M10', [0.5, 2.0])
par('bruit_gps_vit', 0.05, 'm/s', 'u-blox M10', [0.03, 0.2])
par('retard_gps', 0.10, 's', 'u-blox M10 à 10 Hz', [0.05, 0.2])
par('periode_gps', 0.10, 's', '10 Hz')
par('portee_telemetre', 8.0, 'm', 'MicoAir MTF-01 (télémètre ToF 8 m)')
par('bruit_telemetre', 0.02, 'm', 'MTF-01 (~2 %)')
par('bruit_flux', 0.05, 'm/s', 'flux optique MTF-01 converti en vitesse (estimation)')
par('retard_flux', 0.02, 's', 'estimation')

# ---------------------------------------------------------------- environnement
par('gravite', 9.80665, 'm/s2', 'standard')
par('vent_sigma', 1.0, 'm/s', 'turbulence Dryden basse altitude, vent faible (MIL-F-8785C) ; varié en analyse', [0.0, 3.0])
par('vent_L', 30.0, 'm', 'échelle de turbulence près du sol (h ~ 10 m)', [10.0, 60.0])

meta = dict(version='base (21/11/2026)',
            note='Jeu complémentaire (capteurs, vent, sol) : params/fusee_params.json prime pour les grandeurs qu\'il définit. Repère corps : origine pivot du cardan, z vers le nez.',
            source_cao='projet CAO : cad/assemblages/masse_fusee.json', poussee_6S_estimee_g=d.get('poussee_6S_estimee_g'))
json.dump(dict(meta=meta, parametres=P), open(os.path.join(ICI, 'fusee_params_provisoire.json'), 'w'), indent=1, ensure_ascii=False)
print('écrit', len(P), 'paramètres')
