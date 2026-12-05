# -*- coding: utf-8 -*-
"""Aérodynamique de la fusée TVC : traînées, force normale, centre de poussée (Barrowman) dans les DEUX sens
d'écoulement (montée nez en avant / descente queue en avant), amortissement en tangage, traînée de quantité de
mouvement des hélices, et comparaison des moments aéro au moment de commande TVC.

Entrées : params/profil_ext.json (r(z) des coques et envergure des ailerons, extraire_profil.py), masses_cad.json,
propulsion.json. Sortie : params/aero.json.   Usage : python3 params/aero.py
Hypothèses : Barrowman (1967) — petits α, écoulement attaché, corps élancé ; valable pour la montée nez en avant.
Queue en avant (descente debout) : le culot ouvert Ø164 est traité comme un « nez » plat (C_Nα = 2), hors du domaine
de Barrowman -> ordre de grandeur. Écoulement interne (admission/jet) ignoré dans Barrowman, compté à part
(traînée de quantité de mouvement)."""
import json, math, os
import numpy as np

ICI = os.path.dirname(os.path.abspath(__file__))
RHO = 1.225
G0 = 9.80665
Z_JUPE = -0.088   # bas de la jupe (CAO, Z_JUPE)

# ailerons (pieces_fuselage.py, aileron()) : z = -valeur ; 3 ailerons à 80/200/320°, profil HT13
AIL = dict(N=3, r_racine=0.0826, r_saumon=0.150, z_ba_racine=-0.018, z_bf_racine=-0.080, z_ba_saumon=-0.070, z_bf_saumon=-0.096,
           e_racine=0.005)


def profil():
    d = json.load(open(os.path.join(ICI, 'profil_ext.json')))
    P = np.array(d['profil'], float)
    z = P[:, 0] * 1e-3; r = P[:, 1] * 1e-3; plein = P[:, 2]
    m = r > 0
    return z[m], r[m], plein[m]


def geometrie(z, r):
    """Tronçons repérés sur r(z) : bas (Ø maxi, jupe + cage), transition (cône d'admission), tube Ø65, nez."""
    r_bas = float(np.median(r[(z > -0.07) & (z < 0.08)]))          # 82,6 mm (la console du MTF-01 dépasse à z ≈ −80 : ignorée)
    r_tube = float(np.median(r[(z > 0.20) & (z < 0.33)]))
    z_tr_bas = float(z[(r > 0.97 * r_bas) & (z < 0.2)].max())
    z_tr_haut = float(z[(r < 1.02 * r_tube) & (z > 0.1)].min())
    z_nez0 = float(z[(z > 0.3) & (r >= 0.995 * r_tube)].max())
    z_pointe = float(z.max()) + 0.004                                # dernière tranche non vide + pas d'échantillonnage
    z_bas = Z_JUPE
    return dict(r_bas=r_bas, r_tube=r_tube, z_bas=z_bas, z_transition_bas=z_tr_bas, z_transition_haut=z_tr_haut,
                z_nez_base=z_nez0, z_nez_pointe=z_pointe, L_nez=z_pointe - z_nez0, L_totale=z_pointe - z_bas)


def barrowman(g, sens=+1, z_cg=0.14):
    """Liste de composantes (nom, C_Nα [1/rad], z_cp [m]) pour un écoulement venant du nez (sens=+1) ou du culot (−1).
    Référence : d_ref = Ø bas (164 mm)."""
    dref = 2 * g['r_bas']; Aref = math.pi * dref ** 2 / 4
    comp = []
    d1, d2 = 2 * g['r_tube'], 2 * g['r_bas']
    Lt = g['z_transition_haut'] - g['z_transition_bas']
    # fin : formule de Barrowman (Barrowman & Barrowman 1966 ; OpenRocket tech. doc. § 3.2.2)
    a = AIL; s = a['r_saumon'] - a['r_racine']; cr = a['z_ba_racine'] - a['z_bf_racine']; ct = a['z_ba_saumon'] - a['z_bf_saumon']
    cr, ct = abs(cr), abs(ct)
    mid_r = (a['z_ba_racine'] + a['z_bf_racine']) / 2; mid_t = (a['z_ba_saumon'] + a['z_bf_saumon']) / 2
    lm = math.hypot(s, mid_t - mid_r)
    cna_f = 4 * a['N'] * (s / dref) ** 2 / (1 + math.sqrt(1 + (2 * lm / (cr + ct)) ** 2))
    K = 1 + g['r_bas'] / (s + g['r_bas'])
    if sens > 0:   # nez en avant : x vers −z
        Ln = g['L_nez']
        comp.append(('nez (ogive Ø65)', 2 * (d1 / dref) ** 2, g['z_nez_pointe'] - 0.466 * Ln))
        q = d1 / d2
        xcp = Lt / 3 * (1 + (1 - q) / (1 - q * q))
        comp.append(('transition Ø65->Ø164', 2 * ((d2 / dref) ** 2 - (d1 / dref) ** 2), g['z_transition_haut'] - xcp))
        xr = a['z_ba_racine'] - a['z_ba_saumon']           # flèche du BA (positive vers l'aval)
        xf = xr * (cr + 2 * ct) / (3 * (cr + ct)) + (cr + ct - cr * ct / (cr + ct)) / 6
        comp.append(('3 ailerons', K * cna_f, a['z_ba_racine'] - xf))
    else:          # culot en avant (descente debout) : x vers +z
        comp.append(('culot ouvert Ø164 (« nez » plat)', 2.0, g['z_bas']))
        q = d2 / d1
        xcp = Lt / 3 * (1 + (1 - q) / (1 - q * q))
        comp.append(('rétreint Ø164->Ø65', -2 * ((d2 / dref) ** 2 - (d1 / dref) ** 2), g['z_transition_bas'] + xcp))
        comp.append(('nez (rétreint Ø65->0)', -2 * (d1 / dref) ** 2, g['z_nez_base'] + 0.5 * g['L_nez']))
        xr = a['z_bf_saumon'] - a['z_bf_racine']           # BA = bord bas ; flèche (négative : saumon en amont)
        xr = -(a['z_bf_racine'] - a['z_bf_saumon'])
        xf = xr * (cr + 2 * ct) / (3 * (cr + ct)) + (cr + ct - cr * ct / (cr + ct)) / 6
        comp.append(('3 ailerons', K * cna_f, a['z_bf_racine'] + xf))
    return comp, dref, Aref, dict(s=s, cr=cr, ct=ct, lm=lm, cna_ailerons_seuls=cna_f, K_interference=K)


def main():
    z, r, plein = profil()
    g = geometrie(z, r)
    mc = json.load(open(os.path.join(ICI, 'masses_cad.json'))); pr = json.load(open(os.path.join(ICI, 'propulsion.json')))
    z_cg = mc['fusee']['cdg_m'][2]; m = mc['fusee']['masse_kg']; Iyy = mc['fusee']['inertie_au_cdg_kg_m2'][1][1]
    out = {'geometrie': g, 'z_cg_m': z_cg}
    # surfaces
    dz = np.gradient(z)
    A_lat_brut = float(np.sum(2 * r * dz)); A_lat_plein = float(np.sum(2 * r * plein * dz))
    z_lat = float(np.sum(2 * r * dz * z) / A_lat_brut)
    s = AIL['r_saumon'] - AIL['r_racine']; cr = abs(AIL['z_ba_racine'] - AIL['z_bf_racine']); ct = abs(AIL['z_ba_saumon'] - AIL['z_bf_saumon'])
    A_ail = (cr + ct) / 2 * s
    out['surfaces'] = {'A_laterale_enveloppe_m2': round(A_lat_brut, 5), 'A_laterale_matiere_m2': round(A_lat_plein, 5),
                       'z_centre_A_laterale_m': round(z_lat, 4), 'A_un_aileron_m2': round(A_ail, 5),
                       'fraction_pleine_bas_moyenne': round(float(np.mean(plein[z < g['z_transition_bas']])), 3),
                       'A_frontale_m2': round(math.pi * g['r_bas'] ** 2, 5)}
    res = {}
    for sens, nom in ((+1, 'montee_nez_en_avant'), (-1, 'descente_culot_en_avant')):
        comp, dref, Aref, fin = barrowman(g, sens, z_cg)
        cna = sum(c[1] for c in comp)
        mom = sum(c[1] * (c[2] - z_cg) for c in comp)            # Σ C_Nα (z_i − z_cg) [m]
        zcp = sum(c[1] * c[2] for c in comp) / cna if abs(cna) > 1e-9 else float('nan')
        # stable si le moment rappelle : la force normale (dans le sens du vent latéral) agit en aval du CdG
        # nez en avant : aval = z plus petit -> stable si z_cp < z_cg ; culot en avant : aval = z plus grand -> stable si z_cp > z_cg
        marge = (z_cg - zcp) / dref if sens > 0 else (zcp - z_cg) / dref
        stable = (mom < 0) if sens > 0 else (mom > 0)
        damp = sum(abs(c[1]) * (c[2] - z_cg) ** 2 for c in comp)   # Σ |C_Nα| Δz² [m²]
        res[nom] = {'composantes': [[c[0], round(c[1], 3), round(c[2], 4)] for c in comp], 'C_N_alpha_total_par_rad': round(cna, 3),
                    'z_cp_m': round(zcp, 4), 'marge_statique_calibres': round(marge, 2), 'statiquement_stable': bool(stable),
                    'C_m_alpha_ref_dref_par_rad': round(-sens * mom / dref, 3), 'somme_CNa_dz_m': round(mom, 4),
                    'somme_CNa_dz2_m2': round(damp, 5)}
        out['ailerons_barrowman'] = fin
    out['barrowman'] = res
    out['reference'] = {'d_ref_m': round(dref, 4), 'A_ref_m2': round(Aref, 5)}
    # traînées
    out['trainee'] = {
        'axiale_CD_ref_Aref': {'montee': 0.9, 'descente_culot': 1.1, 'plage': [0.6, 1.4],
                               'source': 'estimation : corps court L/d ≈ %.1f, culot ouvert Ø164, coques ajourées ~%d %% (traînée de culot + '
                                         'de frottement + interne ; Hoerner, Fluid-Dynamic Drag ch. 3 et 13)' % (g['L_totale'] / dref, round(100 * (1 - out['surfaces']['fraction_pleine_bas_moyenne'])))},
        'transverse_Cd_cylindre': {'valeur': 1.0, 'plage': [0.7, 1.2], 'surface': 'A_laterale_enveloppe',
                                   'note': 'cylindre en écoulement transversal Re ~ 1e5 (Cd 1,0-1,2) ; partie basse ajourée et pleine d\'hélices/moteurs -> 0,7-1,0',
                                   'z_application_m': round(z_lat, 4)},
        'ailerons_CD0': 0.02,
        'quantite_de_mouvement': pr['trainee_quantite_mouvement']}
    # amortissement en tangage
    V = np.array([0.0, 5.0, 10.0, 20.0])
    c_aero = 0.5 * RHO * Aref * res['montee_nez_en_avant']['somme_CNa_dz2_m2'] * V
    kmd = pr['trainee_quantite_mouvement']['k_md_vol_N_s_m']; z_rot = 0.05
    c_md = kmd * (z_rot - z_cg) ** 2
    # amortissement visqueux transverse (rotation pure, V = 0) : M = −½ρ Cd ∫ 2r (z − z_cg)³ |ω| ω dz
    k_rot = 0.5 * RHO * 1.0 * float(np.sum(2 * r * np.abs(z - z_cg) ** 3 * dz))
    out['amortissement_tangage'] = {
        'V_m_s': V.tolist(), 'c_barrowman_Nms_rad': [round(float(x), 5) for x in c_aero],
        'c_quantite_mouvement_Nms_rad': round(c_md, 5), 'k_rotation_quadratique_Nms2_rad2': round(k_rot, 6),
        'modele': 'M_q = −(½ρ V A_ref Σ|C_Nα,i|(z_i − z_cg)² + k_md (z_rot − z_cg)²) q − k_rot |q| q',
        'temps_caracteristique_a_10m_s_s': round(Iyy / (float(c_aero[2]) + c_md), 1)}
    # comparaison des moments
    T_vol = m * G0
    pts = pr['points_de_fonctionnement']['points']
    T_max = pts['nominale (SoC 50 %)']['T_max_N']
    l = z_cg
    M_tvc_vol = T_vol * l * math.sin(math.radians(15))
    M_tvc_max = T_max * l * math.sin(math.radians(15))
    lignes = []
    for Vv in (5.0, 10.0, 15.0, 20.0):
        q = 0.5 * RHO * Vv ** 2
        for alpha_deg in (5.0, 10.0, 20.0):
            a_ = math.radians(alpha_deg)
            M_up = q * Aref * res['montee_nez_en_avant']['somme_CNa_dz_m'] * a_
            M_dn = q * Aref * res['descente_culot_en_avant']['somme_CNa_dz_m'] * a_
            lignes.append({'V': Vv, 'alpha_deg': alpha_deg, 'M_montee_Nm': round(M_up, 3), 'M_descente_Nm': round(M_dn, 3),
                           'ratio_descente_sur_TVC_vol': round(abs(M_dn) / M_tvc_vol, 2)})
    # vent latéral pur (vol stationnaire dans un vent de V) : traînée transverse + quantité de mouvement
    vent = []
    for Vv in (2.0, 5.0, 10.0, 15.0):
        F_c = 0.5 * RHO * Vv ** 2 * 1.0 * A_lat_brut
        F_md = kmd * Vv
        M = F_c * (z_lat - z_cg) + F_md * (z_rot - z_cg)
        vent.append({'V_vent': Vv, 'F_transverse_N': round(F_c, 2), 'F_quantite_mvt_N': round(F_md, 2), 'M_au_cdg_Nm': round(M, 3),
                     'ratio_M_sur_TVC_vol': round(abs(M) / M_tvc_vol, 2), 'inclinaison_equilibre_deg': round(math.degrees(math.atan((F_c + F_md) / T_vol)), 1)})
    out['comparaison_moments'] = {'bras_de_levier_TVC_m': round(l, 4), 'M_TVC_15deg_vol_stationnaire_Nm': round(M_tvc_vol, 3),
                                  'M_TVC_15deg_poussee_max_Nm': round(M_tvc_max, 3),
                                  'incidence': lignes, 'vent_lateral': vent}
    json.dump(out, open(os.path.join(ICI, 'aero.json'), 'w'), indent=1, ensure_ascii=False)
    return out


if __name__ == '__main__':
    o = main()
    print(json.dumps({k: o[k] for k in ('geometrie', 'surfaces', 'barrowman', 'amortissement_tangage')}, indent=1, ensure_ascii=False))
    print(json.dumps(o['comparaison_moments'], ensure_ascii=False)[:3000])
