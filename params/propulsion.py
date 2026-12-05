# -*- coding: utf-8 -*-
"""Propulsion de la fusée : 2 x EMAX ECO II 2207 1900KV + Gemfan 51466, coaxiaux contrarotatifs, LiPo 6S 1300 mAh.

Modèle physique du moteur identifié au banc du pendule (données dans donnees/, scripts dans pendule/identification/poussee/ ; 213 paliers
21/10, validé 24/10 et 28/10, recalé sur le pendule le 14/11) :
    J_r dΩ/dt = (K_t/R) d(u) V − Q_0 − (K_t K_e/R) Ω − k_Q Ω²,   T = k_T Ω²,   d(u) = d_0 + d_1 u  (0 sous ~4 %)
    I_moteur = (d V − K_e Ω)/R,  I_batterie ≈ d · I_moteur (conservation de puissance dans l'ESC)
extrapolé de 12 V (banc) à 6S (22,2 V) et vérifié contre la fiche EMAX (2020 g à pleine charge 6S, 40,6 A).
Coaxial : facteurs κ (hélice basse dans le sillage contracté de la haute), modèle de tranche + « avance » du pendule.
Batterie : OCV(SoC) LiPo par élément + résistance série.
Sortie : params/propulsion.json. Usage : python3 params/propulsion.py
"""
import json, math, os
import numpy as np

ICI = os.path.dirname(os.path.abspath(__file__))
RHO_AIR, G0 = 1.225, 9.80665

# ---------------------------------------------------------------- moteur + hélice isolés (banc du pendule)
M = dict(kT=1.57e-6,        # N/(rad/s)²            banc 21/10 (jauge + eRPM)
         kQ=1.62e-8,        # N·m/(rad/s)²          banc (courant ESC) ±20 %
         Q0=0.010,          # N·m                   pertes à tout régime
         Kt=60 / (2 * math.pi * 1900),   # N·m/A = 1/KV (5,03e-3)
         R=0.11,            # Ω effectif (moteur 59 mΩ fiche + ESC + fils), banc via τ
         d0=0.037, d1=0.905, u_seuil=0.04,
         Jr_eff=8.6e-6,     # kg·m² effectif qui reproduit τ ≈ 34 ms au banc (inclut le filtrage de l'ESC)
         kp=0.0195,         # m/rad : pas effectif (123 mm/tr) — avance de l'hélice, pendule (fit 14/11)
         R_helice=0.0647,   # m (5,1")
         R_moyeu=0.008)
A_DISQUE = math.pi * (M['R_helice'] ** 2 - M['R_moyeu'] ** 2)

# ---------------------------------------------------------------- batterie Tattu R-Line V4 1300 mAh 6S 130C
SOC = np.array([0.0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00])
OCV_CELL = np.array([3.30, 3.50, 3.60, 3.68, 3.73, 3.77, 3.81, 3.86, 3.92, 4.00, 4.08, 4.20])   # V, courbe LiPo typique (repos)
BAT = dict(n_cell=6, C_Ah=1.30, R_cell=0.0055,   # Ω/élément : 4-8 mΩ relevés (neuf) -> 5,5 nominal
           R_fils=0.006,                         # Ω : XT60 x2 + 12 AWG ~25 cm + soudures
           masse_kg=0.200)
BAT['R_pack'] = BAT['n_cell'] * BAT['R_cell'] + BAT['R_fils']


def ocv(soc):
    return BAT['n_cell'] * float(np.interp(soc, SOC, OCV_CELL))


def d_of_u(u):
    return 0.0 if u < M['u_seuil'] else M['d0'] + M['d1'] * u


def regime(u, V, m=M):
    """Régime établi d'un moteur (hélice isolée) : Ω (rad/s), T (N), Q aéro (N·m), I moteur, I batterie (A)."""
    d = d_of_u(u)
    a = m['Kt'] / m['R'] * d * V - m['Q0']
    if a <= 0:
        return dict(Omega=0.0, T=0.0, Q=0.0, I_m=0.0, I_bat=0.0)
    b = m['Kt'] ** 2 / m['R']; c = m['kQ']
    Om = (-b + math.sqrt(b * b + 4 * c * a)) / (2 * c)
    Im = (d * V - m['Kt'] * Om) / m['R']
    return dict(Omega=Om, T=m['kT'] * Om ** 2, Q=m['kQ'] * Om ** 2, I_m=Im, I_bat=d * Im)


def tau_lineaire(Om, J, m=M):
    """Constante de temps du régime linéarisée autour de Ω : τ = J / (K_t²/R + 2 k_Q Ω)."""
    return J / (m['Kt'] ** 2 / m['R'] + 2 * m['kQ'] * Om)


# ---------------------------------------------------------------- coaxial
def coax_facteurs(kp=M['kp']):
    """Hélice basse dans le sillage contracté de la haute (h/D = 99/129 = 0,77 : contraction ~ achevée, Leishman § 2.x).
    Théorie de Froude : vitesse induite au disque v = sqrt(T/2ρA) ; sillage lointain 2v sur ~A/2 (r < R/√2).
    Charge radiale dT ∝ r² dr (corde ~ constante) -> 35 % de la poussée statique sur r < R/√2, couple ∝ r³ -> 25 %.
    Sur cette partie, l'hélice basse « avance » à V = 2 v_haut : facteur (1 − V/(k_p Ω)) (modèle validé du pendule).
    v/(k_p Ω) = sqrt(k_T/(2 ρ A))/k_p est indépendant du régime -> κ constant."""
    x = math.sqrt(M['kT'] / (2 * RHO_AIR * A_DISQUE)) / kp          # v_induite/(k_p Ω) pour l'hélice haute
    kap_u = 0.98                                                     # haute : faible effet de la basse à h/D 0,77
    V_sur = 2 * x * math.sqrt(kap_u)
    fT_in, fQ_in = (1 / math.sqrt(2)) ** 3, (1 / math.sqrt(2)) ** 4
    kap_l = (1 - fT_in) + fT_in * max(0.0, 1 - V_sur)
    # couple : la traînée de profil reste, seule la part induite baisse (β ≈ 0,5) ; le tourbillon de l'hélice haute,
    # contrarotatif, augmente l'incidence de la basse (récupération du swirl) -> on retient κ_Q,bas ≈ 0,95 (0,85-1,05)
    kapQ_l_froude = (1 - fQ_in) + fQ_in * (1 - 0.5 * V_sur)
    return dict(x_v_sur_kpOmega=x, kappa_T_haut=kap_u, kappa_T_bas=kap_l, kappa_Q_haut=1.0,
                kappa_Q_bas_froude=kapQ_l_froude, kappa_Q_bas=0.95)


K_OBSTR = 0.96   # moyeu, moteur bas, cadre, longerons dans le flux (masse_poussee.py ; banc : cage −1 à −3,6 %)


def point_vol(m_kg, V, cx, rapport_bas_haut=None):
    """Régimes pour porter m_kg avec couple de lacet nul : T_h + T_b = m g ; Q_h = Q_b (κ_Q)."""
    kTu, kTl = M['kT'] * cx['kappa_T_haut'] * K_OBSTR, M['kT'] * cx['kappa_T_bas'] * K_OBSTR
    r = math.sqrt(cx['kappa_Q_haut'] / cx['kappa_Q_bas']) if rapport_bas_haut is None else rapport_bas_haut   # Ω_b/Ω_h
    Ou = math.sqrt(m_kg * G0 / (kTu + kTl * r * r)); Ol = r * Ou
    return Ou, Ol, kTu * Ou ** 2, kTl * Ol ** 2


def u_pour_omega(Om, V, Q_kappa=1.0):
    """Gaz u tel que le régime établi soit Ω (couple aéro κ_Q k_Q Ω²)."""
    d = (M['R'] / M['Kt'] * (M['Q0'] + Q_kappa * M['kQ'] * Om ** 2) + M['Kt'] * Om) / V
    return (d - M['d0']) / M['d1'], d


def main():
    out = {'moteur_helice_isole': {k: v for k, v in M.items()}, 'A_disque_m2': A_DISQUE}
    # 1) validation contre la fiche EMAX : 2020 g, 40,6 A max en 6S (hélice 5x4,6 ; la 51466 est proche : 5,1" pas 4,66")
    fiche = {}
    for V in (22.2, 24.0, 25.2):
        r = regime(1.0, V)
        fiche['%.1f V' % V] = {'T_g': round(r['T'] / G0 * 1e3), 'I_bat_A': round(r['I_bat'], 1), 'rpm': round(r['Omega'] * 60 / 2 / math.pi)}
    out['verif_fiche_EMAX'] = {'modele_plein_gaz': fiche, 'fiche': '2020 g, 40,6 A, 1023 W (6S, 5x4,6)',
                               'conclusion': 'à 24-25 V le modèle du banc (12 V) extrapolé donne 1,9-2,1 kg et 40-45 A : cohérent avec la fiche à ±7 %'}
    # 2) coaxial
    cx = coax_facteurs()
    out['coaxial'] = dict(cx, K_obstruction=K_OBSTR, h_sur_D=0.099 / 0.1294,
                          incertitudes={'kappa_T_bas': [0.65, 0.85], 'kappa_T_haut': [0.93, 1.0], 'kappa_Q_bas': [0.85, 1.05],
                                        'K_obstruction': [0.92, 1.0]},
                          litterature='Harrington 1951 (NACA TN-2318), Coleman 1997 (NASA TP-3675), Leishman & Ananthan 2008 (J. AHS 53(4)) : '
                                      'hélice basse 0,7-0,85 de la poussée isolée à régime égal, pertes totales 15-20 %% vs 2 rotors isolés ; '
                                      'petits rotors coaxiaux (Bohorquez 2007, Brazinskas 2016, Simões 2015) : même ordre ; ici modèle de tranche '
                                      'Froude + avance du pendule -> κ_bas = %.2f ; à mesurer au banc coaxial' % cx['kappa_T_bas'])
    # 3) batterie
    out['batterie'] = dict(BAT, SoC=SOC.tolist(), OCV_element_V=OCV_CELL.tolist(),
                           modele='V_bus = OCV(SoC) − R_pack · I_total ; dSoC/dt = −I_total/(3600 C) ; (option : branche RC τ ≈ 10-30 s pour la remontée)',
                           incertitudes={'R_pack_ohm': [0.025, 0.065], 'C_Ah_utile': [1.10, 1.30]},
                           source='fiche Tattu (200 g, 130C) ; R : 4-8 mΩ/élément relevés (neuf) + connectique ; OCV : courbe LiPo typique')
    # 4) points de fonctionnement : masse de la fiche masses
    mc = json.load(open(os.path.join(ICI, 'masses_cad.json')))
    m = mc['fusee']['masse_kg']
    pts = {}
    for nom, soc in (('pleine (SoC 100 %)', 1.0), ('nominale (SoC 50 %)', 0.5), ('basse (SoC 20 %)', 0.2)):
        E = ocv(soc)
        V = E
        for _ in range(30):   # point fixe : V bus dépend du courant
            Ou, Ol, Tu, Tl = point_vol(m, V, cx)
            uu, du = u_pour_omega(Ou, V, cx['kappa_Q_haut']); ul, dl = u_pour_omega(Ol, V, cx['kappa_Q_bas'])
            Iu = (du * V - M['Kt'] * Ou) / M['R']; Il = (dl * V - M['Kt'] * Ol) / M['R']
            Ib = du * Iu + dl * Il + 0.6       # + 0,6 A avionique, servos au repos (BEC)
            V = E - BAT['R_pack'] * Ib
        # plein gaz (deux moteurs à u = 1)
        Vf = E
        for _ in range(30):
            ru, rl = regime(1.0, Vf), regime(1.0, Vf)
            # couple aéro de la basse plus faible -> elle tourne un peu plus vite : approx au 1er ordre ignorée (κ_Q ~ 1)
            Ibf = ru['I_bat'] + rl['I_bat'] + 0.6
            Vf = E - BAT['R_pack'] * Ibf
        Tmax = (cx['kappa_T_haut'] + cx['kappa_T_bas']) * K_OBSTR * ru['T']
        pts[nom] = {'OCV_V': round(E, 2), 'V_bus_vol_stationnaire_V': round(V, 2), 'u_haut': round(uu, 3), 'u_bas': round(ul, 3),
                    'rpm_haut': round(Ou * 60 / 2 / math.pi), 'rpm_bas': round(Ol * 60 / 2 / math.pi),
                    'T_haut_N': round(Tu, 2), 'T_bas_N': round(Tl, 2), 'I_batterie_A': round(Ib, 1),
                    'P_elec_W': round(V * Ib), 'V_bus_plein_gaz_V': round(Vf, 2), 'I_plein_gaz_A': round(Ibf, 1),
                    'T_max_N': round(Tmax, 2), 'T_max_sur_poids': round(Tmax / (m * G0), 2),
                    'tau_regime_CAO_ms': round(1e3 * tau_lineaire(Ou, mc['rotors']['J_total_un_rotor_kg_m2']), 1),
                    'tau_regime_Jeff_ms': round(1e3 * tau_lineaire(Ou, M['Jr_eff']), 1)}
    out['points_de_fonctionnement'] = {'masse_kg': m, 'points': pts}
    p50 = pts['nominale (SoC 50 %)']
    out['autonomie_vol_stationnaire_s'] = round(0.8 * BAT['C_Ah'] * 3600 / p50['I_batterie_A'])
    # 5) lacet : autorité par différence de régime (poussée totale constante)
    Ou, Ol, Tu, Tl = point_vol(m, p50['V_bus_vol_stationnaire_V'], cx)
    Qh = M['kQ'] * Ou ** 2
    dN = 2 * Qh * 2 * 0.10      # ±10 % de régime en sens opposés : ΔQ ≈ 2·Q·2·ε (au 1er ordre, 2 moteurs)
    out['lacet'] = {'Q_aero_un_rotor_vol_Nm': round(Qh, 4),
                    'couple_lacet_pour_pm10pct_regime_Nm': round(dN, 4),
                    'dN_d_epsilon_Nm': round(4 * Qh, 4),
                    'note': 'N_z = Q_bas − Q_haut (+ J_r dΩ_bas/dt − J_r dΩ_haut/dt, réaction) ; ε = ΔΩ/Ω antisymétrique ; '
                            'poussée change au 2e ordre si κ égaux. Rapport de trim Ω_bas/Ω_haut = sqrt(κ_Q,haut/κ_Q,bas) = %.3f' %
                            math.sqrt(cx['kappa_Q_haut'] / cx['kappa_Q_bas'])}
    # 6) avance / descente
    vh = math.sqrt(m * G0 / (2 * RHO_AIR * A_DISQUE))
    out['ecoulement_axial'] = {
        'montee_ou_vent_entrant': 'T = T_ss · max(0, 1 − V_in/(k_p Ω)), V_in = vitesse de l\'air entrant par l\'admission (le long de +z_corps vers −z), '
                                  'k_p = 0,0195 m/rad (validé au pendule jusqu\'à ~3 m/s ; au-delà extrapolé)',
        'v_h_m_s': round(vh, 1),
        'v_h_note': 'vitesse induite idéale du système coaxial (disque unique A, poussée = poids) : charge du disque %.0f N/m² (très élevée)' % (m * G0 / A_DISQUE),
        'descente': 'ÉTAT D\'ANNEAU TOURBILLONNAIRE (VRS) pour une descente axiale de ~0,3 à ~1,5 v_h, soit %.0f à %.0f m/s : '
                    'poussée moyenne incertaine et fluctuante (±20-30 %%), perte d\'efficacité de commande ; au-delà de ~2 v_h, frein à hélice '
                    '(windmill brake). Modèle conseillé : vitesse induite empirique de Leishman (Principles of Helicopter Aerodynamics, 2e éd., '
                    'éq. 2.135 : v_i/v_h = κ + k1 x + k2 x² + k3 x³ + k4 x⁴, x = V_c/v_h ∈ [−2, 0], κ = 1,15, k1..k4 = −1,125, −1,372, −1,718, −0,655) '
                    '+ bruit de poussée multiplicatif (Johnson 2005, NASA TP-2005-213477). Une vitesse latérale > ~0,3 v_h souffle le tourbillon.' % (0.3 * vh, 1.5 * vh),
        'leishman_k': [1.15, -1.125, -1.372, -1.718, -0.655]}
    # 7) traînée de quantité de mouvement (rotor drag) : air aspiré par l'admission puis redressé
    mdot = RHO_AIR * A_DISQUE * vh
    out['trainee_quantite_mouvement'] = {
        'mdot_vol_kg_s': round(mdot, 3),
        'modele': 'F_perp = −k_md · v_perp,air (corps), k_md ≈ ṁ = ρ A v_i ∝ sqrt(T) ; appliquée près du plan des hélices / admission (z ≈ 0..0,10 m)',
        'k_md_vol_N_s_m': round(mdot, 3),
        'plage': [round(0.5 * mdot, 3), round(1.2 * mdot, 3)],
        'source': 'quantité de mouvement (ram drag), cf. Martin & Salaün 2010 (ICRA) « rotor drag » ; ordre de grandeur, à identifier'}
    # 8) dynamique (commande -> régime)
    out['dynamique'] = {'modele': 'ODE physique ci-dessus avec J_r_eff, ou 1er ordre T ← (T_cmd − T)/τ_m après retard t_d',
                        'tau_m_s': 0.030, 'tau_m_plage_s': [0.020, 0.045], 't_d_s': 0.010, 't_d_plage_s': [0.005, 0.020],
                        'montee_plus_lente_que_descente': True,
                        'source': 'banc 29/10 (τ 17-53 ms selon la transition, t_d 9-72 ms jauge filtrée ; régime : retard 2-5 ms, τ 20-30 ms) ; '
                                  'pendule 14/11 (τ_m 39 ms + t_d 10 ms, 12 V) ; à 6S Ω plus grand -> τ un peu plus court (2 k_Q Ω)',
                        'freinage_actif': 'ESC BLHeli_32 avec freinage (damped light) : descente de régime active ; énergie renvoyée sur la batterie'}
    out['saturations'] = {'u': [0.0, 1.0], 'u_ralenti_vol': 0.05, 'I_moteur_crete_A': 45, 'I_ESC_continu_A_par_voie': 65,
                          'rpm_max_estime': fiche['22.2 V']['rpm'], 'source': 'fiches EMAX (45 A crête 6S), Holybro Tekko32 (65 A)'}
    json.dump(out, open(os.path.join(ICI, 'propulsion.json'), 'w'), indent=1, ensure_ascii=False)
    return out


if __name__ == '__main__':
    o = main()
    print(json.dumps({k: o[k] for k in ('verif_fiche_EMAX', 'coaxial', 'points_de_fonctionnement', 'autonomie_vol_stationnaire_s', 'lacet')}, indent=1, ensure_ascii=False))
    print('v_h', o['ecoulement_axial']['v_h_m_s'], 'mdot', o['trainee_quantite_mouvement'])
