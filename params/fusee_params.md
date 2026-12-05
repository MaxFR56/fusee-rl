# Fiche de paramètres de la fusée TVC (`fusee_params.json`)

Générée par `params/construire_params.py` (v1, 22/11/2026). Repère : corps : origine = centre du cardan, z = axe vers le nez, x/y = axes des pivots (cadre autour de x par rapport au corps, bloc autour de y par rapport au cadre), cardan au neutre. Unités SI.

Sources : **CAO** (projet CAO de la fusée, commit 8916f31), **mesure pendule** (dossier `pendule/` et `donnees/`, banc 10/2026 et pendule 11/2026), **fiche** fabricant, **littérature**, **calcul** (dérivé des précédents), **estimation**.

| paramètre | valeur | unité | plage (aléa. de domaine) | type | source / note |
|---|---|---|---|---|---|
| `masse` | 1.293 | kg | 1.228 … 1.358 | CAO | masses_cad.py : volume CAO x matériau par pièce, catalogue, câblage V2l — MC 95 % : 1.266-1.319 kg (σ = 13.8 g) ; plage élargie à ±5 % (biais de modèle : remplissage, colle, fils) tant que la fusée n'est pas pesée |
| `cdg` | [0.00049, 0.00234, 0.1415] | m | — | CAO | masses_cad.py (cardan au neutre) — σ MC : x 0.05 mm, y 0.06 mm, z 0.90 mm |
| `inertie_cdg` | [[0.03212, -4.082e-05, 0.0003072]; [-4.082e-05, 0.03233, 0.0008814]; [0.0003072, 0.0008814, 0.00304]] | kg.m2 | — | CAO | masses_cad.py, au CdG, axes corps — σ MC : Ixx 1.1 %, Iyy 1.1 %, Izz 1.4 % |
| `inerties_principales` | [0.00301, 0.03212, 0.03236] | kg.m2 | — | calcul | valeurs propres de inertie_cdg |
| `incertitude_cdg_z` | 0.005 | m | 0.002 … 0.01 | estimation | MC σ_z 0.9 mm x ~2 + remplissage/colle/peinture non modélisés |
| `incertitude_cdg_xy` | 0.002 | m | 0 … 0.004 | estimation | balourd latéral (CdG CAO à (0.5, 2.3) mm de l'axe) ; fils et cartes réels |
| `masse_mobile` | 0.1737 | kg | 0.165 … 0.1824 | CAO | bloc moteur (147.9 g) + cadre de cardan (25.8 g) |
| `cdg_mobile` | [0.00039, 0.00038, -0.00033] | m | — | CAO | bloc + cadre, par rapport au centre du cardan (équilibré à < 1 mm) |
| `masse_bloc_moteur` | 0.1479 | kg | 0.1405 … 0.1552 | CAO | sous-assemblage Bloc moteur + rotule/vis du levier Y + ½ biellette Y + fils de phase mobiles |
| `cdg_bloc_moteur` | [-9e-05, 0.00039, -0.00076] | m | — | CAO | repère corps, cardan au neutre |
| `inertie_bloc_moteur_cdg` | [[0.0001628, 2.145e-07, -9.71e-07]; [2.145e-07, 0.0001619, -1.472e-06]; [-9.71e-07, -1.472e-06, 2.799e-05]] | kg.m2 | — | CAO | au CdG du bloc, axes corps (rotors à l'arrêt) — ±15 % |
| `masse_cadre` | 0.02584 | kg | 0.02377 … 0.02791 | CAO | cadre + roulements Y + vis pivots Y + inserts + rotule X + ½ biellette X |
| `cdg_cadre` | [0.00313, 0.00031, 0.00214] | m | — | CAO |  |
| `inertie_cadre_cdg` | [[1.126e-05, -2.205e-07, -1.41e-06]; [-2.205e-07, 1.084e-05, -1.6e-07]; [-1.41e-06, -1.6e-07, 1.973e-05]] | kg.m2 | — | CAO | au CdG du cadre, axes corps — ±15 % |
| `inertie_mobile_x` | 0.0001743 | kg.m2 | 0.0001481 … 0.0002004 | CAO | bloc + cadre autour de l'axe X des pivots (servo X) |
| `inertie_mobile_y` | 0.000162 | kg.m2 | 0.0001377 … 0.0001863 | CAO | bloc seul autour de l'axe Y des pivots (servo Y) |
| `masse_corps` | 1.119 | kg | 1.086 … 1.153 | CAO | fusée sans bloc ni cadre |
| `cdg_corps` | [0.00051, 0.00264, 0.1635] | m | — | CAO |  |
| `inertie_corps_cdg` | [[0.02791, -4.077e-05, 0.0003128]; [-4.077e-05, 0.02811, 0.0009388]; [0.0003128, 0.0009388, 0.002991]] | kg.m2 | — | CAO | corps seul, à son CdG — ±6 % |
| `pivot_cardan` | [0, 0, 0] | m | — | CAO | les 2 axes se coupent au centre ; paliers X à ±37,5 mm, Y à ±25 mm (684ZZ) |
| `cdg_au_dessus_du_cardan` | 0.1415 | m | 0.1367 … 0.1462 | CAO | bras de levier de la poussée vectorisée |
| `J_rotor` | 4.808e-06 | kg.m2 | 3.606e-06 … 6.01e-06 | CAO | rotor moteur 1.6e-06 (estimé : cloche/aimants/arbre 14 g) + hélice 3.2e-06 (STEP Gemfan à 4,3 g) + écrou — inertie réelle pour gyroscopie et couple de réaction ; à ne pas confondre avec J_r_eff (8,6e-6) qui reproduit τ au banc |
| `J_rotor_eff_dynamique` | 8.6e-06 | kg.m2 | 6.02e-06 … 1.118e-05 | mesure pendule | banc 29/10 : τ ≈ 34 ms (J_r et R non séparables) |
| `masse_tournante_rotor` | 0.02079 | kg | 0.01767 … 0.02391 | estimation | rotor 14 g + hélice 4,3 g + écrou 2,5 g |
| `kT_haut` | 1.57e-06 | N.s2/rad2 | 1.444e-06 … 1.696e-06 | mesure pendule | banc 21/10, 213 paliers, T = k_T Ω² (hélice isolée) — plus κ_T,haut = 0.98 et K_obstruction = 0.96 dans le simulateur |
| `kQ_haut` | 1.62e-08 | N.m.s2/rad2 | 1.296e-08 … 1.944e-08 | mesure pendule | banc (courant ESC, K_t I = Q_0 + k_Q Ω²) |
| `Q0_moteur` | 0.01 | N.m | 0.007 … 0.013 | mesure pendule | pertes à tout régime (banc) |
| `coax_poussee_haut` | 0.98 | - | 0.93 … 1 | littérature | h/D = 0,77 : effet de la basse sur la haute faible (Coleman 1997) |
| `coax_poussee_bas` | 0.747 | - | 0.65 … 0.85 | calcul | tranche de Froude + avance du pendule ; littérature 0,7-0,85 |
| `coax_couple_bas` | 0.95 | - | 0.85 … 1.05 | estimation | Froude seul 0.91, + récupération du tourbillon contrarotatif |
| `K_obstruction` | 0.96 | - | 0.92 … 1 | mesure pendule | cage du banc −1 à −3,6 % ; moyeu, moteur bas, cadre dans le flux |
| `sens_haut` | -1 | - | — | CAO | hélice haute CW vue de dessus : Ω_haut selon −z |
| `sens_bas` | 1 | - | — | CAO | hélice basse CCW vue de dessus : Ω_bas selon +z |
| `Kt_moteur` | 0.005026 | N.m/A | — | fiche | 1/KV, KV = 1900 tr/min/V |
| `R_moteur_eff` | 0.11 | ohm | 0.08 … 0.13 | mesure pendule | moteur 59 mΩ (fiche) + ESC + fils, via τ au banc |
| `d0_rapport_cyclique` | 0.037 | - | 0.0259 … 0.0481 | mesure pendule | d(u) = d0 + d1 u, 213 paliers |
| `d1_rapport_cyclique` | 0.905 | - | 0.8598 … 0.9503 | mesure pendule | idem |
| `u_seuil_demarrage` | 0.04 | - | 0.025 … 0.05 | mesure pendule | d = 0 sous 2,5-5 % |
| `kp_avance` | 0.0195 | m/rad | 0.01365 … 0.02535 | mesure pendule | T = T_ss max(0, 1 − V_in/(k_p Ω)) ; pas effectif 123 mm/tr (nominal 118) |
| `tau_moteur` | 0.03 | s | 0.02 … 0.045 | mesure pendule | banc 29/10 (τ 17-53 ms selon la transition, t_d 9-72 ms jauge filtrée ; régime : retard 2-5 ms, τ 20-30 ms) ; pendule 14/11 (τ_m 39 ms + t_d 10 ms, 12 V) ; à 6S Ω plus grand -> τ un peu plus court (2 k_Q Ω) |
| `retard_moteur` | 0.01 | s | 0.005 … 0.02 | mesure pendule | pendule t_d 10 ms ; régime 2-5 ms au banc |
| `kv_eff` | 199 | rad/s/V | 189 … 208.9 | fiche | KV à vide (le régime en charge suit du modèle physique) |
| `rayon_helice` | 0.0647 | m | — | fiche | Gemfan 51466 : 5,1" |
| `A_disque` | 0.01295 | m2 | — | calcul | π (R² − R_moyeu²), moyeu 8 mm |
| `z_helice_haut` | 0.0496 | m | — | CAO | repère bloc moteur (tourne avec le cardan) |
| `z_helice_bas` | -0.0496 | m | — | CAO | idem |
| `rpm_max_6S` | 3.183e+04 | tr/min | 3.024e+04 … 3.342e+04 | calcul | modèle physique à 22,2 V, plein gaz |
| `poussee_max_totale` | 25.07 | N | 21.8 … 30.77 | calcul | plein gaz, SoC 50 %, chute de tension et pertes coaxiales comprises |
| `poussee_sur_poids_max` | 1.98 | - | 1.683 … 2.425 | calcul | idem (pleine : 2.31, basse : 1.87) |
| `gaz_vol_stationnaire` | [0.605, 0.619] | - | 0.541 … 0.644 | calcul | u (haut, bas) à SoC 50 %, couple de lacet nul |
| `courant_vol_stationnaire` | 21.1 | A | 17.94 … 24.27 | calcul | batterie, 2 moteurs + 0,6 A avionique |
| `autonomie_vol_stationnaire` | 177 | s | 141.6 … 212.4 | calcul | 80 % de 1300 mAh |
| `I_moteur_max` | 45 | A | — | fiche | EMAX crête 6S ; ESC Tekko32 65 A continus/voie |
| `rapport_trim_lacet` | 1.026 | - | 0.9759 … 1.085 | calcul | Ω_bas/Ω_haut pour couple de lacet nul |
| `dN_lacet_d_epsilon` | 0.3085 | N.m | 0.2314 … 0.3856 | calcul | couple de lacet par unité de ΔΩ/Ω antisymétrique (vol stationnaire) |
| `n_cellules` | 6 | - | — | fiche | Tattu R-Line V4 1300 6S 130C |
| `capacite` | 1.3 | A.h | 1.1 … 1.3 | fiche | nominale |
| `r_interne` | 0.039 | ohm | 0.025 … 0.065 | estimation | 6 x 5,5 mΩ (4-8 mΩ relevés, neuf) + 6 mΩ connectique — le jeu de base avait 0,12 Ω (trop pessimiste pour une 130C) ; vieillissement/froid : x2 |
| `ocv_soc` | [0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1] | - | — | littérature | grille de SoC pour ocv_cellule |
| `ocv_cellule` | [3.3, 3.5, 3.6, 3.68, 3.73, 3.77, 3.81, 3.86, 3.92, 4, 4.08, 4.2] | V | — | littérature | courbe OCV LiPo typique au repos — ±30 mV |
| `ocv_vide` | 3.5 | V/cellule | — | littérature | SoC ~5 % |
| `ocv_plein` | 4.2 | V/cellule | — | fiche |  |
| `cardan_course_cmd` | 0.2618 | rad | — | CAO | ±15° en commande (CAO, THETA) |
| `cardan_butee` | 0.3316 | rad | — | CAO | butée mécanique ≥ 19° (mesure sur la CAO : premier contact 20-26°) |
| `biellette_rapport` | 1.467 | - | — | CAO | sin φ_servo = (Z_biel/R_bras) sin θ_cardan, levier 22 mm / bras 15 mm — PAS 1:1 : le servo tourne de 22.3° pour 15° de cardan (28.5° pour 19°) |
| `servo_vitesse_vide` | 11.64 | rad/s | 10.47 … 12.8 | fiche | STS3032 : 0,09 s/60° à 6 V (667°/s, arbre du servo) |
| `servo_vitesse_max` | 6.347 | rad/s | 4.559 … 7.933 | calcul | au cardan : vitesse à vide x (15/22) x 0,8 (charge, PD) — 364°/s au neutre ; rapport dθ/dφ = 0.682 au neutre, 0.653 à 15° |
| `servo_couple_bloque` | 0.4413 | N.m | — | fiche | 4,5 kg·cm à 6 V (1,2 A) |
| `cardan_couple_max` | 0.6472 | N.m | 0.5178 … 0.7767 | calcul | couple bloqué ramené au cardan (x 22/15) |
| `servo_acc_max` | 1500 | rad/s2 | 800 … 3000 | estimation | couple bloqué/J = 3714 rad/s² ; pendule (ST3025) A = 2140 ; marge pour frottement et courant |
| `servo_omega` | 195 | rad/s | 140 … 250 | mesure pendule | ω_s du PD interne Feetech (ST3025 identifié sur le pendule) ; STS3032 même firmware |
| `servo_tau` | 0.02 | s | 0.012 … 0.035 | mesure pendule | 1er ordre équivalent (2ζ/ω_s ~ 10-20 ms + saturation de vitesse) |
| `servo_kv` | 200 | 1/s | 140 … 250 | mesure pendule | gain P en vitesse (≈ ω_s) — compatibilité avec le jeu de base |
| `servo_retard` | 0.015 | s | 0.008 … 0.03 | mesure pendule | pendule : 23 ms commande→tête dont ~10 ms de période de l'ESP32 ; bus 1 Mbit/s |
| `servo_quantum` | 0.001046 | rad | — | fiche | 4096 pas/tr (0,088°) x 15/22 -> 0.060° au cardan |
| `servo_jeu` | 0.00595 | rad | 0 … 0.01547 | estimation | jeu réducteur 0,3-1,3° (STS3215, pendule) x 15/22 + rotules |
| `H_net_rotors_vol` | 0.0002729 | N.m.s | 0 … 0.0005458 | calcul | J_rotor (Ω_bas − Ω_haut) au trim ; gyroscopie ≈ H x ω_corps (≈ 0.0008 N·m à 3 rad/s) |
| `reaction_cardan_typique` | 0.2614 | N.m | 0.1307 … 0.3921 | calcul | J_mobile x servo_acc_max : couple de réaction sur le corps, à modéliser (vs M_TVC 15° = 0.46 N·m) |
| `troncons` | [[-0.088, 0.0985, 0.1652]; [0.0985, 0.1665, 0.1153]; [0.1665, 0.3545, 0.0654]; [0.3545, 0.4865, 0.0327]] | m | — | CAO | [z_bas, z_haut, Ø moyen] : jupe+cage Ø164, cône d'admission, tubes Ø65, nez (profil_ext.json) |
| `d_ref` | 0.1652 | m | — | CAO | Ø de référence aéro (bas) |
| `A_ref` | 0.02143 | m2 | — | calcul | π d_ref²/4 |
| `A_laterale` | 0.05809 | m2 | — | CAO | surface projetée latérale (enveloppe, sans ailerons) |
| `z_A_laterale` | 0.1234 | m | — | CAO | centre de la surface latérale |
| `cd_transverse` | 1 | - | 0.7 … 1.2 | littérature | cylindre en écoulement transversal Re ~ 1e5 (Cd 1,0-1,2) ; partie basse ajourée et pleine d'hélices/moteurs -> 0,7-1,0 |
| `cd_axial` | 0.9 | - | 0.6 … 1.4 | estimation | estimation : corps court L/d ≈ 3.5, culot ouvert Ø164, coques ajourées ~54 % (traînée de culot + de frottement + interne ; Hoerner, Fluid-Dynamic Drag ch. 3 et 13) — descente culot en avant : 1.1 |
| `aileron_n` | 3 | - | — | CAO |  |
| `aileron_angles` | [1.396, 3.491, 5.585] | rad | — | CAO |  |
| `aileron_aire` | 0.00297 | m2 | — | CAO | trapèze racine 62 / saumon 26 mm, envergure 67 mm |
| `aileron_centre` | [0.1163, -0.0521] | m | — | calcul | [rayon, z] du centre de poussée des ailerons (Barrowman, montée) |
| `aileron_cna` | 1.037 | 1/rad | 0.778 … 1.297 | littérature | Barrowman, 3 ailerons + interférence, réf. A_ref |
| `CN_alpha_montee` | 3.037 | 1/rad | 2.126 … 3.948 | littérature | Barrowman (réf. A_ref) : nez (ogive Ø65) 0.31@z=0.425, transition Ø65->Ø164 1.69@z=0.128, 3 ailerons 1.04@z=-0.052 |
| `z_cp_montee` | 0.0969 | m | — | littérature | centre de poussée aéro, Barrowman — marge statique 0.27 calibre(s), STABLE |
| `somme_CNa_dz_montee` | -0.1355 | m | -0.1897 … -0.0813 | calcul | M_aéro = q A_ref α Σ C_Nα,i (z_i − z_cg) |
| `CN_alpha_descente` | 1.037 | 1/rad | 0.4148 … 1.659 | littérature | Barrowman (réf. A_ref) : culot ouvert Ø164 (« nez » plat) 2.00@z=-0.088, rétreint Ø164->Ø65 -1.69@z=0.128, nez (rétreint Ø65->0) -0.31@z=0.420, 3 ailerons 1.04@z=-0.075 |
| `z_cp_descente` | -0.5795 | m | — | littérature | centre de poussée aéro, Barrowman — marge statique -4.36 calibre(s), INSTABLE |
| `somme_CNa_dz_descente` | -0.7479 | m | -1.271 … -0.2244 | calcul | M_aéro = q A_ref α Σ C_Nα,i (z_i − z_cg) |
| `amort_tangage_aero` | 0.0008452 | kg/m | 0.0004226 … 0.001268 | calcul | M_q = −c V q avec c = ½ρ A_ref Σ/C_Nα,i/Δz_i² (0.0084 N·m·s/rad à 10 m/s) |
| `amort_tangage_quadratique` | 0.000181 | N.m.s2/rad2 | 9.05e-05 … 0.0002715 | calcul | traînée transverse en rotation pure : −k /q/ q |
| `c_ram` | 0.025 | s/m | 0.01254 … 0.03005 | calcul | traînée de quantité de mouvement : F = −c_ram T v_perp (k_md = ṁ = 0.317 N·s/m en stationnaire) — forme linéaire en T de le jeu de base ; plus fidèle : ∝ sqrt(T) |
| `z_ram` | 0.05 | m | 0 … 0.1 | estimation | entre le plan des hélices (z = 0) et l'admission (z ≈ 0,10) |
| `v_h` | 20 | m/s | 18 … 22 | calcul | vitesse induite idéale du coaxial en stationnaire (charge du disque ~960 N/m²) |
| `vrs_plage_descente` | [6, 30] | m/s | — | littérature | anneau tourbillonnaire : descente axiale 0,3-1,5 v_h (Leishman ; Johnson 2005) — les descentes visées (10-20 m/s) sont DANS cette plage |
| `vrs_leishman_k` | [1.15, -1.125, -1.372, -1.718, -0.655] | - | — | littérature | v_i/v_h = κ + k1 x + … + k4 x⁴, x = V_c/v_h ∈ [−2, 0] |
| `rho_air` | 1.225 | kg/m3 | 1.1 … 1.25 | littérature | ISA niveau de la mer |
| `pied_rayon` | 0.15 | m | — | CAO | axe du fuseau de saumon des ailerons (patins) |
| `pied_z` | -0.106 | m | — | CAO | petit plat d'appui au sol (z = −106 mm) |
| `jupe_rayon` | 0.0826 | m | — | CAO | rayon extérieur de la jupe |
| `jupe_z` | -0.088 | m | — | CAO | bas de la jupe |
| `nez_z` | 0.4865 | m | — | CAO | pointe du nez (caméra) |
| `gravite` | 9.807 | m/s2 | — | littérature | standard |
| `angle_basculement_sol` | 0.2942 | rad | — | calcul | 3 patins à r = 150 mm, CdG à 248 mm du sol |

## Masses par poste (g)

| poste | masse | ± |
|---|---:|---:|
| PETG coques | 465.2 | 13.1 |
| batterie | 190.0 | 9.5 |
| PETG TVC | 159.7 | 6.1 |
| visserie | 106.8 | 0.6 |
| électronique | 97.8 | 3.6 |
| câblage | 97.4 | 2.8 |
| moteurs | 67.0 | 0.9 |
| porte-câbles | 57.0 | 2.7 |
| servos | 41.2 | 0.9 |
| hélices | 8.6 | 0.4 |
| PETG pièces massives | 2.3 | 0.1 |
| **total** | **1293.0** | σ MC 13.8 |
