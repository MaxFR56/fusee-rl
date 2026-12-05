# Volet H (étage) — résultats (N = 1 000 épisodes appariés par batterie, graine 20261303)

Succès en % [IC de Wilson 95 %]. Batteries : `fusee_rl/etage/batteries.py` (figées avant toute évaluation).

Politique élargie retenue par la règle figée (meilleure validation E) : **privilegie_v3** (itération 3, validation E 94.6 %, validation vu 98.8 %).

| méthode | vu | U-cardan | U-vent | U-etats | U-poussee | U-modele | U-tout |
|---|---|---|---|---|---|---|---|
| expert E v1 (iLQR + attitude) | 96.0 [94.6-97.0] | 94.3 [92.7-95.6] | 78.8 [76.2-81.2] | 41.1 [38.1-44.2] | 0.0 [0.0-0.4] | 85.3 [83.0-87.4] | 0.0 [0.0-0.4] |
| expert E v2 | 97.4 [96.2-98.2] | 95.1 [93.6-96.3] | 78.8 [76.2-81.2] | 59.2 [56.1-62.2] | 0.0 [0.0-0.4] | 87.4 [85.2-89.3] | 0.1 [0.0-0.6] |
| expert v3 (terminal réglé sur E) | 99.6 [99.0-99.8] | 99.8 [99.3-99.9] | 99.7 [99.1-99.9] | 96.5 [95.2-97.5] | 96.2 [94.8-97.2] | 99.5 [98.8-99.8] | 82.4 [79.9-84.6] |
| guidage convexe 2 Hz + PD (publié) | 97.5 [96.3-98.3] | 97.3 [96.1-98.1] | 82.7 [80.2-84.9] | 39.5 [36.5-42.6] | 0.0 [0.0-0.4] | 96.0 [94.6-97.0] | 0.0 [0.0-0.4] |
| cascade PID CMA-ES (vu) | 99.3 [98.6-99.7] | 30.7 [27.9-33.6] | 97.1 [95.9-98.0] | 71.1 [68.2-73.8] | 100.0 [99.6-100.0] | 96.4 [95.1-97.4] | 65.9 [62.9-68.8] |
| cascade PID CMA-ES (E) | 99.6 [99.0-99.8] | 80.8 [78.2-83.1] | 97.1 [95.9-98.0] | 95.1 [93.6-96.3] | 100.0 [99.6-100.0] | 99.1 [98.3-99.5] | 77.4 [74.7-79.9] |
| politique amortie E | 97.4 [96.2-98.2] | 97.1 [95.9-98.0] | 88.0 [85.8-89.9] | 49.3 [46.2-52.4] | 30.9 [28.1-33.8] | 91.3 [89.4-92.9] | 6.6 [5.2-8.3] |
| amortie élargie (expert v2) | 98.5 [97.5-99.1] | 98.4 [97.4-99.0] | 81.6 [79.1-83.9] | 64.4 [61.4-67.3] | 0.0 [0.0-0.4] | 93.4 [91.7-94.8] | 5.6 [4.3-7.2] |
| amortie élargie (enseignant privilégié v2) | 99.1 [98.3-99.5] | 99.1 [98.3-99.5] | 93.4 [91.7-94.8] | 64.5 [61.5-67.4] | 98.7 [97.8-99.2] | 95.4 [93.9-96.5] | 42.1 [39.1-45.2] |
| amortie élargie (expert v3) | 99.0 [98.2-99.5] | 99.0 [98.2-99.5] | 98.5 [97.5-99.1] | 92.8 [91.0-94.2] | 80.1 [77.5-82.5] | 98.6 [97.7-99.2] | 59.0 [55.9-62.0] |
| amortie élargie (enseignant privilégié v3) (retenue) | 98.6 [97.7-99.2] | 98.6 [97.7-99.2] | 98.9 [98.0-99.4] | 89.5 [87.4-91.3] | 100.0 [99.6-100.0] | 98.0 [96.9-98.7] | 78.5 [75.8-80.9] |

## Faisabilité (oracle à connaissance parfaite ; borne de freinage)

| | vu | U-cardan | U-vent | U-etats | U-poussee | U-modele | U-tout |
|---|---|---|---|---|---|---|---|
| faisables (prouvés) | 99.9 % | 99.9 % | 99.7 % | 98.0 % | 100.0 % | 99.7 % | 94.3 % |
| impossibles (prouvés) | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| indéterminés | 1 | 1 | 3 | 20 | 0 | 3 | 57 |

### Succès parmi les épisodes prouvés faisables (%)

| méthode | vu | U-cardan | U-vent | U-etats | U-poussee | U-modele | U-tout |
|---|---|---|---|---|---|---|---|
| expert E v1 (iLQR + attitude) | 96.1 | 94.4 | 79.0 | 41.9 | 0.0 | 85.5 | 0.0 |
| expert E v2 | 97.5 | 95.2 | 79.0 | 60.4 | 0.0 | 87.6 | 0.1 |
| expert v3 (terminal réglé sur E) | 99.6 | 99.8 | 99.7 | 97.3 | 96.2 | 99.6 | 84.4 |
| guidage convexe 2 Hz + PD (publié) | 97.6 | 97.4 | 82.9 | 40.3 | 0.0 | 96.3 | 0.0 |
| cascade PID CMA-ES (vu) | 99.4 | 30.7 | 97.4 | 72.6 | 100.0 | 96.7 | 68.4 |
| cascade PID CMA-ES (E) | 99.7 | 80.9 | 97.4 | 97.0 | 100.0 | 99.4 | 80.9 |
| politique amortie E | 97.5 | 97.2 | 88.3 | 50.3 | 30.9 | 91.6 | 6.9 |
| amortie élargie (expert v2) | 98.6 | 98.5 | 81.8 | 65.7 | 0.0 | 93.7 | 5.8 |
| amortie élargie (enseignant privilégié v2) | 99.2 | 99.2 | 93.7 | 65.8 | 98.7 | 95.7 | 42.2 |
| amortie élargie (expert v3) | 99.1 | 99.1 | 98.8 | 94.7 | 80.1 | 98.9 | 59.5 |
| amortie élargie (enseignant privilégié v3) | 98.7 | 98.7 | 99.2 | 91.3 | 100.0 | 98.3 | 78.5 |

## McNemar (exact, bilatéral) : « premier seul / second seul », p

| comparaison | vu | U-cardan | U-vent | U-etats | U-poussee | U-modele | U-tout |
|---|---|---|---|---|---|---|---|
| amortie élargie (enseignant privilégié v3) contre politique amortie E | 12 / 0, p = 0.00049 | 15 / 0, p = 6.1e-05 | 113 / 4, p = 9.2e-29 | 411 / 9, p = 7.8e-109 | 691 / 0, p = 1.9e-208 | 69 / 2, p = 2.2e-18 | 721 / 2, p = 1.2e-212 |
| amortie élargie (enseignant privilégié v3) contre expert E v2 | 19 / 7, p = 0.029 | 43 / 8, p = 6.9e-07 | 206 / 5, p = 2.1e-54 | 350 / 47, p = 2.3e-58 | 1000 / 0, p = 1.9e-301 | 117 / 11, p = 1.6e-23 | 784 / 0, p = 2e-236 |
| amortie élargie (enseignant privilégié v3) contre expert v3 (terminal réglé sur E) | 2 / 12, p = 0.013 | 1 / 13, p = 0.0018 | 2 / 10, p = 0.039 | 12 / 82, p = 5.6e-14 | 38 / 0, p = 7.3e-12 | 3 / 18, p = 0.0015 | 95 / 134, p = 0.012 |
| amortie élargie (enseignant privilégié v3) contre guidage convexe 2 Hz + PD (publié) | 18 / 7, p = 0.043 | 20 / 7, p = 0.019 | 167 / 5, p = 4.1e-43 | 530 / 30, p = 2.7e-119 | 1000 / 0, p = 1.9e-301 | 28 / 8, p = 0.0012 | 785 / 0, p = 9.8e-237 |
| amortie élargie (enseignant privilégié v3) contre cascade PID CMA-ES (E) | 0 / 10, p = 0.002 | 189 / 11, p = 5.1e-43 | 22 / 4, p = 0.00053 | 6 / 62, p = 8.2e-13 | 0 / 0, p = 1 | 1 / 12, p = 0.0034 | 197 / 186, p = 0.61 |
| amortie élargie (enseignant privilégié v3) contre cascade PID CMA-ES (vu) | 1 / 8, p = 0.039 | 684 / 5, p = 1e-195 | 21 / 3, p = 0.00028 | 228 / 44, p = 4.1e-31 | 0 / 0, p = 1 | 25 / 9, p = 0.009 | 269 / 143, p = 5.4e-10 |
| expert v3 (terminal réglé sur E) contre expert E v2 | 24 / 2, p = 1e-05 | 48 / 1, p = 1.8e-13 | 212 / 3, p = 6.3e-59 | 377 / 4, p = 3.5e-106 | 962 / 0, p = 5.1e-290 | 124 / 3, p = 4e-33 | 823 / 0, p = 3.6e-248 |
| guidage convexe 2 Hz + PD (publié) contre expert E v2 | 17 / 16, p = 1 | 40 / 18, p = 0.0054 | 105 / 66, p = 0.0035 | 48 / 245, p = 5.5e-33 | 0 / 0, p = 1 | 113 / 27, p = 1e-13 | 0 / 1, p = 1 |
| cascade PID CMA-ES (E) contre guidage convexe 2 Hz + PD (publié) | 21 / 0, p = 9.5e-07 | 20 / 185, p = 1.2e-34 | 159 / 15, p = 1.5e-31 | 561 / 5, p = 4e-159 | 1000 / 0, p = 1.9e-301 | 32 / 1, p = 7.9e-09 | 774 / 0, p = 2e-233 |
| cascade PID CMA-ES (E) contre expert v3 (terminal réglé sur E) | 3 / 3, p = 1 | 2 / 192, p = 1.5e-54 | 2 / 28, p = 8.7e-07 | 16 / 30, p = 0.054 | 38 / 0, p = 7.3e-12 | 4 / 8, p = 0.39 | 133 / 183, p = 0.0058 |
| cascade PID CMA-ES (vu) contre cascade PID CMA-ES (E) | 0 / 3, p = 0.25 | 22 / 523, p = 1.7e-125 | 10 / 10, p = 1 | 5 / 245, p = 8.8e-66 | 0 / 0, p = 1 | 1 / 28, p = 1.1e-07 | 42 / 157, p = 8.1e-17 |

## Ergols des succès (kg, moyenne)

| méthode | vu | U-cardan | U-vent | U-etats | U-poussee | U-modele | U-tout |
|---|---|---|---|---|---|---|---|
| expert E v1 (iLQR + attitude) | 541 | 541 | 539 | 550 | — | 543 | — |
| expert E v2 | 541 | 540 | 539 | 532 | — | 542 | 646 |
| expert v3 (terminal réglé sur E) | 568 | 567 | 567 | 537 | 544 | 568 | 524 |
| guidage convexe 2 Hz + PD (publié) | 524 | 524 | 524 | 523 | — | 525 | — |
| cascade PID CMA-ES (vu) | 581 | 585 | 580 | 614 | 577 | 582 | 602 |
| cascade PID CMA-ES (E) | 543 | 544 | 545 | 537 | 530 | 545 | 532 |
| politique amortie E | 532 | 532 | 532 | 532 | 510 | 533 | 530 |
| amortie élargie (expert v2) | 532 | 532 | 532 | 514 | — | 534 | 522 |
| amortie élargie (enseignant privilégié v2) | 526 | 526 | 527 | 511 | 500 | 527 | 500 |
| amortie élargie (expert v3) | 562 | 562 | 562 | 519 | 532 | 562 | 501 |
| amortie élargie (enseignant privilégié v3) | 554 | 554 | 555 | 517 | 524 | 554 | 514 |

## Classes d'échec (% des épisodes)

**vu** : expert E v1 (iLQR + attitude) : ergols_epuises 0.8, delai 0.1, trop_dur 1.1, incline_ou_rotation 2.0 ; expert E v2 : ergols_epuises 0.8, delai 0.1, trop_dur 0.4, incline_ou_rotation 1.3 ; expert v3 (terminal réglé sur E) : delai 0.2, trop_dur 0.1, incline_ou_rotation 0.1 ; guidage convexe 2 Hz + PD (publié) : ergols_epuises 1.4, hors_cible 0.5, trop_dur 0.2, incline_ou_rotation 0.4 ; cascade PID CMA-ES (vu) : ergols_epuises 0.2, trop_dur 0.5 ; cascade PID CMA-ES (E) : ergols_epuises 0.4 ; politique amortie E : ergols_epuises 2.4, trop_dur 0.1, incline_ou_rotation 0.1 ; amortie élargie (expert v2) : ergols_epuises 1.4, trop_dur 0.1 ; amortie élargie (enseignant privilégié v2) : ergols_epuises 0.8, incline_ou_rotation 0.1 ; amortie élargie (expert v3) : ergols_epuises 1.0 ; amortie élargie (enseignant privilégié v3) : ergols_epuises 1.4

**U-cardan** : expert E v1 (iLQR + attitude) : ergols_epuises 1.1, delai 0.2, hors_cible 0.2, trop_dur 0.9, incline_ou_rotation 3.3 ; expert E v2 : ergols_epuises 1.1, delai 0.2, hors_cible 0.2, trop_dur 0.8, incline_ou_rotation 2.6 ; expert v3 (terminal réglé sur E) : perte_de_controle 0.1, delai 0.1 ; guidage convexe 2 Hz + PD (publié) : ergols_epuises 1.4, hors_cible 0.5, trop_dur 0.1, incline_ou_rotation 0.7 ; cascade PID CMA-ES (vu) : perte_de_controle 54.8, ergols_epuises 1.5, hors_cible 5.9, trop_dur 5.4, incline_ou_rotation 1.7 ; cascade PID CMA-ES (E) : ergols_epuises 0.2, trop_dur 15.1, incline_ou_rotation 3.9 ; politique amortie E : ergols_epuises 2.5, trop_dur 0.2, incline_ou_rotation 0.2 ; amortie élargie (expert v2) : ergols_epuises 1.5, trop_dur 0.1 ; amortie élargie (enseignant privilégié v2) : ergols_epuises 0.8, incline_ou_rotation 0.1 ; amortie élargie (expert v3) : ergols_epuises 1.0 ; amortie élargie (enseignant privilégié v3) : ergols_epuises 1.4

**U-vent** : expert E v1 (iLQR + attitude) : ergols_epuises 1.5, hors_cible 0.1, trop_dur 2.1, incline_ou_rotation 17.5 ; expert E v2 : ergols_epuises 1.5, hors_cible 0.1, trop_dur 1.8, incline_ou_rotation 17.8 ; expert v3 (terminal réglé sur E) : delai 0.1, incline_ou_rotation 0.2 ; guidage convexe 2 Hz + PD (publié) : ergols_epuises 1.9, hors_cible 2.7, trop_dur 4.3, incline_ou_rotation 8.4 ; cascade PID CMA-ES (vu) : ergols_epuises 0.8, hors_cible 1.0, trop_dur 1.1 ; cascade PID CMA-ES (E) : ergols_epuises 1.3, hors_cible 1.6 ; politique amortie E : ergols_epuises 3.5, hors_cible 0.2, trop_dur 0.1, incline_ou_rotation 8.2 ; amortie élargie (expert v2) : ergols_epuises 3.3, trop_dur 0.4, incline_ou_rotation 14.7 ; amortie élargie (enseignant privilégié v2) : ergols_epuises 1.7, trop_dur 0.5, incline_ou_rotation 4.4 ; amortie élargie (expert v3) : ergols_epuises 1.3, trop_dur 0.2 ; amortie élargie (enseignant privilégié v3) : ergols_epuises 1.1

**U-etats** : expert E v1 (iLQR + attitude) : ergols_epuises 2.7, delai 0.1, hors_cible 37.4, trop_dur 9.5, incline_ou_rotation 9.2 ; expert E v2 : ergols_epuises 2.7, delai 0.3, hors_cible 14.5, trop_dur 6.5, incline_ou_rotation 16.8 ; expert v3 (terminal réglé sur E) : ergols_epuises 0.6, hors_cible 0.4, trop_dur 1.7, incline_ou_rotation 0.8 ; guidage convexe 2 Hz + PD (publié) : ergols_epuises 8.6, delai 0.7, hors_cible 35.4, trop_dur 10.7, incline_ou_rotation 5.1 ; cascade PID CMA-ES (vu) : ergols_epuises 24.5, trop_dur 4.3, incline_ou_rotation 0.1 ; cascade PID CMA-ES (E) : ergols_epuises 4.8, trop_dur 0.1 ; politique amortie E : ergols_epuises 12.8, delai 13.0, hors_cible 4.4, trop_dur 13.5, incline_ou_rotation 7.0 ; amortie élargie (expert v2) : ergols_epuises 5.7, delai 9.5, hors_cible 5.2, trop_dur 5.4, incline_ou_rotation 9.8 ; amortie élargie (enseignant privilégié v2) : ergols_epuises 6.2, delai 2.3, hors_cible 12.6, trop_dur 9.7, incline_ou_rotation 4.7 ; amortie élargie (expert v3) : ergols_epuises 6.3, delai 0.2, hors_cible 0.2, trop_dur 0.3, incline_ou_rotation 0.2 ; amortie élargie (enseignant privilégié v3) : ergols_epuises 7.6, hors_cible 0.3, trop_dur 0.9, incline_ou_rotation 1.7

**U-poussee** : expert E v1 (iLQR + attitude) : delai 0.3, hors_cible 0.7, trop_dur 99.0 ; expert E v2 : delai 0.3, hors_cible 0.7, trop_dur 99.0 ; expert v3 (terminal réglé sur E) : trop_dur 3.8 ; guidage convexe 2 Hz + PD (publié) : hors_cible 1.0, trop_dur 99.0 ; cascade PID CMA-ES (vu) : — ; cascade PID CMA-ES (E) : — ; politique amortie E : trop_dur 58.7, incline_ou_rotation 10.4 ; amortie élargie (expert v2) : trop_dur 100.0 ; amortie élargie (enseignant privilégié v2) : trop_dur 0.1, incline_ou_rotation 1.2 ; amortie élargie (expert v3) : trop_dur 19.9 ; amortie élargie (enseignant privilégié v3) : —

**U-modele** : expert E v1 (iLQR + attitude) : ergols_epuises 1.3, delai 0.1, hors_cible 0.2, trop_dur 5.8, incline_ou_rotation 7.3 ; expert E v2 : ergols_epuises 1.3, delai 0.1, hors_cible 0.1, trop_dur 4.4, incline_ou_rotation 6.7 ; expert v3 (terminal réglé sur E) : ergols_epuises 0.1, delai 0.2, trop_dur 0.2 ; guidage convexe 2 Hz + PD (publié) : ergols_epuises 1.9, hors_cible 0.6, trop_dur 0.7, incline_ou_rotation 0.8 ; cascade PID CMA-ES (vu) : ergols_epuises 0.6, trop_dur 2.3, incline_ou_rotation 0.7 ; cascade PID CMA-ES (E) : ergols_epuises 0.9 ; politique amortie E : ergols_epuises 3.6, trop_dur 2.0, incline_ou_rotation 3.1 ; amortie élargie (expert v2) : ergols_epuises 1.6, hors_cible 0.1, trop_dur 3.3, incline_ou_rotation 1.6 ; amortie élargie (enseignant privilégié v2) : ergols_epuises 1.7, trop_dur 1.3, incline_ou_rotation 1.6 ; amortie élargie (expert v3) : ergols_epuises 1.4 ; amortie élargie (enseignant privilégié v3) : ergols_epuises 1.9, trop_dur 0.1

**U-tout** : expert E v1 (iLQR + attitude) : ergols_epuises 0.1, delai 0.1, hors_cible 43.6, trop_dur 56.2 ; expert E v2 : ergols_epuises 0.1, delai 0.1, hors_cible 25.1, trop_dur 74.5, incline_ou_rotation 0.1 ; expert v3 (terminal réglé sur E) : perte_de_controle 0.7, hors_cible 5.8, trop_dur 5.8, incline_ou_rotation 5.3 ; guidage convexe 2 Hz + PD (publié) : ergols_epuises 2.0, delai 0.7, hors_cible 44.8, trop_dur 52.5 ; cascade PID CMA-ES (vu) : perte_de_controle 18.8, ergols_epuises 0.7, hors_cible 6.2, trop_dur 6.9, incline_ou_rotation 1.5 ; cascade PID CMA-ES (E) : perte_de_controle 8.2, ergols_epuises 0.2, hors_cible 9.4, trop_dur 4.8 ; politique amortie E : ergols_epuises 1.0, delai 22.0, hors_cible 17.7, trop_dur 39.7, incline_ou_rotation 13.0 ; amortie élargie (expert v2) : ergols_epuises 3.2, delai 3.7, hors_cible 20.2, trop_dur 59.3, incline_ou_rotation 8.0 ; amortie élargie (enseignant privilégié v2) : ergols_epuises 1.4, delai 6.1, hors_cible 15.4, trop_dur 17.9, incline_ou_rotation 17.1 ; amortie élargie (expert v3) : perte_de_controle 0.1, ergols_epuises 0.1, hors_cible 3.0, trop_dur 36.4, incline_ou_rotation 1.4 ; amortie élargie (enseignant privilégié v3) : perte_de_controle 0.2, ergols_epuises 0.5, delai 0.1, hors_cible 4.0, trop_dur 7.3, incline_ou_rotation 9.4

## Cas benchmark de Lee & Lee (2023) rejoué en boucle fermée

Publié (6 DDL, chiffres rapportés par Carradori 2024) : **247,40 kg, 12,12 s**. Modèle plan, toucher à 0,1 m (|v_z| ≈ 0,7-1,2 m/s), départ vertical supposé, 200 tirages de bruit de mesure.

| méthode | succès | ergols (kg) | durée (s) | état moyen au toucher | échecs |
|---|---|---|---|---|---|
| borne convexe 3 DDL (boucle ouverte, sans traînée ni attitude) | — | 247.4 | 11.25 |  |  |
| expert E v1 (iLQR + attitude) | 193 / 200 | 316.3 ± 13.0 | 17.73 ± 0.98 | |x| 0.83 m, v_z -1.15 m/s, |v_x| 0.27 m/s, |θ| 1.07°, |ω| 0.58 °/s | trop_dur 0 %, incline_ou_rotation 3 % |
| expert E v2 | 193 / 200 | 316.3 ± 13.0 | 17.73 ± 0.98 | |x| 0.83 m, v_z -1.15 m/s, |v_x| 0.27 m/s, |θ| 1.07°, |ω| 0.58 °/s | trop_dur 0 %, incline_ou_rotation 3 % |
| expert v3 (terminal réglé sur E) | 200 / 200 | 335.0 ± 8.7 | 19.14 ± 0.66 | |x| 0.08 m, v_z -1.03 m/s, |v_x| 0.04 m/s, |θ| 0.11°, |ω| 0.13 °/s |  |
| guidage convexe 2 Hz + PD (publié) | 0 / 200 | 293.1 ± 0.4 | 16.00 ± 0.02 | |x| 2.48 m, v_z -1.16 m/s, |v_x| 2.74 m/s, |θ| 4.40°, |ω| 0.26 °/s | trop_dur 100 % |
| cascade PID CMA-ES (vu) | 200 / 200 | 344.7 ± 0.5 | 19.79 ± 0.03 | |x| 1.76 m, v_z -1.10 m/s, |v_x| 0.47 m/s, |θ| 0.24°, |ω| 0.72 °/s |  |
| cascade PID CMA-ES (E) | 200 / 200 | 309.1 ± 0.5 | 17.19 ± 0.03 | |x| 0.35 m, v_z -1.17 m/s, |v_x| 0.22 m/s, |θ| 0.85°, |ω| 0.29 °/s |  |
| politique amortie E | 191 / 200 | 296.1 ± 0.5 | 16.20 ± 0.03 | |x| 0.50 m, v_z -1.12 m/s, |v_x| 1.43 m/s, |θ| 1.26°, |ω| 2.51 °/s | trop_dur 4 % |
| amortie élargie (expert v3) | 200 / 200 | 329.1 ± 0.4 | 18.70 ± 0.02 | |x| 0.06 m, v_z -0.99 m/s, |v_x| 0.04 m/s, |θ| 0.09°, |ω| 0.12 °/s |  |
| amortie élargie (enseignant privilégié v3) | 200 / 200 | 326.3 ± 0.4 | 18.49 ± 0.03 | |x| 0.06 m, v_z -1.00 m/s, |v_x| 0.07 m/s, |θ| 0.09°, |ω| 0.18 °/s |  |
| expert v2 privilégié (sans bruit) | 0 / 200 | 293.9 ± 0.0 | 16.05 ± 0.00 | |x| 1.07 m, v_z -1.16 m/s, |v_x| 0.18 m/s, |θ| 3.16°, |ω| 0.94 °/s | incline_ou_rotation 100 % |
