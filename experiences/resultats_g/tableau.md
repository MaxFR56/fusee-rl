# Comparaison à budget de calcul égal (ESP32-S3) — MPC embarqué contre politique amortie

Succès en % [IC de Wilson 95 %], N = 1 000 épisodes appariés par batterie (graine de test 20261203 + indice, les mêmes que D et E). Latence = durée estimée d'une résolution sur l'ESP32-S3 (50 MFLOP/s effectifs, hypothèse de D, FLOP comptés par XLA) arrondie à la période de 40 ms au-dessus ; plan appliqué avec ce retard, état prédit à l'instant d'application (latence compensée, `fusee_rl/latence.py`). McNemar : politique amortie seule / MPC seul, p.

| batterie | MPC de D, latence nulle (idéal, non embarquable) | MPC N = 20, 6 it., latence 320 ms (ESP32 : 318 ms) | MPC N = 20, 2 it., latence 120 ms (ESP32 : 106 ms) | MPC N = 14, 1 it., latence 40 ms (ESP32 : 38 ms) | MPC N = 7, 1 it., latence 40 ms (tient en 40 ms à 25 MFLOP/s) | politique amortie 48×48 (ESP32 : 0,17 ms) |
|---|---|---|---|---|---|---|
| N | 100.0 [99.6-100.0] | 100.0 [99.6-100.0] | 100.0 [99.6-100.0] | 100.0 [99.6-100.0] | — | 100.0 [99.6-100.0] |
| V | 92.9 [91.1-94.3] | 81.9 [79.4-84.2] | 88.4 [86.3-90.2] | 91.2 [89.3-92.8] | 30.0 [27.2-32.9] | 92.3 [90.5-93.8] |
| U-etats | 73.0 [70.2-75.7] | 52.6 [49.5-55.7] | 63.5 [60.5-66.4] | 72.0 [69.1-74.7] | — | 72.4 [69.5-75.1] |
| U-vent | 13.1 [11.1-15.3] | 8.5 [6.9-10.4] | 9.7 [8.0-11.7] | 12.4 [10.5-14.6] | — | 12.3 [10.4-14.5] |
| U-modele | 64.2 [61.2-67.1] | 52.4 [49.3-55.5] | 59.2 [56.1-62.2] | 68.2 [65.2-71.0] | 22.2 [19.7-24.9] | 67.9 [64.9-70.7] |
| U-capteurs | 9.0 [7.4-10.9] | 6.9 [5.5-8.6] | 7.6 [6.1-9.4] | 7.4 [5.9-9.2] | — | 8.9 [7.3-10.8] |
| U-tout | 0.4 [0.2-1.0] | 0.0 [0.0-0.4] | 0.2 [0.1-0.7] | 0.1 [0.0-0.6] | — | 0.6 [0.3-1.3] |

## McNemar (politique amortie 48×48 contre chaque MPC embarqué)

| batterie | mpc | mpc_lat320_c | mpc_it2_lat120_c | mpc_reduit_lat40_c | mpc_N7_it1_lat40_c |
|---|---|---|---|---|---|
| N | 0 / 0, p = 1 | 0 / 0, p = 1 | 0 / 0, p = 1 | 0 / 0, p = 1 | — |
| V | 11 / 17, p = 0.34 | 116 / 12, p = 1.6e-22 | 53 / 14, p = 1.8e-06 | 27 / 16, p = 0.13 | 634 / 11, p = 2.6e-171 |
| U-etats | 31 / 37, p = 0.54 | 213 / 15, p = 5.6e-46 | 109 / 20, p = 5.1e-16 | 42 / 38, p = 0.74 | — |
| U-vent | 39 / 47, p = 0.45 | 74 / 36, p = 0.00037 | 65 / 39, p = 0.014 | 56 / 57, p = 1 | — |
| U-modele | 70 / 33, p = 0.00034 | 208 / 53, p = 7e-23 | 147 / 60, p = 1.3e-09 | 75 / 78, p = 0.87 | 494 / 37, p = 4.2e-103 |
| U-capteurs | 13 / 14, p = 1 | 40 / 20, p = 0.013 | 29 / 16, p = 0.072 | 29 / 14, p = 0.032 | — |
| U-tout | 4 / 2, p = 0.69 | 6 / 0, p = 0.031 | 4 / 0, p = 0.12 | 5 / 0, p = 0.062 | — |

## Balayage de la latence (MPC de D, N = 20, 6 itérations)

| latence (ms) | V compensée | V non compensée | U-modele compensée | U-modele non compensée |
|---|---|---|---|---|
| 0 | 92.9 [91.1-94.3] | 92.9 [91.1-94.3] | 64.2 [61.2-67.1] | 64.2 [61.2-67.1] |
| 40 | 93.1 [91.4-94.5] | 93.0 [91.2-94.4] | 62.1 [59.1-65.1] | 62.2 [59.2-65.2] |
| 80 | 92.1 [90.3-93.6] | 91.4 [89.5-93.0] | 65.3 [62.3-68.2] | 64.1 [61.1-67.0] |
| 160 | 90.0 [88.0-91.7] | 87.6 [85.4-89.5] | 63.4 [60.4-66.3] | 54.8 [51.7-57.9] |
| 320 | 81.9 [79.4-84.2] | 11.2 [9.4-13.3] | 52.4 [49.3-55.5] | 1.8 [1.1-2.8] |
