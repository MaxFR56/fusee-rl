# Volet E (apprentissage) — tableau final (toutes méthodes, mêmes 1 000 épisodes appariés par batterie, graine de test 20261203 + indice)

Succès en % [IC de Wilson 95 %] ; grandeurs au toucher sur les épisodes avec contact ; violations : part des épisodes avec au moins une violation (θ > 35°, θ > 10° sous 1 m, cône, ‖v‖ > 8 m/s). Sources : `experiences/resultats_d/brut`, `experiences/resultats_e/brut`.

| batterie | cascade PID | LQR | guidage ZEM/ZEV | MPC iLQR | amortie DAgger 64×64 | amortie DAgger 48×48 (embarquable) | PPO affinage (KL) | PPO de zéro |
|---|---|---|---|---|---|---|---|---|
| N | 98.9 [98.0-99.4] | 99.0 [98.2-99.5] | 95.0 [93.5-96.2] | 100.0 [99.6-100.0] | 100.0 [99.6-100.0] | 100.0 [99.6-100.0] | 100.0 [99.6-100.0] | 93.0 [91.2-94.4] |
| V | 69.2 [66.3-72.0] | 74.3 [71.5-76.9] | 49.7 [46.6-52.8] | 92.9 [91.1-94.3] | 92.2 [90.4-93.7] | 92.3 [90.5-93.8] | 91.6 [89.7-93.2] | 66.3 [63.3-69.2] |
| U-etats | 44.6 [41.5-47.7] | 37.9 [34.9-40.9] | 11.2 [9.4-13.3] | 73.0 [70.2-75.7] | 73.3 [70.5-75.9] | 72.4 [69.5-75.1] | 72.8 [70.0-75.5] | 34.4 [31.5-37.4] |
| U-vent | 5.9 [4.6-7.5] | 4.9 [3.7-6.4] | 2.2 [1.5-3.3] | 13.1 [11.1-15.3] | 12.9 [11.0-15.1] | 12.3 [10.4-14.5] | 12.4 [10.5-14.6] | 1.8 [1.1-2.8] |
| U-modele | 32.9 [30.1-35.9] | 15.0 [12.9-17.3] | 18.1 [15.8-20.6] | 64.2 [61.2-67.1] | 68.8 [65.9-71.6] | 67.9 [64.9-70.7] | 67.7 [64.7-70.5] | 28.3 [25.6-31.2] |
| U-capteurs | 4.9 [3.7-6.4] | 7.5 [6.0-9.3] | 3.8 [2.8-5.2] | 9.0 [7.4-10.9] | 8.4 [6.8-10.3] | 8.9 [7.3-10.8] | 8.5 [6.9-10.4] | 7.3 [5.8-9.1] |
| U-tout | 0.0 [0.0-0.4] | 0.0 [0.0-0.4] | 0.0 [0.0-0.4] | 0.4 [0.2-1.0] | 0.4 [0.2-1.0] | 0.6 [0.3-1.3] | 0.8 [0.4-1.6] | 0.0 [0.0-0.4] |

## Détail par batterie

| batterie | méthode | succès % | XY méd. (m) | XY p95 (m) | \|v_z\| moy. (m/s) | v_xy moy. (m/s) | incl. moy. (°) | ≥ 1 violation % | J moyen |
|---|---|---|---|---|---|---|---|---|---|
| N | cascade PID | 98.9 | 0.20 | 0.39 | 0.53 | 0.08 | 1.6 | 12 | 11.5 |
| N | LQR | 99.0 | 0.09 | 0.19 | 0.55 | 0.03 | 1.0 | 17 | 12.3 |
| N | guidage ZEM/ZEV | 95.0 | 0.19 | 0.33 | 0.51 | 0.11 | 2.0 | 25 | 22.0 |
| N | MPC iLQR | 100.0 | 0.17 | 0.29 | 0.52 | 0.10 | 1.0 | 11 | 8.8 |
| N | amortie DAgger 64×64 | 100.0 | 0.17 | 0.30 | 0.53 | 0.10 | 1.0 | 11 | 8.8 |
| N | amortie DAgger 48×48 (embarquable) | 100.0 | 0.17 | 0.29 | 0.53 | 0.10 | 1.0 | 11 | 8.8 |
| N | PPO affinage (KL) | 100.0 | 0.18 | 0.30 | 0.53 | 0.10 | 1.0 | 11 | 8.8 |
| N | PPO de zéro | 93.0 | 0.31 | 0.51 | 0.63 | 0.18 | 0.9 | 16 | 18.4 |
| V | cascade PID | 69.2 | 0.25 | 0.88 | 0.56 | 0.34 | 2.9 | 34 | 91.1 |
| V | LQR | 74.3 | 0.28 | 0.74 | 0.50 | 0.11 | 1.9 | 38 | 137.1 |
| V | guidage ZEM/ZEV | 49.7 | 0.27 | 10.00 | 0.70 | 0.90 | 4.4 | 55 | 281.9 |
| V | MPC iLQR | 92.9 | 0.19 | 0.42 | 0.50 | 0.12 | 1.9 | 13 | 21.6 |
| V | amortie DAgger 64×64 | 92.2 | 0.19 | 0.43 | 0.50 | 0.11 | 2.0 | 12 | 19.5 |
| V | amortie DAgger 48×48 (embarquable) | 92.3 | 0.19 | 0.43 | 0.50 | 0.11 | 1.9 | 13 | 19.4 |
| V | PPO affinage (KL) | 91.6 | 0.20 | 0.45 | 0.50 | 0.11 | 2.0 | 12 | 20.1 |
| V | PPO de zéro | 66.3 | 0.35 | 0.73 | 0.58 | 0.16 | 1.5 | 33 | 47.3 |
| U-etats | cascade PID | 44.6 | 0.30 | 20.16 | 1.39 | 1.33 | 7.1 | 76 | 953.6 |
| U-etats | LQR | 37.9 | 0.35 | 19.12 | 1.49 | 1.27 | 9.5 | 95 | 744.3 |
| U-etats | guidage ZEM/ZEV | 11.2 | 14.11 | 35.29 | 2.87 | 3.28 | 15.4 | 85 | 2024.1 |
| U-etats | MPC iLQR | 73.0 | 0.21 | 18.62 | 1.19 | 0.89 | 5.8 | 64 | 625.6 |
| U-etats | amortie DAgger 64×64 | 73.3 | 0.21 | 18.55 | 1.20 | 0.85 | 5.9 | 65 | 608.6 |
| U-etats | amortie DAgger 48×48 (embarquable) | 72.4 | 0.20 | 18.50 | 1.17 | 0.85 | 6.3 | 68 | 592.6 |
| U-etats | PPO affinage (KL) | 72.8 | 0.21 | 18.56 | 1.21 | 0.86 | 6.0 | 65 | 607.0 |
| U-etats | PPO de zéro | 34.4 | 0.40 | 18.82 | 1.45 | 1.09 | 8.3 | 90 | 535.4 |
| U-vent | cascade PID | 5.9 | 0.55 | 6.73 | 0.55 | 0.89 | 10.9 | 95 | 263.1 |
| U-vent | LQR | 4.9 | 0.80 | 6.29 | 0.40 | 0.38 | 11.2 | 92 | 253.8 |
| U-vent | guidage ZEM/ZEV | 2.2 | 3.11 | 14.24 | 1.24 | 1.85 | 13.9 | 91 | 695.7 |
| U-vent | MPC iLQR | 13.1 | 0.24 | 0.58 | 0.43 | 0.28 | 6.1 | 78 | 117.2 |
| U-vent | amortie DAgger 64×64 | 12.9 | 0.25 | 0.72 | 0.41 | 0.27 | 6.3 | 82 | 121.9 |
| U-vent | amortie DAgger 48×48 (embarquable) | 12.3 | 0.27 | 0.69 | 0.41 | 0.28 | 7.0 | 79 | 116.7 |
| U-vent | PPO affinage (KL) | 12.4 | 0.26 | 0.82 | 0.42 | 0.26 | 6.2 | 81 | 120.3 |
| U-vent | PPO de zéro | 1.8 | 0.65 | 2.29 | 0.56 | 0.46 | 6.6 | 92 | 170.6 |
| U-modele | cascade PID | 32.9 | 0.35 | 6.24 | 0.82 | 1.02 | 5.5 | 62 | 385.9 |
| U-modele | LQR | 15.0 | 0.65 | 5.78 | 0.67 | 0.53 | 4.4 | 79 | 353.2 |
| U-modele | guidage ZEM/ZEV | 18.1 | 1.40 | 12.15 | 1.56 | 1.78 | 8.5 | 78 | 576.6 |
| U-modele | MPC iLQR | 64.2 | 0.20 | 0.91 | 0.55 | 0.30 | 3.8 | 36 | 133.5 |
| U-modele | amortie DAgger 64×64 | 68.8 | 0.21 | 0.84 | 0.53 | 0.26 | 3.3 | 31 | 83.4 |
| U-modele | amortie DAgger 48×48 (embarquable) | 67.9 | 0.21 | 0.83 | 0.54 | 0.26 | 3.5 | 33 | 79.6 |
| U-modele | PPO affinage (KL) | 67.7 | 0.21 | 0.89 | 0.54 | 0.28 | 3.5 | 31 | 91.3 |
| U-modele | PPO de zéro | 28.3 | 0.53 | 1.42 | 0.55 | 0.24 | 3.0 | 64 | 98.2 |
| U-capteurs | cascade PID | 4.9 | 0.71 | 1.86 | 1.35 | 0.52 | 6.1 | 82 | 181.0 |
| U-capteurs | LQR | 7.5 | 0.79 | 2.09 | 1.14 | 0.32 | 4.7 | 81 | 314.2 |
| U-capteurs | guidage ZEM/ZEV | 3.8 | 0.86 | 10.39 | 1.49 | 1.12 | 8.5 | 83 | 357.1 |
| U-capteurs | MPC iLQR | 9.0 | 0.73 | 1.58 | 1.12 | 0.28 | 4.8 | 78 | 124.5 |
| U-capteurs | amortie DAgger 64×64 | 8.4 | 0.73 | 1.62 | 1.11 | 0.26 | 4.6 | 77 | 122.0 |
| U-capteurs | amortie DAgger 48×48 (embarquable) | 8.9 | 0.73 | 1.58 | 1.12 | 0.26 | 4.5 | 78 | 120.7 |
| U-capteurs | PPO affinage (KL) | 8.5 | 0.74 | 1.63 | 1.10 | 0.27 | 4.6 | 76 | 121.8 |
| U-capteurs | PPO de zéro | 7.3 | 0.81 | 1.76 | 1.10 | 0.27 | 3.2 | 77 | 122.7 |
| U-tout | cascade PID | 0.0 | 11.63 | 24.50 | 3.05 | 2.82 | 22.8 | 100 | 1018.4 |
| U-tout | LQR | 0.0 | 14.49 | 20.93 | 3.68 | 3.16 | 26.4 | 100 | 699.5 |
| U-tout | guidage ZEM/ZEV | 0.0 | 16.94 | 30.13 | 4.88 | 3.68 | 30.6 | 96 | 1284.5 |
| U-tout | MPC iLQR | 0.4 | 3.20 | 20.71 | 2.92 | 2.34 | 19.6 | 99 | 708.2 |
| U-tout | amortie DAgger 64×64 | 0.4 | 1.74 | 20.72 | 2.75 | 2.20 | 19.1 | 99 | 743.6 |
| U-tout | amortie DAgger 48×48 (embarquable) | 0.6 | 1.38 | 19.92 | 2.62 | 2.06 | 18.5 | 99 | 680.0 |
| U-tout | PPO affinage (KL) | 0.8 | 1.60 | 20.71 | 2.65 | 2.12 | 18.6 | 99 | 751.1 |
| U-tout | PPO de zéro | 0.0 | 15.29 | 20.75 | 5.00 | 3.94 | 31.0 | 100 | 491.2 |

## McNemar apparié (politique apprise contre chaque référence)

| batterie | politique | contre | politique seule réussit | référence seule réussit | p |
|---|---|---|---|---|---|
| N | amortie DAgger 64×64 | MPC iLQR | 0 | 0 | 1 |
| N | amortie DAgger 64×64 | cascade PID | 11 | 0 | 0.00098 |
| N | amortie DAgger 64×64 | LQR | 10 | 0 | 0.002 |
| N | amortie DAgger 64×64 | guidage ZEM/ZEV | 50 | 0 | 1.8e-15 |
| N | amortie DAgger 64×64 | amortie DAgger 48×48 (embarquable) | 0 | 0 | 1 |
| N | amortie DAgger 64×64 | PPO affinage (KL) | 0 | 0 | 1 |
| N | amortie DAgger 64×64 | PPO de zéro | 70 | 0 | 1.7e-21 |
| N | amortie DAgger 48×48 (embarquable) | MPC iLQR | 0 | 0 | 1 |
| N | amortie DAgger 48×48 (embarquable) | cascade PID | 11 | 0 | 0.00098 |
| N | amortie DAgger 48×48 (embarquable) | LQR | 10 | 0 | 0.002 |
| N | amortie DAgger 48×48 (embarquable) | guidage ZEM/ZEV | 50 | 0 | 1.8e-15 |
| N | amortie DAgger 48×48 (embarquable) | PPO affinage (KL) | 0 | 0 | 1 |
| N | amortie DAgger 48×48 (embarquable) | PPO de zéro | 70 | 0 | 1.7e-21 |
| N | PPO affinage (KL) | MPC iLQR | 0 | 0 | 1 |
| N | PPO affinage (KL) | cascade PID | 11 | 0 | 0.00098 |
| N | PPO affinage (KL) | LQR | 10 | 0 | 0.002 |
| N | PPO affinage (KL) | guidage ZEM/ZEV | 50 | 0 | 1.8e-15 |
| N | PPO affinage (KL) | PPO de zéro | 70 | 0 | 1.7e-21 |
| N | PPO de zéro | MPC iLQR | 0 | 70 | 1.7e-21 |
| N | PPO de zéro | cascade PID | 5 | 64 | 4.1e-14 |
| N | PPO de zéro | LQR | 10 | 70 | 3.2e-12 |
| N | PPO de zéro | guidage ZEM/ZEV | 47 | 67 | 0.075 |
| V | amortie DAgger 64×64 | MPC iLQR | 7 | 14 | 0.19 |
| V | amortie DAgger 64×64 | cascade PID | 246 | 16 | 4.3e-54 |
| V | amortie DAgger 64×64 | LQR | 207 | 28 | 6.3e-35 |
| V | amortie DAgger 64×64 | guidage ZEM/ZEV | 441 | 16 | 7.4e-109 |
| V | amortie DAgger 64×64 | amortie DAgger 48×48 (embarquable) | 10 | 11 | 1 |
| V | amortie DAgger 64×64 | PPO affinage (KL) | 9 | 3 | 0.15 |
| V | amortie DAgger 64×64 | PPO de zéro | 277 | 18 | 8.8e-61 |
| V | amortie DAgger 48×48 (embarquable) | MPC iLQR | 11 | 17 | 0.34 |
| V | amortie DAgger 48×48 (embarquable) | cascade PID | 246 | 15 | 5.2e-55 |
| V | amortie DAgger 48×48 (embarquable) | LQR | 205 | 25 | 2.4e-36 |
| V | amortie DAgger 48×48 (embarquable) | guidage ZEM/ZEV | 443 | 17 | 2.7e-108 |
| V | amortie DAgger 48×48 (embarquable) | PPO affinage (KL) | 15 | 8 | 0.21 |
| V | amortie DAgger 48×48 (embarquable) | PPO de zéro | 277 | 17 | 1.1e-61 |
| V | PPO affinage (KL) | MPC iLQR | 6 | 19 | 0.015 |
| V | PPO affinage (KL) | cascade PID | 240 | 16 | 1.9e-52 |
| V | PPO affinage (KL) | LQR | 201 | 28 | 1.9e-33 |
| V | PPO affinage (KL) | guidage ZEM/ZEV | 437 | 18 | 1.7e-105 |
| V | PPO affinage (KL) | PPO de zéro | 271 | 18 | 3.9e-59 |
| V | PPO de zéro | MPC iLQR | 14 | 280 | 2e-65 |
| V | PPO de zéro | cascade PID | 141 | 170 | 0.11 |
| V | PPO de zéro | LQR | 122 | 202 | 1e-05 |
| V | PPO de zéro | guidage ZEM/ZEV | 292 | 126 | 2.8e-16 |
| U-etats | amortie DAgger 64×64 | MPC iLQR | 31 | 28 | 0.79 |
| U-etats | amortie DAgger 64×64 | cascade PID | 299 | 12 | 6.9e-73 |
| U-etats | amortie DAgger 64×64 | LQR | 369 | 15 | 1.8e-89 |
| U-etats | amortie DAgger 64×64 | guidage ZEM/ZEV | 624 | 3 | 1.5e-181 |
| U-etats | amortie DAgger 64×64 | amortie DAgger 48×48 (embarquable) | 30 | 21 | 0.26 |
| U-etats | amortie DAgger 64×64 | PPO affinage (KL) | 11 | 6 | 0.33 |
| U-etats | amortie DAgger 64×64 | PPO de zéro | 398 | 9 | 4.8e-105 |
| U-etats | amortie DAgger 48×48 (embarquable) | MPC iLQR | 31 | 37 | 0.54 |
| U-etats | amortie DAgger 48×48 (embarquable) | cascade PID | 291 | 13 | 1.5e-69 |
| U-etats | amortie DAgger 48×48 (embarquable) | LQR | 358 | 13 | 1.4e-88 |
| U-etats | amortie DAgger 48×48 (embarquable) | guidage ZEM/ZEV | 615 | 3 | 7.2e-179 |
| U-etats | amortie DAgger 48×48 (embarquable) | PPO affinage (KL) | 23 | 27 | 0.67 |
| U-etats | amortie DAgger 48×48 (embarquable) | PPO de zéro | 390 | 10 | 2.1e-101 |
| U-etats | PPO affinage (KL) | MPC iLQR | 30 | 32 | 0.9 |
| U-etats | PPO affinage (KL) | cascade PID | 294 | 12 | 1.8e-71 |
| U-etats | PPO affinage (KL) | LQR | 364 | 15 | 4.7e-88 |
| U-etats | PPO affinage (KL) | guidage ZEM/ZEV | 619 | 3 | 4.6e-180 |
| U-etats | PPO affinage (KL) | PPO de zéro | 392 | 8 | 1.2e-104 |
| U-etats | PPO de zéro | MPC iLQR | 10 | 396 | 3.7e-103 |
| U-etats | PPO de zéro | cascade PID | 100 | 202 | 4.4e-09 |
| U-etats | PPO de zéro | LQR | 115 | 150 | 0.037 |
| U-etats | PPO de zéro | guidage ZEM/ZEV | 272 | 40 | 1.5e-43 |
| U-vent | amortie DAgger 64×64 | MPC iLQR | 48 | 50 | 0.92 |
| U-vent | amortie DAgger 64×64 | cascade PID | 99 | 29 | 3.8e-10 |
| U-vent | amortie DAgger 64×64 | LQR | 105 | 25 | 7.4e-13 |
| U-vent | amortie DAgger 64×64 | guidage ZEM/ZEV | 120 | 13 | 7.3e-23 |
| U-vent | amortie DAgger 64×64 | amortie DAgger 48×48 (embarquable) | 43 | 37 | 0.58 |
| U-vent | amortie DAgger 64×64 | PPO affinage (KL) | 20 | 15 | 0.5 |
| U-vent | amortie DAgger 64×64 | PPO de zéro | 121 | 10 | 2.3e-25 |
| U-vent | amortie DAgger 48×48 (embarquable) | MPC iLQR | 39 | 47 | 0.45 |
| U-vent | amortie DAgger 48×48 (embarquable) | cascade PID | 95 | 31 | 9.6e-09 |
| U-vent | amortie DAgger 48×48 (embarquable) | LQR | 99 | 25 | 1.3e-11 |
| U-vent | amortie DAgger 48×48 (embarquable) | guidage ZEM/ZEV | 115 | 14 | 6.5e-21 |
| U-vent | amortie DAgger 48×48 (embarquable) | PPO affinage (KL) | 34 | 35 | 1 |
| U-vent | amortie DAgger 48×48 (embarquable) | PPO de zéro | 114 | 9 | 2.7e-24 |
| U-vent | PPO affinage (KL) | MPC iLQR | 39 | 46 | 0.52 |
| U-vent | PPO affinage (KL) | cascade PID | 95 | 30 | 4.7e-09 |
| U-vent | PPO affinage (KL) | LQR | 101 | 26 | 1.2e-11 |
| U-vent | PPO affinage (KL) | guidage ZEM/ZEV | 116 | 14 | 3.6e-21 |
| U-vent | PPO affinage (KL) | PPO de zéro | 115 | 9 | 1.4e-24 |
| U-vent | PPO de zéro | MPC iLQR | 9 | 122 | 1.9e-26 |
| U-vent | PPO de zéro | cascade PID | 11 | 52 | 1.7e-07 |
| U-vent | PPO de zéro | LQR | 14 | 45 | 6.5e-05 |
| U-vent | PPO de zéro | guidage ZEM/ZEV | 15 | 19 | 0.61 |
| U-modele | amortie DAgger 64×64 | MPC iLQR | 72 | 26 | 3.7e-06 |
| U-modele | amortie DAgger 64×64 | cascade PID | 372 | 13 | 1.4e-92 |
| U-modele | amortie DAgger 64×64 | LQR | 553 | 15 | 2.8e-142 |
| U-modele | amortie DAgger 64×64 | guidage ZEM/ZEV | 518 | 11 | 2.4e-137 |
| U-modele | amortie DAgger 64×64 | amortie DAgger 48×48 (embarquable) | 44 | 35 | 0.37 |
| U-modele | amortie DAgger 64×64 | PPO affinage (KL) | 28 | 17 | 0.14 |
| U-modele | amortie DAgger 64×64 | PPO de zéro | 434 | 29 | 8.3e-94 |
| U-modele | amortie DAgger 48×48 (embarquable) | MPC iLQR | 70 | 33 | 0.00034 |
| U-modele | amortie DAgger 48×48 (embarquable) | cascade PID | 366 | 16 | 1.5e-87 |
| U-modele | amortie DAgger 48×48 (embarquable) | LQR | 548 | 19 | 5.4e-136 |
| U-modele | amortie DAgger 48×48 (embarquable) | guidage ZEM/ZEV | 508 | 10 | 8.3e-136 |
| U-modele | amortie DAgger 48×48 (embarquable) | PPO affinage (KL) | 36 | 34 | 0.9 |
| U-modele | amortie DAgger 48×48 (embarquable) | PPO de zéro | 427 | 31 | 3.8e-90 |
| U-modele | PPO affinage (KL) | MPC iLQR | 64 | 29 | 0.00037 |
| U-modele | PPO affinage (KL) | cascade PID | 365 | 17 | 3.3e-86 |
| U-modele | PPO affinage (KL) | LQR | 543 | 16 | 3.8e-138 |
| U-modele | PPO affinage (KL) | guidage ZEM/ZEV | 509 | 13 | 4.4e-132 |
| U-modele | PPO affinage (KL) | PPO de zéro | 424 | 30 | 3.4e-90 |
| U-modele | PPO de zéro | MPC iLQR | 40 | 399 | 1.5e-75 |
| U-modele | PPO de zéro | cascade PID | 143 | 189 | 0.013 |
| U-modele | PPO de zéro | LQR | 217 | 84 | 1e-14 |
| U-modele | PPO de zéro | guidage ZEM/ZEV | 212 | 110 | 1.4e-08 |
| U-capteurs | amortie DAgger 64×64 | MPC iLQR | 9 | 15 | 0.31 |
| U-capteurs | amortie DAgger 64×64 | cascade PID | 60 | 25 | 0.00019 |
| U-capteurs | amortie DAgger 64×64 | LQR | 60 | 51 | 0.45 |
| U-capteurs | amortie DAgger 64×64 | guidage ZEM/ZEV | 71 | 25 | 2.9e-06 |
| U-capteurs | amortie DAgger 64×64 | amortie DAgger 48×48 (embarquable) | 7 | 12 | 0.36 |
| U-capteurs | amortie DAgger 64×64 | PPO affinage (KL) | 13 | 14 | 1 |
| U-capteurs | amortie DAgger 64×64 | PPO de zéro | 54 | 43 | 0.31 |
| U-capteurs | amortie DAgger 48×48 (embarquable) | MPC iLQR | 13 | 14 | 1 |
| U-capteurs | amortie DAgger 48×48 (embarquable) | cascade PID | 63 | 23 | 1.9e-05 |
| U-capteurs | amortie DAgger 48×48 (embarquable) | LQR | 62 | 48 | 0.21 |
| U-capteurs | amortie DAgger 48×48 (embarquable) | guidage ZEM/ZEV | 75 | 24 | 2.8e-07 |
| U-capteurs | amortie DAgger 48×48 (embarquable) | PPO affinage (KL) | 17 | 13 | 0.58 |
| U-capteurs | amortie DAgger 48×48 (embarquable) | PPO de zéro | 57 | 41 | 0.13 |
| U-capteurs | PPO affinage (KL) | MPC iLQR | 10 | 15 | 0.42 |
| U-capteurs | PPO affinage (KL) | cascade PID | 60 | 24 | 0.00011 |
| U-capteurs | PPO affinage (KL) | LQR | 60 | 50 | 0.39 |
| U-capteurs | PPO affinage (KL) | guidage ZEM/ZEV | 69 | 22 | 8.2e-07 |
| U-capteurs | PPO affinage (KL) | PPO de zéro | 52 | 40 | 0.25 |
| U-capteurs | PPO de zéro | MPC iLQR | 41 | 58 | 0.11 |
| U-capteurs | PPO de zéro | cascade PID | 60 | 36 | 0.018 |
| U-capteurs | PPO de zéro | LQR | 53 | 55 | 0.92 |
| U-capteurs | PPO de zéro | guidage ZEM/ZEV | 63 | 28 | 0.00031 |
| U-tout | amortie DAgger 64×64 | MPC iLQR | 2 | 2 | 1 |
| U-tout | amortie DAgger 64×64 | cascade PID | 4 | 0 | 0.12 |
| U-tout | amortie DAgger 64×64 | LQR | 4 | 0 | 0.12 |
| U-tout | amortie DAgger 64×64 | guidage ZEM/ZEV | 4 | 0 | 0.12 |
| U-tout | amortie DAgger 64×64 | amortie DAgger 48×48 (embarquable) | 2 | 4 | 0.69 |
| U-tout | amortie DAgger 64×64 | PPO affinage (KL) | 1 | 5 | 0.22 |
| U-tout | amortie DAgger 64×64 | PPO de zéro | 4 | 0 | 0.12 |
| U-tout | amortie DAgger 48×48 (embarquable) | MPC iLQR | 4 | 2 | 0.69 |
| U-tout | amortie DAgger 48×48 (embarquable) | cascade PID | 6 | 0 | 0.031 |
| U-tout | amortie DAgger 48×48 (embarquable) | LQR | 6 | 0 | 0.031 |
| U-tout | amortie DAgger 48×48 (embarquable) | guidage ZEM/ZEV | 6 | 0 | 0.031 |
| U-tout | amortie DAgger 48×48 (embarquable) | PPO affinage (KL) | 2 | 4 | 0.69 |
| U-tout | amortie DAgger 48×48 (embarquable) | PPO de zéro | 6 | 0 | 0.031 |
| U-tout | PPO affinage (KL) | MPC iLQR | 5 | 1 | 0.22 |
| U-tout | PPO affinage (KL) | cascade PID | 8 | 0 | 0.0078 |
| U-tout | PPO affinage (KL) | LQR | 8 | 0 | 0.0078 |
| U-tout | PPO affinage (KL) | guidage ZEM/ZEV | 8 | 0 | 0.0078 |
| U-tout | PPO affinage (KL) | PPO de zéro | 8 | 0 | 0.0078 |
| U-tout | PPO de zéro | MPC iLQR | 0 | 4 | 0.12 |
| U-tout | PPO de zéro | cascade PID | 0 | 0 | 1 |
| U-tout | PPO de zéro | LQR | 0 | 0 | 1 |
| U-tout | PPO de zéro | guidage ZEM/ZEV | 0 | 0 | 1 |

## Classes d'échec (% des épisodes)

| batterie | méthode | perte de contrôle | écrasé | basculé | délai | hors cible | trop dur | incliné / rotation |
|---|---|---|---|---|---|---|---|---|
| N | cascade PID | 0.4 | 0.1 | 0.1 | 0.0 | 0.5 | 0.0 | 0.0 |
| N | LQR | 0.0 | 0.0 | 0.0 | 0.1 | 0.0 | 0.0 | 0.9 |
| N | guidage ZEM/ZEV | 0.1 | 0.2 | 1.1 | 0.0 | 0.2 | 3.3 | 0.1 |
| N | MPC iLQR | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| N | amortie DAgger 64×64 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| N | amortie DAgger 48×48 (embarquable) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| N | PPO affinage (KL) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| N | PPO de zéro | 0.0 | 0.0 | 0.1 | 0.0 | 5.7 | 1.2 | 0.0 |
| V | cascade PID | 7.3 | 1.9 | 4.4 | 0.1 | 7.9 | 6.2 | 3.0 |
| V | LQR | 5.5 | 0.3 | 1.1 | 2.9 | 13.2 | 0.8 | 1.9 |
| V | guidage ZEM/ZEV | 7.4 | 8.1 | 13.6 | 4.9 | 4.8 | 8.7 | 2.8 |
| V | MPC iLQR | 0.3 | 0.1 | 0.6 | 0.0 | 2.1 | 1.3 | 2.7 |
| V | amortie DAgger 64×64 | 0.2 | 0.0 | 0.5 | 0.0 | 2.5 | 1.4 | 3.2 |
| V | amortie DAgger 48×48 (embarquable) | 0.2 | 0.0 | 0.6 | 0.0 | 2.8 | 1.1 | 3.0 |
| V | PPO affinage (KL) | 0.2 | 0.0 | 0.5 | 0.0 | 2.9 | 1.8 | 3.0 |
| V | PPO de zéro | 2.9 | 0.0 | 1.4 | 4.3 | 21.0 | 3.9 | 0.2 |
| U-etats | cascade PID | 21.1 | 17.7 | 4.0 | 3.3 | 4.2 | 3.5 | 1.6 |
| U-etats | LQR | 32.4 | 14.6 | 5.1 | 4.0 | 4.0 | 0.5 | 1.5 |
| U-etats | guidage ZEM/ZEV | 44.2 | 24.3 | 5.3 | 12.1 | 1.0 | 1.3 | 0.6 |
| U-etats | MPC iLQR | 6.0 | 15.1 | 1.6 | 0.1 | 0.9 | 0.8 | 2.5 |
| U-etats | amortie DAgger 64×64 | 4.8 | 14.9 | 1.9 | 0.5 | 1.0 | 0.8 | 2.8 |
| U-etats | amortie DAgger 48×48 (embarquable) | 5.3 | 14.5 | 2.3 | 0.5 | 1.4 | 0.8 | 2.8 |
| U-etats | PPO affinage (KL) | 5.1 | 14.9 | 2.3 | 0.4 | 1.1 | 0.8 | 2.6 |
| U-etats | PPO de zéro | 35.9 | 11.8 | 2.8 | 2.5 | 10.8 | 1.6 | 0.2 |
| U-vent | cascade PID | 27.5 | 4.1 | 32.0 | 5.5 | 10.3 | 5.8 | 8.9 |
| U-vent | LQR | 15.9 | 0.2 | 30.3 | 17.2 | 20.2 | 3.7 | 7.6 |
| U-vent | guidage ZEM/ZEV | 23.5 | 18.0 | 30.1 | 9.4 | 7.0 | 3.3 | 6.5 |
| U-vent | MPC iLQR | 8.5 | 0.1 | 10.5 | 38.6 | 4.0 | 9.3 | 15.9 |
| U-vent | amortie DAgger 64×64 | 8.8 | 0.1 | 11.6 | 38.8 | 4.8 | 8.3 | 14.7 |
| U-vent | amortie DAgger 48×48 (embarquable) | 7.1 | 0.0 | 17.3 | 30.3 | 4.8 | 9.2 | 19.0 |
| U-vent | PPO affinage (KL) | 8.7 | 0.0 | 10.8 | 37.4 | 6.0 | 9.7 | 15.0 |
| U-vent | PPO de zéro | 48.2 | 0.1 | 2.7 | 41.3 | 4.7 | 1.1 | 0.1 |
| U-modele | cascade PID | 13.3 | 9.6 | 18.0 | 0.5 | 8.7 | 9.7 | 7.3 |
| U-modele | LQR | 12.3 | 4.2 | 11.6 | 11.0 | 40.6 | 1.4 | 3.9 |
| U-modele | guidage ZEM/ZEV | 18.6 | 20.2 | 25.3 | 4.3 | 5.7 | 4.0 | 3.8 |
| U-modele | MPC iLQR | 5.9 | 1.4 | 6.4 | 1.5 | 5.2 | 4.4 | 11.0 |
| U-modele | amortie DAgger 64×64 | 1.9 | 1.2 | 5.5 | 3.2 | 5.6 | 5.0 | 8.8 |
| U-modele | amortie DAgger 48×48 (embarquable) | 1.4 | 1.4 | 5.9 | 2.5 | 5.9 | 4.8 | 10.2 |
| U-modele | PPO affinage (KL) | 1.3 | 1.3 | 6.1 | 2.9 | 5.8 | 5.3 | 9.6 |
| U-modele | PPO de zéro | 9.9 | 0.3 | 8.0 | 8.4 | 39.4 | 3.4 | 2.3 |
| U-capteurs | cascade PID | 7.2 | 4.2 | 38.5 | 2.5 | 31.7 | 9.6 | 1.4 |
| U-capteurs | LQR | 3.0 | 3.0 | 31.2 | 9.3 | 40.5 | 4.3 | 1.2 |
| U-capteurs | guidage ZEM/ZEV | 6.2 | 12.4 | 35.4 | 6.0 | 27.1 | 7.5 | 1.6 |
| U-capteurs | MPC iLQR | 0.4 | 2.0 | 32.9 | 6.7 | 42.7 | 5.9 | 0.4 |
| U-capteurs | amortie DAgger 64×64 | 0.1 | 1.6 | 33.0 | 7.2 | 42.1 | 6.8 | 0.8 |
| U-capteurs | amortie DAgger 48×48 (embarquable) | 0.0 | 1.7 | 33.1 | 8.1 | 42.4 | 5.4 | 0.4 |
| U-capteurs | PPO affinage (KL) | 0.1 | 2.3 | 33.8 | 5.1 | 43.0 | 6.6 | 0.6 |
| U-capteurs | PPO de zéro | 2.0 | 0.9 | 27.0 | 11.0 | 44.5 | 7.2 | 0.1 |
| U-tout | cascade PID | 59.0 | 17.1 | 13.9 | 5.9 | 3.5 | 0.6 | 0.0 |
| U-tout | LQR | 72.0 | 12.5 | 7.2 | 6.8 | 1.3 | 0.2 | 0.0 |
| U-tout | guidage ZEM/ZEV | 70.9 | 19.9 | 5.2 | 3.5 | 0.5 | 0.0 | 0.0 |
| U-tout | MPC iLQR | 47.9 | 13.7 | 9.9 | 20.0 | 6.4 | 0.9 | 0.8 |
| U-tout | amortie DAgger 64×64 | 41.8 | 13.9 | 10.7 | 23.5 | 7.9 | 1.3 | 0.5 |
| U-tout | amortie DAgger 48×48 (embarquable) | 40.5 | 13.8 | 12.5 | 23.3 | 7.8 | 0.7 | 0.8 |
| U-tout | PPO affinage (KL) | 42.1 | 13.8 | 11.7 | 21.9 | 8.2 | 1.0 | 0.5 |
| U-tout | PPO de zéro | 80.3 | 10.9 | 1.5 | 6.6 | 0.7 | 0.0 | 0.0 |
