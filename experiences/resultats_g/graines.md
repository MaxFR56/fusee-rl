# Politique amortie 48×48 — trois graines d'entraînement indépendantes

Procédure DAgger de E (`experiences/e_amortie.py --cache 48,48 --n_ep 2048 --iters 5 --epochs0 40 --epochs 15`, 5 itérations au lieu de 8 pour tenir dans 8 Go de mémoire), graines 10, 11, 12 : chaque graine collecte ses propres démonstrations du MPC (graines d'entraînement 1000 + 50 g + …), sélection de l'itération sur V de validation (graine 777), évaluation sur les batteries de test de D. La 48×48 de E (graine 2) avait repris les données de la 64×64 : elle est rapportée à part.

| batterie | MPC (D) | 48×48 de E (graine 2) | graine 10 | graine 11 | graine 12 | moyenne ± écart-type (3 graines) | étendue |
|---|---|---|---|---|---|---|---|
| N | 100.0 [99.6-100.0] | 100.0 [99.6-100.0] | 100.0 [99.6-100.0] | 100.0 [99.6-100.0] | 100.0 [99.6-100.0] | 100.0 ± 0.0 | 100.0-100.0 |
| V | 92.9 [91.1-94.3] | 92.3 [90.5-93.8] | 92.2 [90.4-93.7] | 92.0 [90.2-93.5] | 92.2 [90.4-93.7] | 92.1 ± 0.1 | 92.0-92.2 |
| U-etats | 73.0 [70.2-75.7] | 72.4 [69.5-75.1] | 72.4 [69.5-75.1] | 73.1 [70.3-75.8] | 71.7 [68.8-74.4] | 72.4 ± 0.7 | 71.7-73.1 |
| U-vent | 13.1 [11.1-15.3] | 12.3 [10.4-14.5] | 11.6 [9.8-13.7] | 10.9 [9.1-13.0] | 11.6 [9.8-13.7] | 11.4 ± 0.4 | 10.9-11.6 |
| U-modele | 64.2 [61.2-67.1] | 67.9 [64.9-70.7] | 67.7 [64.7-70.5] | 66.7 [63.7-69.6] | 65.8 [62.8-68.7] | 66.7 ± 1.0 | 65.8-67.7 |
| U-capteurs | 9.0 [7.4-10.9] | 8.9 [7.3-10.8] | 7.5 [6.0-9.3] | 8.5 [6.9-10.4] | 7.9 [6.4-9.7] | 8.0 ± 0.5 | 7.5-8.5 |
| U-tout | 0.4 [0.2-1.0] | 0.6 [0.3-1.3] | 0.4 [0.2-1.0] | 0.5 [0.2-1.2] | 0.4 [0.2-1.0] | 0.4 ± 0.1 | 0.4-0.5 |

## McNemar de chaque graine contre le MPC de D (graine seule / MPC seul, p)

| batterie | amortie48_g10 | amortie48_g11 | amortie48_g12 |
|---|---|---|---|
| N | 0 / 0, p = 1 | 0 / 0, p = 1 | 0 / 0, p = 1 |
| V | 10 / 17, p = 0.25 | 11 / 20, p = 0.15 | 11 / 18, p = 0.26 |
| U-etats | 29 / 35, p = 0.53 | 32 / 31, p = 1 | 31 / 44, p = 0.17 |
| U-vent | 37 / 52, p = 0.14 | 30 / 52, p = 0.02 | 40 / 55, p = 0.15 |
| U-modele | 68 / 33, p = 0.00064 | 60 / 35, p = 0.013 | 60 / 44, p = 0.14 |
| U-capteurs | 7 / 22, p = 0.0081 | 6 / 11, p = 0.33 | 8 / 19, p = 0.052 |
| U-tout | 3 / 3, p = 1 | 4 / 3, p = 1 | 2 / 2, p = 1 |
