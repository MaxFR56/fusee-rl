# Volet F (borne a posteriori) — tableau final : borne a posteriori et taux de succès rapportés aux épisodes faisables

Mêmes 1 000 épisodes appariés par batterie que D/E (graine de test 20261203 + indice). **Faisable** : une trajectoire réussie a été exécutée dans le simulateur sur cet épisode (n'importe quelle méthode, oracle privilégié ou MPPI à modèle exact). **Impossible** : certificat physique (freinage vertical maximal insuffisant, ou relaxation convexe infaisable). **Indéterminé** : ni l'un ni l'autre. Sources : `experiences/resultats_f/oracle/*.npz`, npz de D, E, F.

## 1. Borne a posteriori (perfect foresight) par batterie

| batterie | faisables | impossibles | indéterminés | preuves : méthodes D/E | cascade priv. | MPC priv. | MPPI exact (réussis / tentés) |
|---|---|---|---|---|---|---|---|
| N | 1000 | 0 | 0 | 1000 | 997 | 1000 | 0 / 0 |
| V | 1000 | 0 | 0 | 988 | 796 | 966 | 4 / 6 |
| U-etats | 820 | 43 | 137 | 798 | 500 | 756 | 2 / 146 |
| U-vent | 746 | 0 | 254 | 295 | 63 | 238 | 311 / 596 |
| U-modele | 972 | 0 | 28 | 795 | 603 | 808 | 23 / 61 |
| U-capteurs | 992 | 0 | 8 | 220 | 823 | 971 | 7 / 15 |
| U-tout | 285 | 16 | 699 | 15 | 29 | 118 | 141 / 840 |

## 2. Taux de succès : brut et rapporté aux épisodes faisables

Cellule : **succès / faisables** en % [IC de Wilson 95 %] ; entre parenthèses le taux brut sur 1 000. Si tous les indéterminés étaient faisables, le taux / faisables serait plus bas : borne basse = succès / (1 000 − impossibles), donnée dans `tableau.json`.

| batterie (faisables) | cascade PID (D) | cascade PID réglée CMA-ES | cascade CMA-ES + références | LQR (D) | LQR + intégrale | guidage ZEM/ZEV (D) | MPC iLQR (D) | MPC + coût terminal LQR | MPC + références réglées (transfert) | MPPI (échantillonnage) | politique amortie 48×48 (E) | PPO affinage (E) | PPO de zéro (E) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| N (1000) | **98.9** [98.0-99.4] (98.9) | **99.7** [99.1-99.9] (99.7) | **100.0** [99.6-100.0] (100.0) | **99.0** [98.2-99.5] (99.0) | **99.1** [98.3-99.5] (99.1) | **95.0** [93.5-96.2] (95.0) | **100.0** [99.6-100.0] (100.0) | **100.0** [99.6-100.0] (100.0) | **100.0** [99.6-100.0] (100.0) | **100.0** [99.6-100.0] (100.0) | **100.0** [99.6-100.0] (100.0) | **100.0** [99.6-100.0] (100.0) | **93.0** [91.2-94.4] (93.0) |
| V (1000) | **69.2** [66.3-72.0] (69.2) | **86.5** [84.2-88.5] (86.5) | **95.9** [94.5-97.0] (95.9) | **74.3** [71.5-76.9] (74.3) | **80.2** [77.6-82.6] (80.2) | **49.7** [46.6-52.8] (49.7) | **92.9** [91.1-94.3] (92.9) | **93.3** [91.6-94.7] (93.3) | **96.5** [95.2-97.5] (96.5) | **82.2** [79.7-84.4] (82.2) | **92.3** [90.5-93.8] (92.3) | **91.6** [89.7-93.2] (91.6) | **66.3** [63.3-69.2] (66.3) |
| U-etats (820) | **54.4** [51.0-57.8] (44.6) | **68.3** [65.0-71.4] (56.0) | **58.3** [54.9-61.6] (47.8) | **46.2** [42.8-49.6] (37.9) | **42.3** [39.0-45.7] (34.7) | **13.7** [11.5-16.2] (11.2) | **89.0** [86.7-91.0] (73.0) | **90.1** [87.9-92.0] (73.9) | **68.8** [65.5-71.9] (56.4) | **83.2** [80.5-85.6] (68.2) | **88.3** [85.9-90.3] (72.4) | **88.8** [86.4-90.8] (72.8) | **42.0** [38.6-45.4] (34.4) |
| U-vent (746) | **7.9** [6.2-10.1] (5.9) | **9.9** [8.0-12.3] (7.4) | **18.6** [16.0-21.6] (13.9) | **6.6** [5.0-8.6] (4.9) | **9.0** [7.1-11.2] (6.7) | **2.9** [2.0-4.4] (2.2) | **17.6** [15.0-20.5] (13.1) | **17.6** [15.0-20.5] (13.1) | **16.4** [13.9-19.2] (12.2) | **9.7** [7.7-12.0] (7.2) | **16.5** [14.0-19.3] (12.3) | **16.6** [14.1-19.5] (12.4) | **2.4** [1.5-3.8] (1.8) |
| U-modele (972) | **33.8** [30.9-36.9] (32.9) | **32.2** [29.3-35.2] (31.3) | **57.8** [54.7-60.9] (56.2) | **15.4** [13.3-17.8] (15.0) | **38.3** [35.3-41.4] (37.2) | **18.6** [16.3-21.2] (18.1) | **66.0** [63.0-69.0] (64.2) | **65.0** [62.0-68.0] (63.2) | **66.6** [63.5-69.5] (64.7) | **49.5** [46.4-52.6] (48.1) | **69.9** [66.9-72.7] (67.9) | **69.7** [66.7-72.5] (67.7) | **29.1** [26.3-32.0] (28.3) |
| U-capteurs (992) | **4.9** [3.8-6.5] (4.9) | **5.5** [4.3-7.1] (5.5) | **10.1** [8.4-12.1] (10.0) | **7.6** [6.1-9.4] (7.5) | **10.2** [8.5-12.2] (10.1) | **3.8** [2.8-5.2] (3.8) | **9.1** [7.4-11.0] (9.0) | **8.4** [6.8-10.3] (8.3) | **9.5** [7.8-11.5] (9.4) | **6.5** [5.1-8.2] (6.4) | **9.0** [7.3-10.9] (8.9) | **8.6** [7.0-10.5] (8.5) | **7.4** [5.9-9.2] (7.3) |
| U-tout (285) | **0.0** [0.0-1.3] (0.0) | **0.0** [0.0-1.3] (0.0) | **0.0** [0.0-1.3] (0.0) | **0.0** [0.0-1.3] (0.0) | **0.0** [0.0-1.3] (0.0) | **0.0** [0.0-1.3] (0.0) | **1.4** [0.5-3.6] (0.4) | **1.8** [0.8-4.0] (0.5) | **1.1** [0.4-3.0] (0.3) | **0.4** [0.1-2.0] (0.1) | **2.1** [1.0-4.5] (0.6) | **2.8** [1.4-5.4] (0.8) | **0.0** [0.0-1.3] (0.0) |

## 3. Pourquoi les échecs : décomposition (MPC iLQR et cascade de D)

Échecs faisables attribués par ablation d'information sur les MÊMES épisodes : **estimation/capteurs** = réussi avec l'état vrai (paramètres nominaux) ; **modèle/perturbations** = raté avec l'état vrai mais réussi avec état vrai + paramètres vrais + perturbation exacte À L'INSTANT (oracle privilégié) ; **structure / anticipation** (horizon, saturations, références, logique de toucher, réglage, et connaissance des rafales FUTURES que seul le MPPI à modèle exact possède) = raté même avec l'état, les paramètres et la perturbation présente exacts. En % des 1 000 épisodes.

| batterie | contrôleur | succès | impossible | indéterminé | faisable : estimation | faisable : modèle/pert. | faisable : structure / anticipation |
|---|---|---|---|---|---|---|---|
| N | MPC | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| N | cascade | 98.9 | 0.0 | 0.0 | 0.8 | 0.0 | 0.3 |
| V | MPC | 92.9 | 0.0 | 0.0 | 2.8 | 1.7 | 2.6 |
| V | cascade | 69.2 | 0.0 | 0.0 | 10.3 | 5.0 | 15.5 |
| U-etats | MPC | 73.0 | 4.3 | 13.7 | 2.9 | 2.4 | 3.7 |
| U-etats | cascade | 44.6 | 4.3 | 13.7 | 6.3 | 5.1 | 26.0 |
| U-vent | MPC | 13.1 | 0.0 | 25.4 | 4.2 | 12.8 | 44.5 |
| U-vent | cascade | 5.9 | 0.0 | 25.4 | 1.7 | 2.4 | 64.6 |
| U-modele | MPC | 64.2 | 0.0 | 2.8 | 7.9 | 18.4 | 6.7 |
| U-modele | cascade | 32.9 | 0.0 | 2.8 | 9.2 | 24.2 | 30.9 |
| U-capteurs | MPC | 9.0 | 0.0 | 0.8 | 85.9 | 2.3 | 2.0 |
| U-capteurs | cascade | 4.9 | 0.0 | 0.8 | 72.7 | 7.9 | 13.7 |
| U-tout | MPC | 0.4 | 1.6 | 69.9 | 3.3 | 9.7 | 15.1 |
| U-tout | cascade | 0.0 | 1.6 | 69.9 | 1.1 | 2.4 | 25.0 |

## 4. McNemar apparié (nouvelles méthodes de F contre D)

| batterie | méthode | contre | méthode seule réussit | référence seule réussit | p |
|---|---|---|---|---|---|
| N | MPC + références réglées (transfert) | MPC iLQR (D) | 0 | 0 | 1 |
| N | cascade PID réglée CMA-ES | cascade PID (D) | 8 | 0 | 0.0078 |
| N | cascade CMA-ES + références | cascade PID (D) | 11 | 0 | 0.00098 |
| N | LQR + intégrale | LQR (D) | 6 | 5 | 1 |
| N | MPC + coût terminal LQR | MPC iLQR (D) | 0 | 0 | 1 |
| N | MPPI (échantillonnage) | MPC iLQR (D) | 0 | 0 | 1 |
| N | cascade PID réglée CMA-ES | MPC iLQR (D) | 0 | 3 | 0.25 |
| N | cascade CMA-ES + références | MPC iLQR (D) | 0 | 0 | 1 |
| N | LQR + intégrale | MPC iLQR (D) | 0 | 9 | 0.0039 |
| V | MPC + références réglées (transfert) | MPC iLQR (D) | 53 | 17 | 1.9e-05 |
| V | cascade PID réglée CMA-ES | cascade PID (D) | 191 | 18 | 1.1e-37 |
| V | cascade CMA-ES + références | cascade PID (D) | 277 | 10 | 7.4e-69 |
| V | LQR + intégrale | LQR (D) | 115 | 56 | 7.6e-06 |
| V | MPC + coût terminal LQR | MPC iLQR (D) | 8 | 4 | 0.39 |
| V | MPPI (échantillonnage) | MPC iLQR (D) | 13 | 120 | 7.3e-23 |
| V | cascade PID réglée CMA-ES | MPC iLQR (D) | 28 | 92 | 3.8e-09 |
| V | cascade CMA-ES + références | MPC iLQR (D) | 54 | 24 | 0.0009 |
| V | LQR + intégrale | MPC iLQR (D) | 29 | 156 | 3.1e-22 |
| U-etats | MPC + références réglées (transfert) | MPC iLQR (D) | 47 | 213 | 2e-26 |
| U-etats | cascade PID réglée CMA-ES | cascade PID (D) | 139 | 25 | 2.3e-20 |
| U-etats | cascade CMA-ES + références | cascade PID (D) | 155 | 123 | 0.063 |
| U-etats | LQR + intégrale | LQR (D) | 65 | 97 | 0.015 |
| U-etats | MPC + coût terminal LQR | MPC iLQR (D) | 24 | 15 | 0.2 |
| U-etats | MPPI (échantillonnage) | MPC iLQR (D) | 37 | 85 | 1.6e-05 |
| U-etats | cascade PID réglée CMA-ES | MPC iLQR (D) | 23 | 193 | 1.2e-34 |
| U-etats | cascade CMA-ES + références | MPC iLQR (D) | 38 | 290 | 3.5e-49 |
| U-etats | LQR + intégrale | MPC iLQR (D) | 17 | 400 | 4.3e-96 |
| U-vent | MPC + références réglées (transfert) | MPC iLQR (D) | 77 | 86 | 0.53 |
| U-vent | cascade PID réglée CMA-ES | cascade PID (D) | 48 | 33 | 0.12 |
| U-vent | cascade CMA-ES + références | cascade PID (D) | 111 | 31 | 9.2e-12 |
| U-vent | LQR + intégrale | LQR (D) | 42 | 24 | 0.036 |
| U-vent | MPC + coût terminal LQR | MPC iLQR (D) | 24 | 24 | 1 |
| U-vent | MPPI (échantillonnage) | MPC iLQR (D) | 42 | 101 | 8.7e-07 |
| U-vent | cascade PID réglée CMA-ES | MPC iLQR (D) | 38 | 95 | 8.2e-07 |
| U-vent | cascade CMA-ES + références | MPC iLQR (D) | 83 | 75 | 0.58 |
| U-vent | LQR + intégrale | MPC iLQR (D) | 35 | 99 | 2.9e-08 |
| U-modele | MPC + références réglées (transfert) | MPC iLQR (D) | 76 | 71 | 0.74 |
| U-modele | cascade PID réglée CMA-ES | cascade PID (D) | 159 | 175 | 0.41 |
| U-modele | cascade CMA-ES + références | cascade PID (D) | 346 | 113 | 1.5e-28 |
| U-modele | LQR + intégrale | LQR (D) | 254 | 32 | 4.6e-44 |
| U-modele | MPC + coût terminal LQR | MPC iLQR (D) | 17 | 27 | 0.17 |
| U-modele | MPPI (échantillonnage) | MPC iLQR (D) | 43 | 204 | 2.9e-26 |
| U-modele | cascade PID réglée CMA-ES | MPC iLQR (D) | 26 | 355 | 5.8e-75 |
| U-modele | cascade CMA-ES + références | MPC iLQR (D) | 107 | 187 | 3.6e-06 |
| U-modele | LQR + intégrale | MPC iLQR (D) | 64 | 334 | 3.5e-45 |
| U-capteurs | MPC + références réglées (transfert) | MPC iLQR (D) | 60 | 56 | 0.78 |
| U-capteurs | cascade PID réglée CMA-ES | cascade PID (D) | 34 | 28 | 0.53 |
| U-capteurs | cascade CMA-ES + références | cascade PID (D) | 82 | 31 | 1.7e-06 |
| U-capteurs | LQR + intégrale | LQR (D) | 53 | 27 | 0.0049 |
| U-capteurs | MPC + coût terminal LQR | MPC iLQR (D) | 3 | 10 | 0.092 |
| U-capteurs | MPPI (échantillonnage) | MPC iLQR (D) | 21 | 47 | 0.0022 |
| U-capteurs | cascade PID réglée CMA-ES | MPC iLQR (D) | 20 | 55 | 6.5e-05 |
| U-capteurs | cascade CMA-ES + références | MPC iLQR (D) | 57 | 47 | 0.38 |
| U-capteurs | LQR + intégrale | MPC iLQR (D) | 68 | 57 | 0.37 |
| U-tout | MPC + références réglées (transfert) | MPC iLQR (D) | 3 | 4 | 1 |
| U-tout | cascade PID réglée CMA-ES | cascade PID (D) | 0 | 0 | 1 |
| U-tout | cascade CMA-ES + références | cascade PID (D) | 0 | 0 | 1 |
| U-tout | LQR + intégrale | LQR (D) | 0 | 0 | 1 |
| U-tout | MPC + coût terminal LQR | MPC iLQR (D) | 2 | 1 | 1 |
| U-tout | MPPI (échantillonnage) | MPC iLQR (D) | 1 | 4 | 0.38 |
| U-tout | cascade PID réglée CMA-ES | MPC iLQR (D) | 0 | 4 | 0.12 |
| U-tout | cascade CMA-ES + références | MPC iLQR (D) | 0 | 4 | 0.12 |
| U-tout | LQR + intégrale | MPC iLQR (D) | 0 | 4 | 0.12 |

## 5. Reproduction d'un chiffre publié sur son propre banc : Gaudet, Linares & Furfaro 2020 (DR/DV 3 DDL)

| variante | carburant moyen ± σ (kg) | min - max (kg) | succès (‖r‖ < 5 m, ‖v‖ < 2 m/s) | ‖r‖ au sol (m) |
|---|---|---|---|---|
| **publié (tableau 7, 10 000 épisodes)** | **279 ± 14** | **251 - 335** | — | — |
| reference : [2 ; 15] kN, passage 15 m, g_tgo = g (n = 10000) | 241.1 ± 15.4 | 206 - 303 | 100.0 % | 0.01 ± 0.00 |
| sans point de passage (n = 10000) | 230.5 ± 15.1 | 196 - 291 | 100.0 % | 0.01 ± 0.00 |
| 4 moteurs [4 ; 20] kN, passage 15 m (n = 10000) | 242.6 ± 15.3 | 207 - 302 | 100.0 % | 0.02 ± 0.03 |
| passage 15 m, v_f = -1 / -0,5 m/s (n = 10000) | 242.6 ± 15.3 | 208 - 304 | 100.0 % | 0.01 ± 0.00 |
| g_tgo = 0,5 g (n = 10000) | 284.4 ± 22.4 | 240 - 398 | 100.0 % | 0.01 ± 0.00 |
| g_tgo = 0,7 g (n = 10000) | 261.0 ± 17.5 | 223 - 338 | 100.0 % | 0.01 ± 0.00 |
| g_tgo = 1,5 g (n = 10000) | 221.3 ± 16.0 | 186 - 280 | 95.2 % | 0.03 ± 0.16 |
| g_tgo = 2 g (n = 10000) | 187.7 ± 21.2 | 148 - 272 | 2.1 % | 5.46 ± 2.64 |
| Gamma = 1 (n = 10000) | 237.9 ± 15.1 | 203 - 298 | 100.0 % | 0.01 ± 0.00 |
| Gamma = 5 (n = 10000) | 228.5 ± 14.9 | 194 - 286 | 100.0 % | 0.01 ± 0.00 |
