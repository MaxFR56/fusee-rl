# Tableau final — atterrissage localisé du démonstrateur (succès en %)

N = 1 000 épisodes appariés par batterie et par méthode (mêmes états initiaux, mêmes perturbations ; graine de test 20261203 + indice). Crochets : IC de Wilson 95 %. Mêmes estimateur, contraintes et logique de toucher pour toutes les méthodes. Coût ESP32-S3 estimé à 50 MFLOP/s (non mesuré). Détails : `experiences/resultats_g/tableau.md`, `experiences/resultats_g/graines.md`, `experiences/resultats_e/tableau.md`. Régénéré par `make figures`.

| batterie | cascade PID | LQR | guidage ZEM/ZEV | MPC iLQR (idéal, ≈ 320 ms/décision) | MPC embarqué, latence 320 ms | MPC embarqué 2 it., 120 ms | MPC embarqué N = 14, 1 it., 40 ms | amortie 48×48 (E, graine 2) | amortie 48×48, 3 graines (moy. ± é.-t.) | PPO affiné | PPO de zéro |
|---|---|---|---|---|---|---|---|---|---|---|---|
| N (vu) | 98.9 [98.0-99.4] | 99.0 [98.2-99.5] | 95.0 [93.5-96.2] | 100.0 [99.6-100.0] | 100.0 [99.6-100.0] | 100.0 [99.6-100.0] | 100.0 [99.6-100.0] | 100.0 [99.6-100.0] | 100.0 ± 0.0 | 100.0 [99.6-100.0] | 93.0 [91.2-94.4] |
| V (vu) | 69.2 [66.3-72.0] | 74.3 [71.5-76.9] | 49.7 [46.6-52.8] | 92.9 [91.1-94.3] | 81.9 [79.4-84.2] | 88.4 [86.3-90.2] | 91.2 [89.3-92.8] | 92.3 [90.5-93.8] | 92.1 ± 0.1 | 91.6 [89.7-93.2] | 66.3 [63.3-69.2] |
| U-etats (non vu) | 44.6 [41.5-47.7] | 37.9 [34.9-40.9] | 11.2 [9.4-13.3] | 73.0 [70.2-75.7] | 52.6 [49.5-55.7] | 63.5 [60.5-66.4] | 72.0 [69.1-74.7] | 72.4 [69.5-75.1] | 72.4 ± 0.7 | 72.8 [70.0-75.5] | 34.4 [31.5-37.4] |
| U-vent (non vu) | 5.9 [4.6-7.5] | 4.9 [3.7-6.4] | 2.2 [1.5-3.3] | 13.1 [11.1-15.3] | 8.5 [6.9-10.4] | 9.7 [8.0-11.7] | 12.4 [10.5-14.6] | 12.3 [10.4-14.5] | 11.4 ± 0.4 | 12.4 [10.5-14.6] | 1.8 [1.1-2.8] |
| U-modele (non vu) | 32.9 [30.1-35.9] | 15.0 [12.9-17.3] | 18.1 [15.8-20.6] | 64.2 [61.2-67.1] | 52.4 [49.3-55.5] | 59.2 [56.1-62.2] | 68.2 [65.2-71.0] | 67.9 [64.9-70.7] | 66.7 ± 1.0 | 67.7 [64.7-70.5] | 28.3 [25.6-31.2] |
| U-capteurs (non vu) | 4.9 [3.7-6.4] | 7.5 [6.0-9.3] | 3.8 [2.8-5.2] | 9.0 [7.4-10.9] | 6.9 [5.5-8.6] | 7.6 [6.1-9.4] | 7.4 [5.9-9.2] | 8.9 [7.3-10.8] | 8.0 ± 0.5 | 8.5 [6.9-10.4] | 7.3 [5.8-9.1] |
| U-tout (non vu) | 0.0 [0.0-0.4] | 0.0 [0.0-0.4] | 0.0 [0.0-0.4] | 0.4 [0.2-1.0] | 0.0 [0.0-0.4] | 0.2 [0.1-0.7] | 0.1 [0.0-0.6] | 0.6 [0.3-1.3] | 0.4 ± 0.1 | 0.8 [0.4-1.6] | 0.0 [0.0-0.4] |

## Volet F : borne a posteriori, contrôle optimal réglé équitablement, références reproduites

Généré par `experiences/g_figures.py` depuis `experiences/resultats_f/tableau.json` (écrit par `experiences/f_analyse.py`). Détail : `docs/controle_optimal_v2.md`, `experiences/resultats_f/tableau.md`.

### Borne a posteriori (connaissance parfaite du modèle, de l'état et des perturbations futures)

**Faisable** : une trajectoire réussie a été exécutée dans le simulateur sur l'épisode (une méthode quelconque, oracle privilégié ou MPPI à modèle exact). **Impossible** : certificat physique (freinage vertical maximal insuffisant). **Indéterminé** : ni l'un ni l'autre. Borne « dans le modèle » : faisable dans le simulateur, pas forcément en réalité. « Meilleur contrôleur » : parmi les méthodes de D, E et F (`experiences/resultats_f/tableau.json`), sans les MPC embarqués de G ni les politiques de I.

| batterie | faisables | impossibles | indéterminés | meilleur contrôleur réel (succès brut) | succès / faisables |
|---|---|---|---|---|---|
| N | 1000 | 0 | 0 | 100.0 (cascade CMA-ES + réf., MPC, MPC + coût terminal LQR, MPC + références réglées, MPPI, amortie 48×48, PPO affiné) | 100.0 [99.6-100.0] |
| V | 1000 | 0 | 0 | 96.5 (MPC + références réglées) | 96.5 [95.2-97.5] |
| U-etats | 820 | 43 | 137 | 73.9 (MPC + coût terminal LQR) | 90.1 [87.9-92.0] |
| U-vent | 746 | 0 | 254 | 13.9 (cascade CMA-ES + réf.) | 18.6 [16.0-21.6] |
| U-modele | 972 | 0 | 28 | 67.9 (amortie 48×48) | 69.9 [66.9-72.7] |
| U-capteurs | 992 | 0 | 8 | 10.1 (LQR + intégrale) | 10.2 [8.5-12.2] |
| U-tout | 285 | 16 | 699 | 0.8 (PPO affiné) | 2.8 [1.4-5.4] |

### Contrôleurs ajoutés par F (succès brut en %, N = 1 000 appariés, IC de Wilson 95 % sur N et V)

Réglés sur des tirages d'entraînement et de validation (graine 777), jamais sur les graines de test. Mêmes estimateur, contraintes et logique de toucher que D/E.

| batterie | PID réglé CMA-ES | cascade CMA-ES + réf. | LQR + intégrale | MPC + coût terminal LQR | MPC + références réglées | MPPI |
|---|---|---|---|---|---|---|
| N | 99.7 [99.1-99.9] | 100.0 [99.6-100.0] | 99.1 [98.3-99.5] | 100.0 [99.6-100.0] | 100.0 [99.6-100.0] | 100.0 [99.6-100.0] |
| V | 86.5 [84.2-88.5] | 95.9 [94.5-97.0] | 80.2 [77.6-82.6] | 93.3 [91.6-94.7] | 96.5 [95.2-97.5] | 82.2 [79.7-84.4] |
| U-etats | 56.0 | 47.8 | 34.7 | 73.9 | 56.4 | 68.2 |
| U-vent | 7.4 | 13.9 | 6.7 | 13.1 | 12.2 | 7.2 |
| U-modele | 31.3 | 56.2 | 37.2 | 63.2 | 64.7 | 48.1 |
| U-capteurs | 5.5 | 10.0 | 10.1 | 8.3 | 9.4 | 6.4 |
| U-tout | 0.0 | 0.0 | 0.0 | 0.5 | 0.3 | 0.1 |

McNemar apparié (méthode seule / MPC seul, p) : cascade CMA-ES + réf. contre MPC, V : 54 / 24, p = 0.0009 ; cascade CMA-ES + réf. contre MPC, U-etats : 38 / 290, p = 3.5·10⁻⁴⁹ ; MPC + références contre MPC, V : 53 / 17, p = 1.9·10⁻⁵ ; MPC + coût terminal contre MPC, V : 8 / 4, p = 0.39 ; MPPI contre MPC, V : 13 / 120, p = 7.3·10⁻²³.
**Entorse documentée** : présenter « MPC + références » comme une ablation plutôt que comme la méthode principale a été décidé après avoir vu son test sur U-etats.

### Références publiées reproduites

| grandeur reproduite | publié | ce dépôt | source |
|---|---|---|---|
| Açıkmeşe & Ploen 2007 (solveur convexe), ergols | 399,5 kg (lu sur la Fig. 7) | 398,9 kg | `tests/test_reproduction.py` |
| Lee & Lee 2023, cas benchmark (chiffres rapportés par Carradori 2024) | 247,40 kg | 247,0 kg (3 DDL) | `tests/test_reproduction.py` |
| Gaudet, Linares & Furfaro 2020, guidage DR/DV 3 DDL, 10000 épisodes | 279 ± 14 kg | 241 ± 15 kg, 100 % de succès (écart : g_tgo non publié, 0,5-0,7 g donne 261-284 kg) | `experiences/resultats_f/tableau.json` |

Les deux premières lignes (reproductions R1 et R2 de `tests/test_reproduction.py`) testent le **solveur de guidage**, pas le simulateur en boucle fermée.

## Volet H : étage réutilisable de classe CALLISTO (modèle plan), non vu découpé, faisabilité

Généré depuis `experiences/resultats_h/tableau.json` (écrit par `experiences/h_analyse.py`). Succès en % [IC de Wilson 95 %], N = 1 000 épisodes appariés par case (graine 20261303). Protocole figé avant évaluation : `docs/etage.md` §1 ; entorses : §8.

| méthode | vu | U-cardan | U-vent | U-etats | U-poussee | U-modele | U-tout |
|---|---|---|---|---|---|---|---|
| expert E v2 (iLQR) | 97.4 [96.2-98.2] | 95.1 [93.6-96.3] | 78.8 [76.2-81.2] | 59.2 [56.1-62.2] | 0.0 [0.0-0.4] | 87.4 [85.2-89.3] | 0.1 [0.0-0.6] |
| guidage convexe 2 Hz + PD (publié) | 97.5 [96.3-98.3] | 97.3 [96.1-98.1] | 82.7 [80.2-84.9] | 39.5 [36.5-42.6] | 0.0 [0.0-0.4] | 96.0 [94.6-97.0] | 0.0 [0.0-0.4] |
| cascade PID CMA-ES (réglée sur vu) | 99.3 [98.6-99.7] | 30.7 [27.9-33.6] | 97.1 [95.9-98.0] | 71.1 [68.2-73.8] | 100.0 [99.6-100.0] | 96.4 [95.1-97.4] | 65.9 [62.9-68.8] |
| cascade PID CMA-ES (réglée sur E) | 99.6 [99.0-99.8] | 80.8 [78.2-83.1] | 97.1 [95.9-98.0] | 95.1 [93.6-96.3] | 100.0 [99.6-100.0] | 99.1 [98.3-99.5] | 77.4 [74.7-79.9] |
| expert v3 (terminal réglé sur E) | 99.6 [99.0-99.8] | 99.8 [99.3-99.9] | 99.7 [99.1-99.9] | 96.5 [95.2-97.5] | 96.2 [94.8-97.2] | 99.5 [98.8-99.8] | 82.4 [79.9-84.6] |
| politique amortie E (d'origine) | 97.4 [96.2-98.2] | 97.1 [95.9-98.0] | 88.0 [85.8-89.9] | 49.3 [46.2-52.4] | 30.9 [28.1-33.8] | 91.3 [89.4-92.9] | 6.6 [5.2-8.3] |
| amortie élargie (expert v3) | 99.0 [98.2-99.5] | 99.0 [98.2-99.5] | 98.5 [97.5-99.1] | 92.8 [91.0-94.2] | 80.1 [77.5-82.5] | 98.6 [97.7-99.2] | 59.0 [55.9-62.0] |
| amortie élargie retenue (enseignant privilégié v3) | 98.6 [97.7-99.2] | 98.6 [97.7-99.2] | 98.9 [98.0-99.4] | 89.5 [87.4-91.3] | 100.0 [99.6-100.0] | 98.0 [96.9-98.7] | 78.5 [75.8-80.9] |
| épisodes prouvés faisables (oracle), % | 99.9 | 99.9 | 99.7 | 98.0 | 100.0 | 99.7 | 94.3 |
| prouvés impossibles / indéterminés | 0 / 1 | 0 / 1 | 0 / 3 | 0 / 20 | 0 / 0 | 0 / 3 | 0 / 57 |
| retenue, % des faisables | 98.7 | 98.7 | 99.2 | 91.3 | 100.0 | 98.3 | 78.5 |

McNemar (retenue seule / politique d'origine seule) sur U-tout : 721 / 2, p = 1.2·10⁻²¹². Détail et benchmark de Lee & Lee en boucle fermée : `experiences/resultats_h/tableau.md`, `docs/etage.md`.

## Volet I : information (télémètre MTF-01) et robustesse au modèle faux

Généré depuis `experiences/resultats_i/evaluation.json`. Succès en %, N = 1 000 épisodes appariés par case. MPC : [Wilson 95 %] ; politiques : moyenne ± écart-type sur 3 graines (10, 11, 12). « +T » : même tirage que la batterie, avec le télémètre MTF-01 réaliste (portée 8 m ; « +T5 » : 5 m). Détail : `docs/apprentissage_v2.md`, `experiences/resultats_i/tableau.md`.

### Information

| batterie | MPC (D) | politique de G | enrichie (mesure brute + incertitude en entrée) |
|---|---|---|---|
| U-capteurs | 9.0 [7.4-10.9] | 8.0 ± 0.5 | 3.7 ± 3.8 |
| U-capteurs+T5 | 57.0 [53.9-60.0] | 56.6 ± 0.6 | 56.8 ± 0.8 |
| U-capteurs+T | 56.7 [53.6-59.7] | 57.5 ± 0.6 | 57.8 ± 0.6 |
| U-tout | 0.4 [0.2-1.0] | 0.4 ± 0.1 | 0.2 ± 0.2 |
| U-tout+T | 3.7 [2.7-5.1] | 2.8 ± 0.2 | 2.9 ± 0.1 |
| V | 92.9 [91.1-94.3] | 92.1 ± 0.1 | 92.5 ± 0.3 |
| V+T | 93.3 [91.6-94.7] | 91.9 ± 0.2 | 92.5 ± 0.4 |

### Robustesse au modèle faux (randomisation calibrée sur les données du banc)

| batterie | MPC (D) | politique de G | robuste | robuste contre MPC, McNemar p par graine |
|---|---|---|---|---|
| N | 100.0 [99.6-100.0] | 100.0 ± 0.0 | 100.0 ± 0.0 | 1 / 1 / 1 |
| V | 92.9 [91.1-94.3] | 92.1 ± 0.1 | 92.7 ± 0.3 | 0.42 / 1 / 1 |
| U-etats | 73.0 [70.2-75.7] | 72.4 ± 0.7 | 73.1 ± 1.3 | 1 / 0.2 / 0.1 |
| U-vent | 13.1 [11.1-15.3] | 11.4 ± 0.4 | 12.2 ± 0.6 | 0.76 / 0.14 / 0.54 |
| U-modele | 64.2 [61.2-67.1] | 66.7 ± 1.0 | 67.8 ± 0.8 | 2.8·10⁻⁵ / 0.00027 / 0.0051 |
| U-capteurs | 9.0 [7.4-10.9] | 8.0 ± 0.5 | 7.7 ± 0.7 | 0.33 / 0.0059 / 0.00031 |
| U-tout | 0.4 [0.2-1.0] | 0.4 ± 0.1 | 0.6 ± 0.2 | 1 / 1 / 0.22 |

Banc ESP32-S3 (`esp32_bench/`) compilé, **non mesuré** : les temps embarqués restent des estimations à 50 MFLOP/s.
