# Apprentissage v2 : information, robustesse au modèle faux, banc ESP32

Suite de `docs/apprentissage.md` et de `docs/controle_optimal_v2.md`. Code : `fusee_rl/rl/information.py`, `experiences/i_*.py`. Résultats : `experiences/resultats_i/` (`tableau.md`, `evaluation.json`, `brut/`). Figures : `docs/figures/i_information.png`, `docs/figures/i_robuste.png`.

## 0. En bref
- **Le télémètre MTF-01 vaut 49 points sur capteurs dégradés.** Avec le capteur réellement acheté (portée 8 m, bruit réaliste), le succès sur U-capteurs passe de 8,0 à 57,5 % pour la politique amortie (3 graines) et de 9,0 à 56,7 % pour le MPC. McNemar apparié, même tirage avec et sans télémètre : p < 10⁻¹²³ pour chaque contrôleur et chaque graine.
- **L'apprentissage et le MPC gagnent la même chose.** L'information passe par l'estimateur commun. Donner en plus à la politique la mesure brute et l'incertitude du filtre (politique « enrichie ») n'ajoute rien : 57,8 contre 57,5 % (p = 0,25 à 0,74 selon la graine).
- **Les entrées brutes rendent la politique fragile à une panne du capteur** : sans télémètre (U-capteurs), l'enrichie tombe à 3,7 ± 3,8 % (une graine à 0 %), contre 8,0 % pour la politique de G.
- **Ce qui reste à gagner après le télémètre, c'est l'horizontal** : sur U-capteurs+T, 35 % des épisodes finissent hors cible (> 0,5 m, GPS ×3), et presque plus aucun ne bascule ou ne s'écrase (1,6 % au lieu de 35 %).
- **Robustesse au modèle faux** : la randomisation de domaine calibrée sur le banc donne 67,8 ± 0,8 % sur U-modele, contre 64,2 % pour le MPC (p < 0,01 pour chaque graine : 3·10⁻⁵, 3·10⁻⁴, 0,0051) et 66,7 % pour la politique de G (+1,1 point, p = 0,24 à 0,40 par graine : non significatif). V est conservé (92,7 %). **Contrepartie** : sur U-capteurs (sans télémètre), elle fait 7,7 ± 0,7 % contre 9,0 % pour le MPC, significativement moins bien pour 2 graines sur 3 (McNemar p = 0,006 et 3·10⁻⁴ ; p = 0,33 pour la troisième).
- **Banc ESP32-S3** : projet PlatformIO prêt (`esp32_bench/`), compilé pour les deux cartes ; non mesuré sur carte (temps estimés).

## 1. Ce qui a été fait
| expérience | changement par rapport à G (`g_graines.sh`) | identique |
|---|---|---|
| **enrichie** ×3 graines | 32 entrées = 28 de E + hauteur du télémètre (d cos θ / 8 m, 0 si invalide), drapeau de validité, √P_zz du filtre, résidu télémètre − hauteur estimée ; épisodes d'entraînement et de validation avec le MTF-01 réaliste | expert MPC (6 itérations), 48×48 tanh, 2 048 épisodes par collecte, 5 itérations DAgger, 40 + 15 époques, DART 0,05, graines 10/11/12, scénarios d'entraînement 1000 + 50 g + …, sélection sur V graine 777 |
| **robuste** ×3 graines | paramètres des épisodes d'ENTRAÎNEMENT tirés dans les plages du banc (§3) | tout le reste, dont la validation sur V standard |
| batteries **+T** | même tirage que la batterie de base (graine 20261203 + indice), télémètre MTF-01 présent | états, vent, paramètres, bruits |

Télémètre MTF-01 (fiche MicoAir, https://micoair.com/optical_range_sensor_mtf-01/ et manuel https://micoair.com/en/docs/sensors/sensors/mtf-01-sensors) :
- portée 8 m (90 % de réflectivité, 600 lx), 5 m en plein soleil (70 klx) ;
- précision « 4 cm < 2 m, 2 % > 2 m », prise comme 1 σ : σ = max(4 cm, 2 % d) ;
- 100 Hz, 4,5 g. Le simulateur de V garde son bruit idéal de 2 cm.
- Le flux optique n'est valide que si le télémètre l'est : +T rend aussi le flux.
- L'estimateur garde son réglage nominal (2 + 1 cm) : il surestime la précision du télémètre au-delà de 1,5 m. Même filtre pour tous les contrôleurs.

## 2. Information (U-capteurs, U-tout)
Succès (%), N = 1 000 épisodes appariés par case. MPC : [Wilson 95 %]. Politiques : moyenne ± écart-type des 3 graines, [Wilson sur les 3 000 épisodes regroupés].

| batterie | MPC (D) | politique de G | enrichie |
|---|---|---|---|
| U-capteurs (sans télémètre) | 9,0 [7,4-10,9] | 8,0 ± 0,5 [7,1-9,0] | 3,7 ± 3,8 [3,1-4,4] |
| U-capteurs + MTF-01, 5 m | 57,0 [53,9-60,0] | 56,6 ± 0,6 [54,9-58,4] | 56,8 ± 0,8 [55,0-58,6] |
| U-capteurs + MTF-01, 8 m | 56,7 [53,6-59,7] | 57,5 ± 0,6 [55,7-59,3] | 57,8 ± 0,6 [56,1-59,6] |
| U-tout (sans) | 0,4 [0,2-1,0] | 0,4 ± 0,1 | 0,2 ± 0,2 |
| U-tout + MTF-01 | 3,7 [2,7-5,1] | 2,8 ± 0,2 [2,3-3,5] | 2,9 ± 0,1 [2,3-3,5] |
| V (télémètre idéal) | 92,9 [91,1-94,3] | 92,1 ± 0,1 | 92,5 ± 0,3 |
| V + MTF-01 réaliste | 93,3 [91,6-94,7] | 91,9 ± 0,2 | 92,5 ± 0,4 |
| *référence F : MPC, état vrai* | *95,2* | | |

McNemar exact apparié (« seul avec / seul sans », p) :
- **avec contre sans télémètre, même contrôleur** :
  - U-capteurs : MPC 492 / 15 (p = 10⁻¹²⁴) ; G 500-518 / 12-16 ; enrichie 508-578 / 0-11 ; p < 10⁻¹²³ partout ;
  - U-tout : MPC 36 / 3 (p = 4·10⁻⁸) ; politiques 24-29 / 0-3 (p ≤ 5·10⁻⁵).
- **enrichie contre G, même graine** : U-capteurs+T p = 0,74 / 0,67 / 0,25 ; V+T p = 0,08 / 1 / 0,17 ; U-capteurs p = 5·10⁻²³ / 0,32 / 6·10⁻⁷ (l'enrichie y est pire).
- **G contre MPC sur U-capteurs+T** : p = 0,07 / 0,89 / 0,30 (égalité).

Lecture :
- 5 m ou 8 m de portée donnent la même chose : ce qui compte, ce sont les derniers mètres.
- Le reste de l'écart à 95 % (état vrai) est horizontal : classes d'échec sur U-capteurs+T (MPC) : hors cible 35,5 %, basculement 1,6 %, écrasement 0 %. Sur U-capteurs : 42,7 / 32,9 / 2,0 %. Le flux optique donne la vitesse, pas la position ; le GPS ×3 laisse ≈ 1 m d'erreur. Prochain capteur utile : un repère visuel de la cible ou un GPS RTK.
- U-tout reste < 4 % : le vent fort et les départs non vus y dominent (pertes de contrôle 46 %).
- L'enrichie imite le même MPC, qui n'utilise pas l'incertitude : elle n'a donc rien de plus à apprendre de σ_z. Sa chute sans télémètre est un défaut de couverture : à l'entraînement, le drapeau vaut toujours 1 sous 8 m. Une parade (non testée) : couper le télémètre au hasard pendant DAgger.

## 3. Robustesse au modèle faux (randomisation de domaine calibrée sur le banc)
Plages fixées le 22/11 **avant toute évaluation sur U-*** à partir de `donnees/` seulement (`information.PLAGES_BANC`, union avec les plages de V) :

| paramètre | V | entraînement « robuste » | source (donnees/) |
|---|---|---|---|
| τ moteur | 20-45 ms | **17-55 ms** | poussée en cage, 230 transitions : 5ᵉ-95ᵉ centiles 17,7-54,5 ms |
| retard moteur | 5-20 ms | **2-30 ms** | régime : 5ᵉ centile 1,3 ms ; poussée : 75ᵉ centile 40,7 ms moins 8-15 ms de filtre NAU7802 |
| retard servo | 8-30 ms | **8-35 ms** | 13 ms (sim_fidele) et 17 ms (ajustement) commande → tête ; 23 ms décision → tête + marge de lecture |
| vitesse max du cardan | 4,56-7,93 rad/s | **3,69-7,93** | borne basse × 0,81 (ST3025 en charge 9,4 rad/s / fiche 11,6) |
| k_T | ±8 % | **±12 %** | rms 4,5 %, cage −1 à −3,6 %, DShot +3-4 % |

Non élargis, faute de mesure au banc : masse, CdG, inerties, facteurs coaxiaux, état de charge. Or U-modele décale justement la masse (+15/−10 %), la poussée d'un rotor (−15 %) et la charge (20-40 %), et va plus loin sur les actionneurs (τ ×1,5 jusqu'à 67 ms, retard servo ×2 jusqu'à 60 ms, vitesse servo ×0,7). La randomisation ne couvre donc qu'une partie de U-modele.

| batterie | MPC (D) | G (3 graines) | robuste (3 graines) | robuste contre G, p par graine | robuste contre MPC, p par graine |
|---|---|---|---|---|---|
| N | 100,0 | 100,0 | 100,0 | 1 | 1 |
| V | 92,9 [91,1-94,3] | 92,1 ± 0,1 | 92,7 ± 0,3 | 0,83 / 0,049 / 0,21 | 0,42 / 1 / 1 |
| U-etats | 73,0 [70,2-75,7] | 72,4 ± 0,7 | 73,1 ± 1,3 | — | — |
| U-vent | 13,1 [11,1-15,3] | 11,4 ± 0,4 | 12,2 ± 0,6 | — | — |
| **U-modele** | 64,2 [61,2-67,1] | 66,7 ± 1,0 | **67,8 ± 0,8** [66,1-69,4] | 0,40 / 0,30 / 0,24 | **3·10⁻⁵ / 3·10⁻⁴ / 5·10⁻³** |
| U-capteurs | 9,0 [7,4-10,9] | 8,0 ± 0,5 | 7,7 ± 0,7 | 0,32 (regroupé) | — |
| U-tout | 0,4 | 0,4 ± 0,1 | 0,6 ± 0,2 | 0,39 (regroupé) | — |

Graines robustes sur U-modele : 68,6 / 67,7 / 67,0 % ; G : 67,7 / 66,7 / 65,8 %. McNemar regroupé contre G : p = 0,06.
**Conclusion honnête : la politique amortie bat le MPC sur le modèle faux (+3,6 points, significatif pour chaque graine) ; la randomisation calibrée sur le banc ajoute ≈ 1 point, sans preuve statistique.** L'essentiel de la robustesse vient déjà de l'observateur de perturbation et de la couverture large de V.

## 4. Banc ESP32-S3 (`esp32_bench/`)
- PlatformIO, Arduino-ESP32 2.x (ESP-IDF 4.4), -O2 ; environnements `esp32s3_devkit` (DEV-KIT N8R8) et `freenove_s3` (Freenove ESP32-S3-WROOM).
- Mesures (chaque appel chronométré par `esp_timer` et par le compteur de cycles ; médiane, p99) :
  - politique 48×48 : 10 000 appels ;
  - `gemv` 64×64 et 128×128 ;
  - `matmul` 16×16 ;
  - passe de Riccati d'iLQR complète (n_x = 16, n_u = 4, N = 20) ;
  - vérification numérique des sorties de la politique.
- `lire_mesure.py` vérifie la politique contre numpy et recalcule les temps du MPC au débit mesuré. Il écrit `experiences/resultats_i/esp32_mesure.json`. Il a été testé sur une ligne synthétique (écart 3·10⁻⁷), sans écrire le fichier.
- **Compilation vérifiée** : RAM statique 141 984 o (43 %), flash 293 877 o (8,8 %). **Aucune mesure réelle** : les 0,17 ms et 320 ms restent des estimations à 50 MFLOP/s.

## 5. Hygiène et entorses
- Aucun réglage sur les batteries de test ; sélection d'itération sur V de validation (777) ; plages du banc fixées avant toute évaluation U-*. Évaluation unique après gel.
- Variantes +T : ce sont de **nouvelles** batteries (télémètre présent), évaluées une fois. Elles ne remplacent pas U-capteurs.
- Confusion assumée : l'enrichie est entraînée avec le bruit réaliste, la politique de G avec le bruit idéal. Évaluées sur les mêmes batteries +T, elles font jeu égal ; l'effet de l'entrée est donc nul ou faible.
- Arrêts mémoire (limite de 6 Go) : 4 entraînements ont été tués à l'itération 4-5. Cause : `amortissement.entrainer` capture le jeu de données dans la fonction compilée, ce qui le recopie à chaque appel. Correctif : `information.entrainer`, même calcul avec les données passées en argument, plus `jax.clear_caches()`. Ces runs ont été relancés en entier avec les mêmes graines. robuste_g10 et g11 ont fini avec l'ancienne fonction (même calcul). Aucun résultat d'un run interrompu n'est utilisé.
- Paramètres : tous les calculs ont chargé la version versionnée de `params/` et ont démarré après le gel des paramètres, qui ne sont lus qu'au démarrage.
- McNemar regroupé contre le MPC (3 000 paires) : les issues du MPC y sont répétées 3 fois, ce qui le rend trop optimiste. On cite les p **par graine**.
- GPU non déterministe : ±1 point (l'expert sur V+T a donné 92,8 puis 92,6 % à deux relances identiques).

## 6. Conclusions
- Avec le télémètre de 4,5 g réellement acheté, le succès sur capteurs dégradés passe de 8 à 57 %, pour le MPC comme pour la politique apprise : ce qui manque, c'est l'information, pas l'algorithme.
- Donner à la politique la mesure brute n'ajoute rien quand l'expert ne s'en sert pas, et la rend fragile à la panne du capteur (8 → 4 %).
- Sur un modèle faux, la politique amortie fait mieux que le MPC qu'elle imite : 67,8 contre 64,2 % (p < 0,01 pour chacune des 3 graines).
- Figures : `docs/figures/i_information.png`, `docs/figures/i_robuste.png`.

## 7. Refaire
```bash
experiences/i_campagne.sh          # 6 entraînements (3 en parallèle, ≈ 2-3 h RTX 5090) puis évaluation (≈ 30 min)
.venv/bin/python experiences/i_evaluation.py   # relit les npz déjà calculés, recalcule Wilson / McNemar, tableau.md
.venv/bin/python experiences/i_figures.py      # figures, sans GPU
pio run -d esp32_bench                         # compilation du banc ; flasher et lire : esp32_bench/README.md
```
