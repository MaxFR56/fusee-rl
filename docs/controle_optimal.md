# Contrôle optimal d'atterrissage du démonstrateur : baselines et MPC

Code : `fusee_rl/controle/` ; scripts rejouables : `experiences/d_*.py` ; résultats : `experiences/resultats_d/` ; figures : `docs/figures/d_*.png`. Simulateur : `fusee_rl/env.py` (`env.step` utilisé tel quel, aucune modification). Paramètres : `params/fusee_params.json`. Périmètre : **le démonstrateur (fusée TVC de 1,29 kg)**. L'étage de classe CALLISTO est traité dans `docs/etage.md`, hormis les reproductions convexes 3 DDL R1/R2 transformées en tests (§8).

## 1. Chaîne commune à toutes les méthodes (mêmes observations, mêmes contraintes)
| brique | contenu | fichier |
|---|---|---|
| estimateur | Kalman linéaire 100 Hz, 7 états (p, v, biais baro) ; prédiction par l'accéléromètre tourné par l'AHRS ; mises à jour GPS (10 Hz, retard 100 ms compensé au 1er ordre), baro, télémètre et flux optique (valides sous 8 m et 30° d'inclinaison) ; attitude = AHRS, ω = gyro, cardan = codeurs, régimes = ESC ; paramètres de bruit **nominaux** (le filtre ne connaît pas les tirages) | `estimateur.py` |
| mixeur | (T, M_z) → gaz haut/bas par inversion exacte du modèle moteur nominal (tension mesurée) | `commun.py` |
| roulis | PI sur ω_z (le cap n'importe pas) : M_z = −I_zz (8 ω_z + 16 ∫ω_z), borné à 0,03 N·m (≈ ±10 % de régime) ; l'intégrale compense le déséquilibre des couples d'hélices | `commun.py` |
| référence de la tâche | vitesse horizontale −k (p_xy) saturée à **2 m/s** ; profil de descente v_z = −min(3 m/s, √(0,4² + 2·2·(h − 0,6))) ; on ne descend pas hors d'un cône h ≥ tan 55°·‖p_xy‖ (on se rapproche d'abord) ni, sous 3 m, si ‖v_xy‖ > 1,5 m/s ; inclinaison limitée à **25°** (contrainte : 35°), 10° sous 1,2 m | `commun.py` |
| toucher | sous 4 cm (hauteur estimée) : ralenti à 0,6 m g, cardan **figé** ; coupure à l'arrêt de la descente estimée, après 0,4 s, ou sur **choc** détecté par l'accéléromètre (excès de force spécifique > 1,5 g sous 2 m) | `baselines.py` |

Les seuils de la tâche (2 m/s, 25°, cône 55°) ont été choisis sur la batterie V : au-delà, les moments aérodynamiques de la descente culot en avant (fiche de paramètres : instable) saturent le cardan (`docs/modele.md` §8).

## 2. Baselines (`fusee_rl/controle/baselines.py`)
1. **Cascade PID** — ce qu'on mettrait sur l'ESP32 : PI de vitesse (k_v = 2,2 / 2,2 / 3,0 s⁻¹, k_i = 0,4 / 0,4 / 1,2 s⁻²) → vecteur poussée m(a + g) → PD d'attitude en axes corps (70 s⁻², 14 s⁻¹) → angle de cardan par inversion du moment TVC (M = r_piv × T a(δ)) → mixeur. ≈ 440 FLOP par décision.
2. **LQR** à état complet du vol stationnaire (`fusee_rl/lqr.py` : modèle linéarisé 18 états + registres du retard servo, 100 Hz), même référence (erreur de position saturée à 2 m, vitesse verticale suivie), gaz d'équilibre recalculés à la tension mesurée, roulis par le PI commun.
3. **Guidage polynomial publié ZEM/ZEV** (énergie minimale, D'Souza 1997 ; forme d'Apollo) : a = 6 ZEM/t_go² − 2 ZEV/t_go vers un point 1 m au-dessus de la cible à v_f = −0,4 m/s, puis phase terminale verticale (cascade). t_go = max(t_go optimal de la quartique de D'Souza, durée cinématique à 1,5 m/s). Le t_go d'énergie minimale seul (Γ = 0-2) donne des descentes de 10-12 m en 2,5 s que la poussée ne peut pas freiner (essais : 41 % de pertes de contrôle sur N) : la borne cinématique est nécessaire. Aucune contrainte (inclinaison, cône) n'est prise en compte par la loi, seulement par la boucle d'attitude.

## 3. MPC non linéaire par iLQR (`fusee_rl/controle/mpc.py`)
- **Modèle de prédiction** (paramètres nominaux) : s (16) = [p, v, q, ω, δ, T] ; c (4) = [δx_c, δy_c, T_c, M_z]. Corps rigide 6 DDL, poussée au pivot, **actionneurs lents dans le modèle** : δ̇ = sat_v((sat(δ_c) − δ)/(τ_servo + retard)) (35 ms, 364 °/s), Ṫ = (T_c − T)/(τ_m + retard ESC) (40 ms) ; traînée de quantité de mouvement des hélices (le terme qui crée le mode instable +2 s⁻¹) ; **perturbations d'accélération linéaire et angulaire estimées en ligne** (d̂, filtrées à τ = 1 s, MPC sans décalage comme EmboRockETH) : elles absorbent vent, balourd, erreurs de poussée et aéro absente du modèle. RK4, pas de 40 ms.
- **Coût** (moindres carrés, Gauss-Newton) : même référence que les baselines (vitesses horizontale et verticale, petite position), inclinaison, ω, cardan, poussée ; **pénalité sur (δ_c − δ)** (vitesse demandée au servo) qui supprime le battement bang-bang du cardan ; contraintes molles : inclinaison ≤ θ_max(h), sol (seulement loin de la cible : le modèle n'a pas de sol et le contact est l'objectif) ; bornes dures sur la commande (iLQR avec écrêtage et gains annulés en butée) ; coût terminal ×5.
- **Résolution** : horizon **N = 20 pas (0,8 s)**, **6 itérations iLQR** par appel, recherche linéaire sur 5 pas en parallèle, régularisation de Levenberg adaptative ; démarrage à chaud par décalage ; première solution initialisée par un déroulé de la cascade sur le modèle (le stationnaire à commande constante diverge : balourd + mode instable). Résolution à **25 Hz** ; entre deux résolutions, retour d'état à 100 Hz par les gains de Riccati de l'iLQR (u = ū + K (s − s̄)).
- **Logique de modes** : mode drone (consigne de position p_ref, même coût avec la référence de vitesse vers p_ref) → bouton → mode atterrissage, sans réinitialisation (même solution démarrée à chaud, même boucle) ; idem pour les baselines.

## 4. Évaluation (`fusee_rl/controle/evaluation.py`, `experiences/d_campagne.py`)
- Batteries (distributions au §4.1) : **N** (paramètres nominaux, sans vent ; capteurs bruités), **V** (vu : états, paramètres tirés dans les plages de la fiche de paramètres, vent 0-4 m/s), non vus pris un par un **U-etats**, **U-vent** (5-8 m/s, σ 1-2 m/s, rafale 3 m/s), **U-modele** (masse +15 % / −10 %, CdG ±15 mm et 5 mm latéral, inertie ±25 %, k_T ±12 % et un moteur −15 %, τ_m ×1,5 et +20 ms, retard servo ×2, vitesse servo −30 %, jeu 0,5°, SoC 20-40 %), **U-capteurs** (GPS ×3, biais IMU ×3, dérive baro 1 m, **pas de télémètre ni de flux**), **U-tout**.
- **N = 1 000 épisodes par batterie et par contrôleur, appariés** (graine maîtresse de test 20261203 + indice de batterie), t_max = 30 s, 2 s d'observation après le contact. Succès : ‖p_xy‖ ≤ 0,5 m, |v_z| ≤ 1 m/s, ‖v_xy‖ ≤ 0,3 m/s, θ ≤ 5°, ‖ω‖ ≤ 0,5 rad/s, ni écrasement ni basculement. Grandeurs au toucher : état 10 ms avant le premier contact. IC de Wilson (succès), bootstrap 2 000 (moyennes), McNemar exact apparié.
- Écarts aux distributions du §4.1 : coupure GPS de 2 s et effet de sol non implémentés ; inertie tirée à ±15 % (simulateur) au lieu de ±10 % ; vent « vu » à turbulence σ ≤ W/4.

### 4.1 Distributions des conditions de départ (vu / non vu)

État initial = état au moment du bouton, tiré directement dans les boîtes ci-dessous. La cible est l'origine. Les plages « vu » viennent de la fiche de paramètres ; les plages non vues ont été fixées **avant** l'entraînement et ne servent jamais au réglage (ni poids, ni gains, ni arrêt de l'entraînement). Une graine maîtresse de test distincte est réservée.

| Variable | **Entraînement / réglage (vu)** | **Test non vu (hors distribution)** |
|---|---|---|
| Position horizontale ‖p_xy‖ | 0-10 m | 10-20 m |
| Altitude z | 2-15 m | 15-30 m, et 1-2 m (bouton tardif) |
| Vitesse horizontale | ≤ 3 m/s (direction quelconque) | 3-6 m/s, dont **en s'éloignant** de la cible |
| Vitesse verticale | −4 à +2 m/s | −8 à −4 m/s et +2 à +4 m/s (en montée) |
| Inclinaison, ω | θ ≤ 20°, ‖ω‖ ≤ 1 rad/s | θ 20-35°, ‖ω‖ 1-2 rad/s |
| Lacet ψ, vitesse de roulis | quelconque, ≤ 0,5 rad/s | ≤ 1,5 rad/s |
| **Vent** moyen + turbulence Dryden (MIL-F-8785C, basse altitude) | 0-4 m/s, intensité faible | **5-8 m/s + rafales** (échelon de 3 m/s, 1-2 s) |
| **Masse** | ±5 % | **+15 %** (charge utile) et −10 % |
| CdG (au-dessus du cardan) | ±5 mm (et ±2 mm latéral) | ±15 mm, **5 mm latéral** (balourd) |
| Inertie | ±10 % | ±25 % |
| Poussée (kT), perte coaxiale | ±5 % | ±12 %, et un moteur à −15 % (usure, hélice abîmée) |
| τm moteur, retard moteur | ±20 %, ±5 ms | ×1,5 et +20 ms |
| **Retard servo**, vitesse servo | ±5 ms, ±10 % | **×2** (bus chargé), −30 % de vitesse, jeu de 0,5° |
| Batterie | SoC 40-100 % | SoC 20-40 % (affaissement de tension) |
| **Capteurs** | bruit nominal (fiches) | GPS : CEP ×3 et coupure de 2 s ; baro : dérive de 1 m ; IMU : biais ×3 et vibrations ; ToF absent |
| Effet de sol | modèle nominal | gain ±50 % |

### 4.2 Statistiques

- Taux de succès : **intervalle de Wilson à 95 %**. Avec N = 1 000, la demi-largeur vaut ±3,1 % au pire (p = 0,5) et ±1,4 % à p = 0,95.
- Comparaison de deux contrôleurs sur les mêmes épisodes : **test de McNemar** sur le succès et **bootstrap apparié** sur la différence de J. On rapporte l'écart et son IC, pas seulement les moyennes.
- Politiques apprises : **3 graines d'entraînement minimum**. On rapporte la moyenne et l'étendue entre graines, en plus des IC sur les épisodes.
- Cas limites vérifiés à part (tests) : départ déjà posé (pas de décollage intempestif), départ à 1 m à la verticale de la cible, vent nul sans bruit (doit converger exactement), cible inatteignable (z = 2 m, vitesse horizontale de 6 m/s : erreur minimale, pas de crash), saturation permanente du cardan.

## 5. Résultats (N = 1 000 par case, appariés ; tableau complet : `experiences/resultats_d/tableau.md`)
Succès en % [IC de Wilson 95 %] ; grandeurs au toucher sur les épisodes avec contact (médiane XY, moyennes des vitesses et de l'inclinaison) ; violations : part des épisodes avec au moins une violation (θ > 35°, θ > 10° sous 1 m, cône 30°, ‖v‖ > 8 m/s).

| batterie | cascade PID | LQR | guidage ZEM/ZEV | **MPC iLQR** |
|---|---|---|---|---|
| N (vu, nominal) | 98,9 [98,0-99,4] | 99,0 [98,2-99,5] | 95,0 [93,5-96,2] | **100 [99,6-100]** |
| V (vu) | 69,2 [66,3-72,0] | 74,3 [71,5-76,9] | 49,7 [46,6-52,8] | **92,9 [91,1-94,3]** |
| U-etats | 44,6 [41,5-47,7] | 37,9 [34,9-40,9] | 11,2 [9,4-13,3] | **73,0 [70,2-75,7]** |
| U-vent | 5,9 [4,6-7,5] | 4,9 [3,7-6,4] | 2,2 [1,5-3,3] | **13,1 [11,1-15,3]** |
| U-modele | 32,9 [30,1-35,9] | 15,0 [12,9-17,3] | 18,1 [15,8-20,6] | **64,2 [61,2-67,1]** |
| U-capteurs | 4,9 [3,7-6,4] | 7,5 [6,0-9,3] | 3,8 [2,8-5,2] | **9,0 [7,4-10,9]** |
| U-tout | 0,0 [0-0,4] | 0,0 [0-0,4] | 0,0 [0-0,4] | 0,4 [0,2-1,0] |

| V (vu) — au toucher | cascade | LQR | guidage | MPC |
|---|---|---|---|---|
| erreur XY médiane / p95 (m) | 0,25 / 0,88 | 0,28 / 0,74 | 0,27 / 10,0 | **0,19 / 0,42** |
| \|v_z\| moyenne (m/s) | 0,56 | 0,50 | 0,70 | 0,50 |
| ‖v_xy‖ moyenne (m/s) | 0,34 | 0,11 | 0,90 | 0,12 |
| inclinaison moyenne (°) | 2,9 | 1,9 | 4,4 | 1,9 |
| ≥ 1 violation de contrainte | 34 % | 38 % | 55 % | **13 %** |
| énergie batterie (kJ) | 3,6 | 4,4 | 3,8 | 3,7 |

| non vu — au toucher (MPC / cascade, meilleure baseline sur ces trois batteries) | U-etats | U-modele | U-vent |
|---|---|---|---|
| erreur XY médiane (m) | 0,21 / 0,30 | 0,20 / 0,35 | 0,24 / 0,55 |
| \|v_z\| moyenne (m/s) | 1,19 / 1,39 | 0,55 / 0,82 | 0,43 / 0,55 |
| ‖v_xy‖ moyenne (m/s) | 0,89 / 1,33 | 0,30 / 1,02 | 0,28 / 0,89 |
| inclinaison moyenne (°) | 5,8 / 7,1 | 3,8 / 5,5 | 6,1 / 10,9 |
| ≥ 1 violation | 64 % / 76 % | 36 % / 62 % | 78 % / 95 % |

- **McNemar apparié** : le MPC fait mieux que chaque baseline sur N, V, U-etats, U-vent, U-modele (p ≤ 0,002 partout ; ex. V : 252 épisodes réussis par le MPC seul contre 15 par la cascade seule) ; U-capteurs : mieux que cascade et guidage (p < 10⁻⁵), pas significatif contre le LQR (64 contre 49, p = 0,19) ; U-tout : non significatif (4 contre 0).
- **Classes d'échec** (MPC) : V : hors cible 2,1 %, incliné/rotation 2,7 %, trop dur 1,3 % ; U-etats : écrasé 15 %, perte de contrôle 6 % (états de départ souvent infaisables : z = 1-2 m avec v_z = −8 m/s, 3,3 m d'arrêt nécessaires) ; U-vent : **délai 39 %** (le MPC refuse de descendre hors du cône par vent fort) ; U-capteurs : hors cible 43 % et basculé 33 %.
- **Lecture des batteries « infaisables »** : à 5-8 m/s de vent, l'inclinaison d'équilibre est de 9-19° (validation du simulateur) ; on ne peut pas poser debout à θ ≤ 5° : si l'on retire les seuils XY/θ, le MPC pose **sans dommage** 42 % des épisodes U-vent (baselines 19-36 %). Sans télémètre ni flux et avec un GPS ×3, la hauteur est connue à ±1 m : 46 % de poses sans dommage (MPC), 12 % dans 0,5 m. Le télémètre ToF est indispensable à un toucher doux et précis.
- **Rôle de l'estimateur** (V, état vrai contre estimé) : cascade 75,7 → 69,2 %, LQR 79,1 → 74,3 %, guidage 53,3 → 49,7 %, MPC 94,9 → 92,9 % ; erreur XY médiane MPC 0,12 → 0,19 m (le GPS bruité domine la précision).

## 6. Ablations du MPC (batterie V, mêmes 1 000 épisodes ; `d_ablations_mpc.png`)
| variante | succès |
|---|---|
| horizon 0,4 / **0,8** / 1,2 / 1,6 / 2,4 s (6 itérations) | 82,0 / **92,9** / 91,6 / 89,7 / 35,9 % |
| 2 itérations iLQR au lieu de 6 | 93,0 % |
| sans retour d'état 100 Hz entre résolutions | 91,9 % |
| sans estimation des perturbations d̂ | 67,8 % |
| état vrai (sans estimateur) | 94,9 % |

- **L'horizon compte, dans les deux sens** : 0,4 s est myope (freinage et redressement anticipés trop tard : 82 %) ; au-delà de 1,6 s, le modèle (faux : pas d'aéro du fuselage) et le mode instable de +2 s⁻¹ rendent la prédiction et l'iLQR mal conditionnés (36 % à 2,4 s). Avec 1,6 s, 2 itérations ne suffisaient pas (43 %) ; à 0,8 s, 2 itérations suffisent.
- **L'estimation de perturbation (MPC « sans décalage ») est la brique la plus importante** (+25 points) : elle absorbe le vent, le balourd et l'aéro absente du modèle — premier signe que le **modèle est faux** et qu'un modèle appris (MC-PILCO, résidu) aurait de la valeur.

## 7. Modes drone → atterrissage (`d_mode_drone.py`, scénario type EmboRockETH, N = 200, conditions V)
Départ en stationnaire à 2 m, 6 m de la cible ; mode drone vers (−6, 0, 10) m ; bouton à t = 6 s ; atterrissage localisé. Transition sans à-coup (mêmes boucles, solution du MPC démarrée à chaud).

| | cascade | LQR | guidage | **MPC** |
|---|---|---|---|---|
| succès | 68,0 % [61-74] | 73,5 % [67-79] | 63,0 % [56-69] | **92,5 % [88-95]** |
| erreur XY médiane / p95 | 0,24 / 1,38 m | 0,26 / 0,71 m | 0,25 / 7,7 m | **0,16 / 0,36 m** |
| poses à moins de 0,5 m | 80,5 % | 78,5 % | 73,0 % | **98,5 %** |

Chiffre publié à battre : EmboRockETH (vol réel, GPS) < 0,5 m. Le MPC le reproduit en simulation dans 98,5 % des cas (nos bruits GPS sont blancs : optimiste).

## 8. Résultats publiés reproduits (`tests/test_reproduction.py`, guidage convexe de `experiences/c2_verif_convexe.py`)
- R1 Açıkmeşe & Ploen 2007 §V : ergols à ±1 % de 399,5 kg (≈ 399 kg à N = 100) — test réussi.
- R2 Lee & Lee 2023, cas benchmark de l'étage : 247,0 kg en 3 DDL contre 247,4 kg publiés en 6 DDL (±1 %) — test réussi. La version 6 DDL avec cardan lent (cible ±3 %) n'est pas traitée ici ; la boucle fermée plane avec cardan lent est dans `docs/etage.md` §5.
- Solveurs : cvxpy + Clarabel (`requirements.txt`).

## 9. Temps de calcul (`d_temps_calcul.py`, `experiences/resultats_d/temps_calcul.json`)
| décision | CPU de bureau (1 instance, jit) | FLOP | ESP32-S3 estimé (50 MFLOP/s effectifs, hypothèse) |
|---|---|---|---|
| estimateur (KF) | 0,016 ms | 8,3·10³ | 0,17 ms |
| cascade / LQR / guidage | 0,014-0,017 ms | 440-690 | < 0,02 ms |
| **MPC, une résolution** (N = 20, 6 it.) | 3,0 ms | 1,6·10⁷ | **≈ 320 ms** (budget à 25 Hz : 40 ms) |
| MPC, 2 itérations (même succès à N = 20) | 1,2 ms | 5,3·10⁶ | ≈ 110 ms |
| MPC, retour d'état entre résolutions | 0,08 ms | 390 | < 0,01 ms |

- Le MPC **ne tient pas sur l'ESP32-S3** (×3 à ×8 trop lent même avec l'hypothèse optimiste ; EmboRockETH le faisait tourner sur un Raspberry Pi 4 en 30 ms) → il faut soit un calculateur plus gros, soit **une politique amortie** (un réseau 2×64 coûte ≈ 10⁴ FLOP ≈ 0,2 ms estimées) : c'est la motivation du volet apprentissage (`docs/apprentissage.md`).
- GPU (campagne) : 1 000 épisodes MPC de 32 s simulés (800 résolutions chacun + simulateur complet) en 67-90 s sur la RTX 5090.

## 10. Mises au point qui ont compté (leçons)
1. Démarrage de l'iLQR : le stationnaire à commande constante diverge (balourd 0,03 N·m + mode instable) → première trajectoire par la cascade.
2. Battement bang-bang du cardan avec un pas de 40 ms → pénalité sur (δ_c − δ).
3. Pénalité de sol : elle empêchait le MPC de se poser (le modèle n'a pas de sol) → seulement loin de la cible.
4. Déséquilibre des couples d'hélices (κ_Q tirés) : ω_z ≈ 1 rad/s au toucher sans intégrale → PI de roulis commun.
5. Au toucher, la boucle d'attitude réagissait au choc avec tout le cardan et faisait basculer la fusée (12-16 % des épisodes V) → cardan figé, coupure sur choc.
6. Au-delà de ≈ 3 m/s de vitesse horizontale avec 35° d'inclinaison, les moments aéro saturent le cardan → limites 2 m/s et 25°.

## 11. Limites et points douteux
- **Ordre des opérations (règle « aucun réglage sur U-* »)** : (a) l'horizon de référence du MPC est passé de 1,6 s à 0,8 s d'après l'ablation sur V, **après** une première campagne complète à 1,6 s dont les résultats U-* avaient été vus ; les deux sont conservés (`*__mpc_N40_ancienne_reference`, ex. U-etats 59,3 %, U-modele 47,0 %, U-vent 11,5 %) et les conclusions ne changent pas ; (b) la détection de choc au toucher a été ajoutée après un aperçu de 128 épisodes des batteries U-* (`experiences/resultats_d/essai_u.json`, mêmes graines) : U-capteurs n'est donc plus strictement « non vu » pour la logique de toucher.
- Réglage des baselines : gains choisis à la main sur N et V, moins de temps que pour le MPC ; un LQR à intégrale ou une cascade mieux réglée réduiraient l'écart.
- Le modèle du MPC est de la même famille que le simulateur (paramètres nominaux, sans aéro du fuselage, ailerons, anneau tourbillonnaire, batterie) : l'écart sim-réel réel sera plus grand.
- GPS à bruit blanc (pas de biais lent ni de multitrajets) : les erreurs XY (0,2 m) sont optimistes ; pas d'effet de sol ; pas de coupure GPS.
- Reproductibilité bit à bit non garantie sur GPU (réductions non déterministes) : la même configuration relancée a donné 88,4 puis 89,7 % (dans l'IC).
- Les états U-etats contiennent des départs infaisables (z = 1-2 m à −8 m/s) : le taux de succès y mesure aussi la faisabilité.

## 12. Refaire
```
.venv/bin/python -m pytest -q tests                                   # suite complète (≈ 8 min, GPU)
XLA_PYTHON_CLIENT_PREALLOCATE=false \
  .venv/bin/python experiences/d_campagne.py --n 1000 --oracle --abl mpc_N10,mpc_N30,mpc_N40,mpc_N60,mpc_it2,mpc_sans_retour,mpc_sans_perturbation
.venv/bin/python experiences/d_mode_drone.py 200
.venv/bin/python experiences/d_temps_calcul.py
.venv/bin/python experiences/d_figures.py                             # figures d_*.png + tableau.md
```
