# Apprentissage : politique amortie du MPC, PPO, étage réutilisable

Code : `fusee_rl/rl/` (démonstrateur), `fusee_rl/etage/` (étage). Scripts : `experiences/e_*.py`. Résultats : `experiences/resultats_e/` (JSON, npz bruts par épisode, journaux). Tableau complet : `experiences/resultats_e/tableau.md`. Figures : `docs/figures/e_*.png`. Traces pour le site : `resultats/traces_*.json`. Poids embarquables : `resultats/politique_*.{h,c}`.

## 0. En bref

- **Politique amortie du MPC** (clonage de comportement puis DAgger). Un MLP de 3 891 paramètres (28-48-48-3) **égale le MPC de D sur toutes les batteries, conditions non vues comprises**, et le **dépasse sur U-modele**. Coût : ≈ 8,6 kFLOP par pas de 10 ms (8,1 kFLOP pour la décision seule + observateur à 25 Hz), contre 1,59·10⁷ FLOP pour une résolution du MPC complet (N = 20, 6 itérations) : environ 1 800 à 2 000 fois moins **par décision** que le MPC complet (1 838 avec l'observateur, 1 962 sans) ; environ 460 fois moins **par seconde de vol** (la politique décide à 100 Hz, le MPC résout à 25 Hz). Temps ESP32-S3 correspondants **estimés** à 50 MFLOP/s, non mesurés : 0,17 ms contre ≈ 320 ms.
- **PPO** (JAX, 4 096 environnements, 1,3 M pas/s, randomisation de domaine = batterie V) :
  - affiné depuis la politique amortie avec régularisation KL : **aucun gain mesurable** (même niveau) ;
  - **de zéro** (3 G pas, 65 min) : 66 % sur V, très loin du MPC. L'imitation du solveur est beaucoup plus efficace que le RL seul.
- **Étage de classe CALLISTO** (modèle plan, masse variable, T_min > poids, cardan à 15 °/s) :
  - expert hiérarchique (guidage iLQR à t_f libre + attitude) : 95,9 % sur « vu » ;
  - politique amortie : **97,4 % sur « vu »** (p = 0,04 contre l'expert), 532 kg d'ergols ;
  - « non vu » : expert 0 %, politique 5 %. Le non vu de l'étage est hors de portée des deux.

| batterie (N = 1 000 appariés) | cascade | LQR | guidage | **MPC** | **amortie 48×48** | amortie 64×64 | PPO affiné | PPO de zéro |
|---|---|---|---|---|---|---|---|---|
| N | 98,9 | 99,0 | 95,0 | 100 | **100** | 100 | 100 | 93,0 |
| V (vu) | 69,2 | 74,3 | 49,7 | 92,9 [91,1-94,3] | **92,3 [90,5-93,8]** | 92,2 | 91,6 | 66,3 |
| U-etats | 44,6 | 37,9 | 11,2 | 73,0 | **72,4** | 73,3 | 72,8 | 34,4 |
| U-vent | 5,9 | 4,9 | 2,2 | 13,1 | **12,3** | 12,9 | 12,4 | 1,8 |
| U-modele | 32,9 | 15,0 | 18,1 | 64,2 [61,2-67,1] | **67,9 [64,9-70,7]** | 68,8 | 67,7 | 28,3 |
| U-capteurs | 4,9 | 7,5 | 3,8 | 9,0 | **8,9** | 8,4 | 8,5 | 7,3 |
| U-tout | 0,0 | 0,0 | 0,0 | 0,4 | **0,6** | 0,4 | 0,8 | 0,0 |
| ESP32-S3, par décision (50 MFLOP/s supposés) | < 0,02 ms | < 0,02 ms | < 0,02 ms | ≈ 320 ms | **0,17 ms** | 0,27 ms | 0,27 ms | 0,27 ms |

**McNemar apparié**, amortie 48×48 contre MPC (amortie seule réussit / MPC seul réussit, p) :

| batterie | amortie seule | MPC seul | p |
|---|---|---|---|
| V | 11 | 17 | 0,34 |
| U-etats | 31 | 37 | 0,54 |
| U-vent | 39 | 47 | 0,45 |
| **U-modele** | **70** | **33** | **3·10⁻⁴** |
| U-capteurs | 13 | 14 | 1 |

- Contre la cascade sur V : 246 contre 15, p = 5·10⁻⁵⁵.
- La 64×64 donne le même tableau (U-modele : 72 contre 26, p = 4·10⁻⁶).
- PPO affiné contre MPC : V 6 contre 19, **p = 0,015, légèrement moins bien** ; U-modele 64 contre 29, p = 4·10⁻⁴.
- Variante « DAgger + bruit DART », décidée a priori : V 92,9, U-etats 73,3, U-vent 12,1, U-modele 67,7, U-capteurs 8,5, U-tout 0,5 %.

![](figures/e_succes_batteries.png)

## 1. Ce que voit et commande la politique (`fusee_rl/rl/politique.py`)

- **Mêmes informations que le MPC, rien de plus**, avec la même chaîne commune que D (estimateur de Kalman, PI de roulis, mixeur, logique de toucher). La politique remplace seulement le calcul de (δx_c, δy_c, T_c).
- **Entrées (28)** :
  - état estimé ramené au modèle réduit du MPC : p, v, attitude, ω, cardan, poussée estimée par les régimes ;
  - **estimation de perturbation d̂**, calculée exactement comme dans `MPC.lent` (25 Hz, filtre de 1 s ; test `test_observateur_identique_au_mpc`) ;
  - poussée maximale à la tension mesurée ;
  - référence commune de la tâche : écart à la vitesse de référence, inclinaison permise.
- **Mémoire = d̂**. L'ablation de D (MPC sans d̂ : 68 % au lieu de 93 %) et le pendule (une politique sans intégrale ne compense pas un couple parasite) montrent qu'elle est nécessaire. C'est une mémoire explicite, calculable sur l'ESP32 (≈ 2 kFLOP à 25 Hz), plus simple à entraîner qu'un GRU.
- **Invariance en lacet**. Les vecteurs du monde sont exprimés dans le repère tourné du cap de la fusée ; les grandeurs du corps restent en axes corps. Le réseau n'a pas à apprendre la rotation de cap, et aucune information n'est perdue (test `test_caracteristiques_invariantes_en_lacet`).
- **Sortie (3)** : [δx_c/course, δy_c/course, T_c/(m g) − 1], écrêtée aux bornes du MPC, à 100 Hz.
- **Réseau** : MLP tanh, 28-48-48-3 (embarquable) ou 28-64-64-3 ; entrées normalisées par les statistiques des démonstrations.

## 2. Politique amortie : clonage puis DAgger (`fusee_rl/rl/amortissement.py`, `experiences/e_amortie.py`)

- **Expert** : `M.MPC(P)` de D (N = 20, 6 itérations iLQR). **Données** : batterie V tirée avec des graines d'entraînement (1000+…), **jamais la graine de test**. Sélection de l'itération : succès sur une batterie V de **validation** (graine 777).
- **Itération 0 (clonage)** : 2 × 1 024 épisodes de l'expert, l'un propre et l'autre avec un bruit corrélé sur la commande appliquée (Ornstein-Uhlenbeck, τ 0,2 s, 5 % de la course et de m g ; style DART, Laskey et al. 2017). L'étiquette est toujours la commande propre du MPC. Cela donne 0,78 M couples (un pas sur deux, en vol avant le toucher).
- **Itérations DAgger 1-8** : l'élève pilote ; le MPC tourne en parallèle sur les mêmes états estimés et étiquette. Son observateur de perturbation voit la commande réellement appliquée. On agrège +0,78 M couples par itération (7,0 M au total) et on réentraîne.
- **Régression** : perte de Huber, Adam, mini-lots de 4 096, 40 puis 15 époques. Environ 23 min pour 9 itérations sur la 5090 (collecte comprise).
- **Courbe de validation** (V, graine 777 ; MPC sur les mêmes épisodes : 93,5 %) : clonage seul 92,2 %, puis 92,3 → 93,2 → 93,5 → 93,5 → 93,9 → **94,3 % (retenue, itération 6)** → 93,7 → 93,6 %.
- Sur le démonstrateur, **le clonage seul suffit presque** : l'expert est lisse et les états de V sont bien couverts. DAgger ajoute environ 2 points, dans l'IC. Sur l'étage, c'est très différent (§6 : 56 → 97 %).
- **Variantes décidées avant toute évaluation de test** :
  - « DART » : bruit de 0,12 à l'itération 0 et de 0,08 pendant DAgger, retenue à l'itération 7, validation 93,9 % ;
  - **48×48** : repart des données agrégées de la 64×64 (sous-échantillonnées par 2), puis 3 itérations DAgger ; retenue à l'itération 1, validation 93,6 %. Elle a été ajoutée pour tenir la cible de 0,2 ms, après avoir vu le coût de la 64×64 et non ses résultats de test.
- **Pourquoi la politique fait mieux que son expert sur U-modele** (classes d'échec, `experiences/resultats_e/tableau.md`) :
  - perte de contrôle 1,9 % contre 5,9 % pour le MPC ; « incliné/rotation » 8,8 contre 11,0 % ;
  - temps de saturation du cardan 0,98 contre 1,57 s ; J moyen 80-83 contre 134.
  - **Hypothèse** : la régression lisse la commande du MPC (moyenne de solutions iLQR à 25 Hz, parfois quasi bang-bang). Une commande plus douce est plus robuste quand le servo est deux fois plus lent et plus retardé que prévu. Cette hypothèse n'est pas démontrée par une ablation.

![](figures/e_apprentissage.png)

## 3. PPO (`fusee_rl/rl/env_rl.py`, `ppo.py`, `experiences/e_ppo.py`)

- **Environnement** : la boucle fermée **exacte** de l'évaluation de D, pas à pas (simulateur de B à 500 Hz, retards, bruits, estimateur, PI de roulis, mixeur, toucher, métriques de D). Les épisodes sont des tirages de V (randomisation de domaine : plages de la fiche de paramètres sur masse, CdG, inertie, poussée, moteurs, servo, retards, capteurs ; vent 0-4 m/s avec turbulence). Réinitialisation automatique.
- **Débit** : 1,3 M pas/s (10 ms par pas) sur la 5090 avec 4 096 environnements × 128 pas, sur un CPU partagé.
- **Récompense, et pourquoi elle est cohérente avec D** :
  - **en vol** : r_t = −dt · coût d'étape du MPC de D, soit le suivi de la même référence de vitesse (0,5 ‖v_xy − v_ref‖² + ‖v_z − v_z,ref‖²), 0,05 ‖p_xy‖², 2 θ², 0,5 ‖ω‖² et une pénalité 30 (θ − θ_max(h))₊², moins 0,02 ‖Δy‖² pour une commande calme (leçon du pendule) ;
  - **au premier contact** : +10 si les seuils de succès de D sont tenus (mêmes grandeurs : état 10 ms avant le contact), plus une pénalité graduée sur xy, v_z, v_xy et θ pour donner un gradient près du seuil ;
  - **échecs** : −10 à l'écrasement, à la perte de contrôle ou au délai, −20 au basculement, au premier instant où D les compte.
  - Ainsi, maximiser la récompense revient à minimiser le coût sur l'horizon du MPC tout en réussissant le critère de D. La comparaison est équitable : même tâche, même référence, mêmes contraintes.
- **Algorithme** : PPO style purejaxrl, repris du pendule (γ 0,995, λ 0,95, clip 0,2, 4 époques × 8 mini-lots). Acteur gaussien = même MLP que la politique amortie. **Critique asymétrique** (entraînement seulement) : il reçoit en plus l'état vrai, le vent et les paramètres tirés.
- **Affinage avec KL** (λ = 1, σ_réf 0,1 ; 20 mises à jour de critique seul ; lr 1e-4 ; 2 G pas, 60 min). La validation reste entre 92,6 et 94,3 % pendant tout l'entraînement, sans tendance.
  - Comme la meilleure validation est celle du départ, on évalue la politique **finale** de PPO (93,3 % en validation).
  - Test : statistiquement indiscernable de la politique amortie partout (V 9 contre 3, p = 0,15 ; U-modele 28 contre 17, p = 0,14), et légèrement en dessous du MPC sur V (p = 0,015).
- **De zéro** (même réseau, normalisation reprise de la politique amortie, lr 3e-4, σ initial 0,5 ; 3 G pas, 65 min). La validation monte à 47 % à 0,2 G pas, puis oscille entre 46 et **70 %** (meilleure, 1,47 G pas). L'écart-type s'effondre à 0,01 : exploration éteinte.
  - Test : N 93 %, V 66 %, U-etats 34 %, U-modele 28 %, soit moins que le MPC partout (p < 10⁻²⁰).
  - **Lecture** : pour cette tâche, imiter le solveur coûte 23 min et 7 M étiquettes ; le RL seul n'atteint pas l'expert en 3 G pas.

## 4. Analyse des échecs (démonstrateur ; `experiences/resultats_e/tableau.md`, classes d'échec)

- **V** : les classes des politiques amorties suivent celles du MPC (hors cible 2,5 contre 2,1 %, incliné 3,2 contre 2,7 %). Les échecs résiduels sont ceux de l'expert.
- **U-etats** : les échecs sont dominés par les départs infaisables (écrasé 14,9 % contre 15,1 % pour le MPC : z = 1-2 m à −8 m/s). La politique ne fait ni mieux ni moins bien qu'un expert qui ne peut physiquement pas freiner.
- **U-vent** : délai 39 % pour toutes les méthodes fondées sur la référence commune (on ne descend pas hors du cône). C'est une limite de la tâche, pas de l'apprentissage.
- **U-capteurs** : sans télémètre, toutes les méthodes échouent (hors cible ou basculé). C'est la même conclusion que D : le ToF est indispensable.

## 5. Calcul embarqué (`experiences/e_temps_inference.py` → `experiences/resultats_e/temps_inference.json`)

| | 48×48 | 64×64 | MPC (D) |
|---|---|---|---|
| paramètres (poids) | 3 891 (15 ko) | 6 211 (24 ko) | — |
| FLOP par décision (XLA : caractéristiques + réseau + mixeur + toucher) | 8,1 k (+ 2,2 k à 25 Hz pour l'observateur) | 12,7 k (+ 2,2 k) | 1,6·10⁷ par résolution |
| C compilé (gcc -O2, x86), réseau seul | 2,1 µs | 3,3 µs | 3 ms (JAX CPU) |
| **ESP32-S3 estimé (50 MFLOP/s, hypothèse de D)** | **0,17 ms** | 0,27 ms | ≈ 320 ms |

- L'export C est prêt pour l'ESP32 (`resultats/politique_amortie48.{h,c}`, float32, `tanhf`). Il est vérifié contre numpy (écart ≤ 7·10⁻⁷).
- **Non mesuré sur la carte** (temps estimés) : les 50 MFLOP/s sont une hypothèse prudente. La FPU simple précision de l'ESP32-S3 (240 MHz) et ESP-DSP devraient faire mieux.

![](figures/e_calcul.png)

## 6. Étage réutilisable de classe CALLISTO (premier modèle ; `fusee_rl/etage/`, `experiences/e_etage.py`)

### Modèle (`modele.py`, `params/etage_callisto.json`)

- **Plan** (x, z, θ), **masse variable** (ṁ = −T/(Isp g0)), **40-100 kN** (T_min/poids = 1,02-1,2 : pas de stationnaire). **Cardan ±10° à 15 °/s**, Isp 282 s.
- Bras et inertie interpolés en masse entre 4 000 et 3 753 kg (calculs de `docs/litterature.md` §1bis : 4,30 → 4,01 m, 5,89 → 5,18·10⁴ kg·m²).
- Traînée axiale et latérale au CdG ; vent moyen plus rafale.
- **Hypothèses** (non publiées) : τ_cardan 0,05 s, τ_poussée 0,15 s, CdA 1,41 et 11,25 m², pas de moment aérodynamique.
- **Mesures** : état de navigation bruité (0,5 m horizontal, 0,1 m vertical par altimètre radar, 0,1 m/s, 0,1°).
- **Toucher** : base à 0,1 m du sol (course des jambes, coupure au contact), car avec T_min > poids l'étage ne peut pas « attendre » au ras du sol.

### Distributions et critère

- Distributions dérivées du « cas complet » de Carradori 2024 (tableau 2.2), ramenées au plan (composante horizontale = norme des deux axes) :
  - **vu** : 1 900-2 100 m, −110 à −90 m/s, 255-311 m de déport, 28-42 m/s, 15-25°, vent 0-8 m/s ;
  - **non vu** : 1 500-1 900 ou 2 100-2 500 m, −130 à −110 m/s, 300-400 m, 30-45 m/s, 25-35°, ±3800/4200 kg, **poussée −5 %**, **cardan à 10 °/s** une fois sur deux et +50 ms, vent 10-15 m/s et rafale de 5 m/s, bras ±8 %, inertie ±25 %.
- Critère de Carradori : |x| ≤ 10 m, |v_z| ≤ 2, |v_x| ≤ 1,5 m/s, θ ≤ 3°, ω ≤ 3 °/s.

### Expert (`guidage.py`)

1. **Guidage MPC iLQR** (JAX, 10 Hz) sur un point matériel à masse variable, avec la direction et le module de la poussée retardés (attitude τ_φ 1,2 s, moteur τ_T) :
   - **t_f libre** : 5 durées candidates optimisées en parallèle, la meilleure gardée ;
   - coût ergols + rotation de la poussée + terminal ; planification à 85 % de T_max au plus (marge) ;
   - perturbation estimée en ligne.
2. **Suivi d'attitude PD** → cardan, par inversion nominale.
3. **Phase terminale** : profil de freinage v_z = −√(0,7² + 2·5·h), qui ne s'annule jamais au-dessus du sol (T_min > poids), et petite correction horizontale bornée.

- Un premier MPC 6 états (attitude dans le plan) **ne marchait pas** : avec t_f ≈ 35 s, les nœuds d'une seconde ne résolvent pas l'attitude, et iLQR exploitait des artefacts d'intégration. D'où l'architecture hiérarchique, celle de Lee & Lee et de Carradori.
- Réglage sur les graines de mise au point 5000+ (vu) seulement : 99,2 % sur 128 épisodes.

### Politique amortie (`politique.py`)

- 16 entrées : état, observateur de perturbation, marges de freinage. MLP 16-64-64-2 (5 378 paramètres).
- Clonage sur 1 024 épisodes de l'expert (propres et bruités), puis 4 itérations DAgger.
- **Validation (vu, graine 7777)** : clonage seul **56 %** → 75,8 → **97,2 % (retenue)** → 93,0 → 96,8 %. Le clonage seul dérive, car les petites erreurs de poussée se cumulent sur 30 s de hoverslam, et DAgger corrige. C'est le cas d'école de Ross et al.

### Résultats (N = 1 000 appariés, graine de test 20261303 + indice)

| | succès vu | ergols vu | succès non vu | \|x\| moyen non vu |
|---|---|---|---|---|
| expert (guidage + attitude) | 95,9 % [94,5-97,0] | 541 kg | 0,0 % [0-0,4] | 30,0 m |
| expert v2 (corrigé **après** avoir vu non vu, voir plus bas) | 97,1 % | 541 kg | 0,1 % | 10,8 m |
| **politique amortie** | **97,4 % [96,2-98,2]** | **532 kg** | 5,1 % [3,9-6,6] | 7,8 m |

- **McNemar**, politique contre expert : vu 31 contre 16, **p = 0,04** ; non vu 51 contre 0, p = 9·10⁻¹⁶.
- **Calcul (étage, pas le démonstrateur)** : expert 1,0 MFLOP par résolution (3 ms CPU) × 10 Hz, soit 10 MFLOP par seconde de vol ; politique 10,7 kFLOP × 20 Hz, soit 0,22 MFLOP/s (≈ 47 fois moins).
- **Repères publiés** (Carradori 2024, 6 DDL avec aéro et ailerons ; conditions **non identiques**) : optimum 501 kg ; LQR 39 % ; méta-RL 100 % après correctif, 531 kg.
- **Échecs « non vu »** :
  - experts : touchers trop durs (|v_z| > 2 m/s dans 99,7 % des cas) et hors cible (28-41 %) ;
  - politique : délai 22 % (elle ne se pose pas : T_min > poids), hors cible 17 %, trop dur 40 %.
  - Cause non élucidée. **Hypothèse** : poussée −5 % et cardan à 10 °/s combinés, plus vent fort, dépassent l'autorité de la phase terminale.

![](figures/e_etage.png)

**Règle « pas de réglage sur le non vu » enfreinte une fois, de façon documentée.**
- Après l'évaluation non vue de l'expert v1 (0 %), l'analyse a montré que la courbe de freinage déclenchait la phase terminale dès le départ, quand la descente initiale (−110 à −130 m/s) dépasse √(2·5·h).
- La v2 (`h_courbe = 300 m`) corrige ce défaut, mais elle a été conçue après avoir vu le non vu : **ses chiffres non vus ne valent pas comme « non vus »**. Elle ne change d'ailleurs presque rien (0,1 %).
- La politique amortie a été entraînée sur la v1 et n'a pas été retouchée.

**Pistes pour l'étage** (baselines au même protocole, non vu découpé et faisabilité : `docs/etage.md`) :
- 6 DDL (R2 de Lee & Lee à ±3 % en 6 DDL) ;
- aérodynamique avec moment et densité variable ;
- PPO sur l'étage ;
- un expert robuste au non vu (marge de poussée adaptative, intégrale dans la phase terminale) ;
- trois graines d'entraînement.

## 7. Leçons sim-to-real (avec le pendule)

- La mémoire passe par une **estimation explicite de perturbation**, et non par un réseau récurrent. Elle est interprétable, partagée avec le MPC, et absorbe le balourd, le vent et l'aéro manquante. Le pendule avait conclu de même (intégrale de l'écart).
- Le modèle du MPC est de la même famille que le simulateur. Le pendule (étude du simulateur fidèle du pendule) a montré que **les biais de modèle pèsent plus que le hasard**. Avant le vol, il faudra rejouer l'évaluation sur des paramètres identifiés au banc, avec des retards réels mesurés, et ajouter des biais de modèle à l'entraînement DAgger (l'expert reste le MPC nominal ; l'élève voit des dynamiques biaisées).
- **Commande calme** : la politique amortie sature moins le cardan que le MPC (0,31 contre 0,57 s sur V). C'est favorable pour le vrai servo (échauffement, jeu).
- **Embarqué** : 0,17 ms estimées laissent environ 98 % du pas de 10 ms à l'estimateur (0,17 ms estimées) et au reste du logiciel. Ce chiffre reste une estimation tant qu'il n'est pas mesuré sur la carte.

## 8. Limites et points douteux

1. **Une seule graine d'entraînement par politique** (le plan en demandait 3). Les variantes 64, DART et 48, indépendantes, donnent toutes le même tableau : c'est un indice de stabilité, pas une preuve.
2. Le choix de la 48×48 comme politique à mettre en avant vient de son coût, connu avant les tests. La règle de sélection pré-déclarée (validation) désignait la 64×64 ; les deux sont rapportées.
3. **PPO affiné** : la politique évaluée est la finale (2 G pas), pas la « meilleure », qui était le point de départ. PPO de zéro n'a pas été réglé (une seule configuration, l'exploration s'effondre). Un meilleur PPO de zéro est sûrement possible ; il ne change pas la conclusion « imitation ≫ RL seul » à budget égal.
4. Le MPC de D et ses chiffres sont repris tels quels (npz bruts de D). La reproductibilité GPU est de ±1-2 points (non-déterminisme).
5. Étage : modèle plan, hypothèses sur τ et CdA, toucher défini à 0,1 m, non vu très sévère, règle enfreinte une fois (expert v2). Ce sont des chiffres de **démonstration de la méthode**, pas une reproduction de Carradori.
6. Le coût ESP32 est une estimation à partir des FLOP, pas une mesure.

## 9. Refaire

```
.venv/bin/python -m pytest -q tests/test_rl.py                       # 6 tests (≈ 5 min, GPU)
S="env XLA_PYTHON_CLIENT_PREALLOCATE=false"           # calculs GPU
$S .venv/bin/python experiences/e_amortie.py --nom amortie64 --n_ep 2048 --iters 8                   # ≈ 25 min
$S .venv/bin/python experiences/e_amortie.py --nom amortie64_dart --n_ep 2048 --iters 8 --bruit 0.12 --bruit_dagger 0.08 --graine 1
$S .venv/bin/python experiences/e_amortie.py --nom amortie48 --cache 48,48 --donnees experiences/resultats_e/amortie64/donnees.npz --sous_ech 2 --iters 3 --epochs0 30 --epochs 12 --graine 2
$S .venv/bin/python experiences/e_mpc_validation.py
$S .venv/bin/python experiences/e_ppo.py --nom ppo_affine --depart experiences/resultats_e/amortie64/politique.npz --pas 2e9 --kl 1.0 --gel 20 --chunk 20 --eval_tous 200
$S .venv/bin/python experiences/e_ppo.py --nom ppo_zero --normalisation experiences/resultats_e/amortie64/politique.npz --pas 3e9 --kl 0 --gel 0 --lr 3e-4 --log_std -0.7 --chunk 20 --eval_tous 400
$S .venv/bin/python experiences/e_evaluation.py --pol amortie=experiences/resultats_e/amortie64/politique.npz,amortie_dart=experiences/resultats_e/amortie64_dart/politique.npz,amortie48=experiences/resultats_e/amortie48/politique.npz,ppo=experiences/resultats_e/ppo_affine/politique_dernier.npz,ppo_zero=experiences/resultats_e/ppo_zero/politique.npz
.venv/bin/python experiences/e_temps_inference.py amortie=experiences/resultats_e/amortie64/politique.npz,amortie48=experiences/resultats_e/amortie48/politique.npz,ppo=experiences/resultats_e/ppo_affine/politique_dernier.npz
$S .venv/bin/python experiences/e_traces.py --pol amortie=...,amortie48=...,ppo=...,ppo_zero=...   # resultats/traces_*.json
$S .venv/bin/python experiences/e_etage.py --etapes expert,dagger,test,expert_v2,traces,temps     # étage (≈ 30 min)
.venv/bin/python experiences/e_figures.py                                                          # figures e_*.png + tableau.md
```
