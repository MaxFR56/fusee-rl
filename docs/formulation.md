# Formulation du problème de commande — atterrissage d'un étage réutilisable par poussée orientable (démonstrateur : fusée TVC électrique)

Problème de commande, cadrage à deux échelles (§0), formulation de l'étage (§0bis) et du démonstrateur (§1-8). Les chiffres du démonstrateur viennent de `params/fusee_params.json` ; les autres chiffres sont des ordres de grandeur dont la source est donnée. Notations : repère monde ENU (z vers le haut, origine = cible d'atterrissage au sol) ; repère corps b (z_b = axe de la fusée, du cardan vers le nez).

## 0. Cadrage : un problème, deux échelles, la même méthode

**Problème applicatif** : poser debout, à une position visée, un **étage de fusée réutilisable** qui revient en descente propulsée. Ce problème réel est résolu en vol par SpaceX et étudié pour CALLISTO et Themis. Ses traits durs :
- **poussée bornée des deux côtés**, avec T_min > poids : l'étage ne peut pas tenir en stationnaire. Il doit allumer au bon moment et arriver à v = 0 exactement au sol (« hoverslam ») ;
- **tuyère orientée par un actionneur lent** : cardan ±10° à 15 °/s, donc 0,67 s pour un plein débattement, du même ordre que la dynamique d'attitude (1,4 s) ;
- **contraintes dures** : sol, cône de glissement, inclinaison au toucher ;
- **l'horizon compte** : l'instant d'allumage et l'ordre « translater puis se redresser » se décident des secondes à l'avance.

**Démonstrateur** : la fusée TVC électrique de l'auteur, avec la même structure (poussée au cardan, bras pivot→CdG, cardan lent et retardé, poussée bornée) et ses paramètres réels (CAO, banc du pendule). Elle **peut** tenir en stationnaire. On lui impose donc en option un « **mode étage** » : plancher de poussée T ≥ 1,05·m·g et vitesse de cardan bridée. Elle reproduit alors les deux contraintes de l'étage, et ce mode est testable plus tard sur le vrai engin.

| Grandeur (sans dimension en gras) | Étage CALLISTO-like (Lee & Lee 2023, Carradori 2024) | Démonstrateur (fiche de paramètres) | Démonstrateur « mode étage » |
|---|---|---|---|
| Masse ; longueur | 4 000 → 3 753 kg ; 15 m | 1,293 kg ; ≈ 0,6 m | idem |
| Poussée min / max | 40 / 100 kN | ≈ 0 / 25,1 N | 1,05 mg / 25,1 N |
| **T_min / poids ; T_max / poids** | **1,02-1,09 ; 2,55-2,72** | **0 ; 1,98** | **1,05 ; 1,98** |
| Bras pivot→CdG ; J latéral | 4,30 m ; 5,89·10⁴ kg·m² | 0,1415 m ; 0,0322 kg·m² | idem |
| Cardan : angle ; vitesse ; retard | ±10° ; 15 °/s ; — | ±15° ; 364 °/s ; ≈ 23 ms | ±15° ; ≈ 150 °/s ; 23 ms |
| α_max à T_min (ou au stationnaire) | 0,51 rad/s² | 14,4 rad/s² | 15,1 rad/s² |
| t_att = 1/√α_max | 1,40 s | 0,26 s | 0,26 s |
| t_act = plein débattement / vitesse (+ retard) | 0,67 s | 0,064 s | ≈ 0,12 s |
| **t_act / t_att (lenteur relative de l'actionneur)** | **0,47** | **0,24** | **≈ 0,47** |
| **Zéro instable √(T·l/J)** | 1,7 rad/s | 7,5 rad/s | 7,6 rad/s |
| Commande du roulis | (hors sujet pour l'étage : RCS ou ailerons) | différentiel des hélices | idem |
| Coût « carburant » | ergols ∫T/(Isp g0) dt | énergie batterie ∫V·I dt | idem |
| Chiffres : `experiences/c2_verif_convexe.py` → `experiences/resultats_c2/verif_convexe.json` | | | |

Conséquences pour la formulation :
1. **Même méthode, deux modèles** (un seul simulateur 6 DDL pour les deux échelles n'a pas été réalisé) : le démonstrateur est simulé en **6 DDL** (`fusee_rl/dynamique.py`) ; l'étage, par un **modèle plan séparé** (`fusee_rl/etage/modele.py`, §0bis). Les deux ont la poussée au pivot, un cardan du 1er ordre avec vitesse max, une poussée bornée [T_min, T_max] du 1er ordre. Pour l'étage, la masse varie (ṁ = −T/(Isp g0)) ; pour le démonstrateur, elle est constante, avec un modèle de batterie.
2. **Contrainte de poussée** : T_min ≤ T ≤ T_max partout. Pour l'étage, elle n'est pas convexe vue comme une norme de vecteur (‖T‖ ≥ T_min). On la traite par convexification sans perte pour le guidage (Açıkmeşe & Ploen 2007) et directement dans le NMPC.
3. **Un épisode = la descente propulsée**, de l'allumage (ou du bouton, pour le démonstrateur) jusqu'au toucher. Les exigences au toucher sont propres à chaque échelle (étage : 10 m, 2 m/s, 1,5 m/s, 3°, 3 °/s, d'après Carradori GR-04 à GR-09 ; démonstrateur : §4).
4. Le §0bis formule l'étage (modèle plan) ; le reste du document (§1-8) détaille le démonstrateur.

## 0bis. Formulation de l'étage (modèle plan, `fusee_rl/etage/`)

D'après `fusee_rl/etage/modele.py`, `evaluation.py`, `expert.py`, `politique.py` et `params/etage_callisto.json`. **L'étage n'utilise pas le simulateur 6 DDL** : c'est un modèle plan séparé, avec la même méthode (MPC iLQR, politique amortie par DAgger, épisodes appariés). Le modèle plan est la seule version de l'étage.

**Repère.** Plan vertical (x horizontal, z vers le haut, origine = cible au sol). θ = inclinaison de l'axe, positive nez vers +x. δ = angle du cardan, positif quand la tuyère pousse le bas de l'étage vers +x.

**État** (dimension 9) : s = [x, z, ẋ, ż, θ, ω, δ, T, m]
- x, z (m) ; ẋ, ż (m/s) ; θ (rad) ; ω = θ̇ (rad/s) ;
- δ (rad) : angle réel du cardan ; T (N) : poussée réelle ; m (kg) : masse, qui diminue avec les ergols brûlés.

**Action** à 20 Hz : u = [δ_c, T_c], avec δ_c ∈ [−10°, 10°] et T_c ∈ [T_min, T_max] = [40 ; 100] kN.
- Forme normalisée (MPC et politique) : u_n = [δ_c / δ_max, (T_c − T_min) / (T_max − T_min)] ∈ [−1, 1] × [0, 1].

**Dynamique** s_{t+1} = f(s_t, u_t, w_t) : RK4 à 100 Hz (5 sous-pas par période de commande de 0,05 s), commande bloquée sur la période.
- Cardan (1er ordre limité en vitesse) : δ̇ = sat((sat(δ_c, ±δ_max) − δ) / τ_δ, ±k_vit·δ̇_max), avec δ̇_max = 15 °/s et τ_δ = 0,05 s (hypothèse).
- Poussée (1er ordre) : Ṫ = (sat(T_c, T_min, T_max) − T) / τ_T, avec τ_T = 0,15 s (hypothèse) ; poussée effective T_e = k_T·T.
- Translation : m·[ẍ, z̈] = T_e·[sin(θ + δ), cos(θ + δ)] + F_d − m·[0, g].
- Traînée F_d = −½ ρ k_aero (CdA_ax |v_a| v_a b + CdA_lat ‖v_l‖ v_l), avec b = [sin θ, cos θ], v_r = [ẋ − v_vent(t), ż], v_a = v_r·b (composante axiale), v_l = v_r − v_a b (composante latérale).
- Rotation : J(m)·ω̇ = −l(m)·T_e·sin δ. Pas de moment aérodynamique dans cette version.
- Masse : ṁ = −T_e / (Isp·g0), avec Isp = 282 s.
- l(m) et J(m) sont interpolés linéairement entre plein (4 000 kg : l = 4,30 m, J = 5,89·10⁴ kg·m²) et arrivée (3 753 kg : l = 4,01 m, J = 5,18·10⁴ kg·m²), puis multipliés par k_l et k_J.

**Perturbations w** (tirées par épisode, inconnues du contrôleur, qui n'utilise que les paramètres nominaux) :
- facteurs k_T (poussée), k_vit (vitesse du cardan), k_l, k_J, k_aero ;
- vent horizontal moyen et rafale en 1 − cos ;
- bruit de mesure gaussien : σ = 0,5 m en x, 0,1 m en z (altimètre radar), 0,1 m/s, 0,1°, 0,1 °/s ; δ, T et m mesurés (hypothèses) ;
- tirages par batterie :

| | vu | non vu |
|---|---|---|
| z0 ; ż0 | 1 900-2 100 m ; −110 à −90 m/s | 1 500-1 900 ou 2 100-2 500 m ; −130 à −110 m/s |
| \|x0\| ; \|ẋ0\| (vers la cible) | 255-311 m ; 28-42 m/s | 300-400 m ; 30-45 m/s |
| θ0 ; ω0 | 15-25° ; 2,5-7,5 °/s | 25-35° ; 7,5-12 °/s |
| m0 | 3 900-4 100 kg | 3 800 ou 4 200 kg |
| k_T ; k_vit | 0,98-1,02 ; 0,9-1,1 | 0,95 ; 2/3 ou 1 (cardan à 10 °/s), τ_δ + 50 ms |
| k_l ; k_J ; k_aero | 0,97-1,03 ; 0,9-1,1 ; 0,85-1,15 | 1 ± 0,08 ; 1 ± 0,25 ; 0,7-1,3 |
| vent ; rafale | 0-8 m/s ; aucune | 10-15 m/s ; ±5 m/s |

**Observation** (politique amortie, 16 entrées) : état mesuré mis sans dimension ; accélérations non expliquées par le modèle nominal (observateur de perturbation filtré à 1 s, la mémoire de la politique) ; marges de freinage (écart à une courbe de freinage à 5 m/s², rapport h / |ż|). Le MPC reçoit le même état mesuré et le même observateur.

**Coût** (MPC iLQR, `expert.py`, durée de vol libre t_f optimisée par recherche sur 3 candidats) :

J = Σ_k Δt_k [ w_fuel T_k / T_max + w_δ ((δ_c,k − δ_k)/δ_max)² + w_θ (θ_k / 10°)² + w_ω (ω_k / 5 °/s)² ] + w_sol Σ_k min(z_k, 0)² + w_incl Σ_k (10 (|θ_k| − 20°)_+)² + Φ(s_N)

Φ(s_N) = w_term [ (x/5 m)² + (z/1 m)² + (ẋ/0,75 m/s)² + ((ż + 0,5)/1 m/s)² + (θ/1,5°)² + (ω/1,5 °/s)² ]

Le code minimise ½ J (somme de résidus au carré). Poids : w_fuel = 1, w_δ = 2, w_θ = w_ω = 0,5, w_sol = 100, w_incl = 50, w_term = 200. Le terme w_fuel est le coût en ergols (∫T dt ∝ ergols brûlés).

**Contraintes**
- dures (saturations physiques) : |δ| ≤ 10°, |δ̇| ≤ 15 °/s, 40 kN ≤ T ≤ 100 kN ;
- molles dans le MPC : z ≥ 0 avant la fin, |θ| ≤ 20° ;
- fin d'épisode : toucher (base à 0,1 m du sol), perte de contrôle (|θ| > 60°), ergols épuisés (m ≤ m_sec = 2 750 kg) ou 90 s.

**Critère de succès** (Carradori 2024, exigences GR-04 à GR-09) : au toucher, |x| ≤ 10 m, |ż| ≤ 2 m/s, |ẋ| ≤ 1,5 m/s, |θ| ≤ 3°, |ω| ≤ 3 °/s, sans perte de contrôle. On rapporte aussi les ergols consommés et les classes d'échec (perte de contrôle, ergols épuisés, délai, hors cible, trop dur, incliné).

**Pourquoi l'horizon compte ici.** T_min > poids interdit le stationnaire : il faut planifier le passage T_min → T_max pour arriver à ż ≈ 0 exactement au sol (« hoverslam »). Le cardan met 0,67 s pour un plein débattement, autant que t_att = 1,4 s : toute correction tardive d'inclinaison se paie au toucher.

**Limites connues**
- modèle plan : pas de roulis, ni de lacet, ni de couplage 3D ; ρ constant sur 2,5 km (−22 % en réalité) ; pas de moment aérodynamique ; τ_δ, τ_T, CdA_ax et CdA_lat sont des hypothèses ;
- **T_min = poids pour m = 4 077 kg** : les tirages au-dessus (jusqu'à 4 100 kg en vu, 4 200 kg pour la moitié du non vu) commencent avec T_min légèrement inférieur au poids, le temps de brûler l'excédent (≈ 14 kg/s à T_min). Vérifié par `tests/test_etage.py` ;
- le non vu combine toutes les perturbations à la fois (0 % expert, 5 % politique) : il ne dit pas lesquelles sont infaisables.

## 1. Système (démonstrateur)

| Grandeur | Valeur | Source |
|---|---|---|
| Masse m | 1,293 kg (σ = 14 g) | CAO + matériaux (fiche de paramètres) |
| CdG au-dessus du pivot de cardan, l | 141,5 mm | CAO (fiche de paramètres) |
| Inertie au CdG (corps) | Ixx ≈ Iyy ≈ 0,0322 ; Izz ≈ 0,0030 kg·m² | CAO (fiche de paramètres) |
| Poussée max totale T_max | 25,1 N à mi-charge (plage 21,8-30,8), soit P/P ≈ 1,98 (2,31 batterie pleine, 1,87 batterie basse) | modèle moteur du banc extrapolé à 6S, pertes coaxiales (fiche de paramètres) |
| Cardan | 2 axes, ±15° en commande, butée à 19°, biellettes 1:1, servos STS3032 | CAO |
| Roulis (autour de z_b) | différence des couples de réaction des deux hélices contrarotatives | — |
| Constante de temps moteur τm ; retard moteur | simulateur : τm = 30 ms (plage 20-45 ms) + 10 ms de retard pur ; banc (régime, 41 échelons du 29/10) : médiane τm = 26 ms (5ᵉ-95ᵉ centiles 20-42 ms), retard 4,6 ms → simulateur légèrement pessimiste par rapport au banc | `params/fusee_params.json` (`tau_moteur`, `retard_moteur`) ; `donnees/README.md`, `donnees/identification.py` ; pendule 14/11 : τm 39 ms + 10 ms sur la poussée |
| Servo STS3032 via biellettes (rapport 1,47, pas 1:1) | 364 °/s au cardan (en charge), retard ≈ 23 ms décision → tête au pendule (dont ≈ 10 ms de période de la boucle de l'ESP32) + 4,5 ms de mesure ; le simulateur retient 15 ms commande → tête (`servo_retard`, banc : 17 ms) ; bande morte ≈ 0 | fiche + pendule (ST3025, étude du simulateur fidèle du pendule (`pendule/modele/`)), fiche de paramètres |

**Autorité de commande** (calcul, au stationnaire T = mg = 12,7 N) : moment max = T·sin15°·l = 0,46 N·m, soit α_max = 14,4 rad/s² en tangage et en lacet (28,5 rad/s² à T_max). En roulis, l'autorité dépend du différentiel de régime (kQ·ΔΩ²). Elle est faible et Izz est 10 fois plus petit.

## 2. État, actions, dynamique

**État** (dimension 20 : 3+3+4+3+2+2+2+1, plus les files de retard)

x = [ p ∈ R³, v ∈ R³, q ∈ S³ (quaternion corps→monde), ω ∈ R³ (corps), δ = (δx, δy) (angles de cardan réels), δ̇ (si servo du 2ᵉ ordre), Ω = (Ω1, Ω2) (régimes des rotors), V_bat ]

Il s'y ajoute l'état caché des perturbations w : vent moyen et turbulence (Dryden), biais capteurs, paramètres tirés par épisode.

**Actions** à 50-100 Hz (commande bornée, normalisée [−1, 1] pour le RL)

u = [ δx_cmd, δy_cmd ∈ [−15°, 15°], g1, g2 ∈ [g_min, 1] (gaz des deux moteurs) ]

On utilise de façon équivalente la poussée totale et le différentiel : T_cmd = f(g1) + f(g2), ΔQ_cmd ∝ g1 − g2.

**Dynamique** x_{t+1} = f(x_t, u_t, w_t), intégrée en RK4 à 500 Hz, commande bloquée sur 5 à 10 pas physiques :

- ṗ = v ; m v̇ = R(q)·F_b + m g + F_aéro(v − v_vent, q) + F_sol
- F_b = T(Ω)·[sin δy, −sin δx cos δy, cos δx cos δy] (poussée appliquée au pivot, à −l du CdG sur z_b)
- J ω̇ = r_piv × F_b + τ_roulis(Ω1, Ω2) + τ_gyro(rotors, δ̇) + τ_réaction cardan + τ_aéro − ω × Jω
- Ω̇_i = (Ω_cmd(g_i, V_bat) − Ω_i)/τm, avec un retard pur ; δ̇ = sat((δ_cmd(t − d_s) − δ)·ω_s, ±δ̇_max), saturation à ±15° et butée à 19°
- V_bat = OCV(SoC) − R_int·I(Ω) ; T_i = kT·Ω_i²·(1 − perte coaxiale_i) ; couple de réaction Q_i = kQ·Ω_i²
- Le détail (aérodynamique, contact au sol, effets gyroscopiques) est dans `docs/modele.md`.

**Non-minimum de phase** (calcul linéarisé, tangage, au stationnaire) : X(s)/Δ(s) = (T/m)(s² − T·l/J)/s⁴. Il y a donc un **zéro réel positif à √(T·l/J) = √(12,7 × 0,1415 / 0,0322) ≈ 7,5 rad/s (1,2 Hz)** (étage : 1,7 rad/s, §0). Pour aller vers +x, le cardan pousse d'abord la base vers −x : la fusée part dans le mauvais sens avant de s'incliner. Ce zéro plafonne la bande passante d'une boucle de position et pénalise toute loi qui ne regarde pas en avant.

## 3. Observations : capteurs réels prévus

| Capteur | Mesure | Débit | Bruit et défauts à modéliser | Source |
|---|---|---|---|---|
| ICM-42688-P | gyro, accéléro | 1 kHz (filtré, puis décimé) | densité de bruit gyro ≈ 2,8 mdps/√Hz, accéléro ≈ 70 µg/√Hz (fiche TDK) ; biais lent ; **vibrations des rotors** (repliement de spectre) | fiche |
| BNO085 | orientation fusionnée | 100-400 Hz | erreur de quelques degrés ; retard de fusion | fiche |
| BMP390 | pression → altitude | 25-50 Hz | précision relative ±3 Pa ≈ ±0,25 m ; dérive ; **perturbé par le souffle** près du sol | fiche Bosch |
| GPS u-blox M10 (Foxeer M10Q) | position, vitesse | 5-10 Hz | CEP ≈ 1,5 m en horizontal, vitesse ≈ 0,05 m/s, latence ≈ 100 ms, coupures | fiche u-blox |
| MicoAir MTF-01 | flux optique + télémètre ToF | ≈ 50-100 Hz | portée de quelques mètres seulement (près du sol), bruité dans le souffle | fiche |
| ESC | régimes, courant | 100 Hz+ | — | — |

**Observation de la politique** (même vecteur pour toutes les méthodes) : o_t = [p̂ − p_cible, v̂, R̂ (6D) ou q̂, ω̂, δ_mes, Ω̂, V_bat, u_{t−1}, intégrale de l'erreur XY (option), drapeau de mode]. L'état p̂ et v̂ vient d'un **EKF** commun (IMU + baro + GPS + flux/ToF), simulé avec ses erreurs. On prévoit aussi une variante « observation brute + mémoire (GRU) ». Les retards et les mesures périmées viennent des files du simulateur (méthode du pendule).

## 4. Objectif sur l'horizon

Épisode d'atterrissage : déclenché au temps t0 depuis un état quelconque (bouton), fin au toucher (premier contact détecté), ou à t_max = 20 s, ou en cas d'échec (inclinaison > 60°, sortie du domaine, basculement au sol).

J = Σ_{t=t0}^{t_f−1} [ w_p‖p_xy,t‖² + w_v‖v_t − v_ref(p_t)‖² + w_θ θ_t² + w_ω‖ω_t‖² + w_E P_élec,t Δt + w_Δu‖u_t − u_{t−1}‖² ] + Φ(x_{t_f})

Φ = W_xy‖p_xy‖² + W_vz max(0, |v_z| − v_z,ok)² + W_vh‖v_xy‖² + W_θ θ² + W_ω‖ω‖² + W_bascule·1[basculement] + W_temps·(t_f − t0)

- P_élec = V_bat·I (énergie batterie, au lieu du carburant des articles spatiaux) ; v_ref = profil de descente optionnel, utilisé pour le façonnage comme chez Gaudet 2020.
- **Seuils de succès au toucher** (fixés avant les campagnes) : ‖p_xy‖ ≤ 0,5 m (niveau EmboRockETH), |v_z| ≤ 1,0 m/s, ‖v_xy‖ ≤ 0,3 m/s, θ ≤ 5°, ‖ω‖ ≤ 0,5 rad/s, aucun basculement dans les 2 s qui suivent.

## 5. Contraintes

| Contrainte | Valeur | Dure / molle |
|---|---|---|
| Angle de cardan | \|δx\|, \|δy\| ≤ 15° (butée à 19°) | dure (saturation) |
| Vitesse de cardan | ≤ δ̇_max du servo (364 °/s au cardan ; ≈ 150 °/s en mode étage ; étage : 15 °/s) | dure (physique) |
| Poussée | g_min ≤ g_i ≤ 1 (pas de coupure en vol : un moteur arrêté = perte du roulis) | dure |
| Inclinaison du corps | θ ≤ 35° en vol ; **θ ≤ 10° sous 1 m** (contrainte conditionnelle, cf. Szmuk 2019) | molle (pénalité + comptage des violations) |
| Altitude | z ≥ 0 (pas de toucher avant la fin) | dure |
| Cône de glissement | z ≥ tan(γ)·‖p_xy‖, avec γ ≈ 30-45° près de la cible | molle |
| Vitesse | ‖v‖ ≤ 8 m/s (domaine du modèle aéro et des capteurs) | molle |
| Énergie | SoC ≥ 20 % à l'arrivée | molle |

## 6. Pourquoi l'horizon compte (pourquoi une loi pas à pas sans regard en avant échoue)

1. **Freiner tôt** : la décélération verticale nette est au plus (0,8·P/P − 1)·g ≈ 5,7 m/s² (P/P = 1,98), en gardant 20 % de poussée pour l'attitude. Depuis −8 m/s, il faut **5,6 m** d'arrêt (étage : depuis −60 m/s à 600 m, l'optimum reste à T_min puis passe à T_max pendant les dernières secondes ; allumer trop tôt gaspille, trop tard écrase), plus v·(τm + retard) ≈ 0,4 m. Une loi myope qui ne réagit qu'à l'altitude courante freine trop tard ou trop fort.
2. **Se redresser avant le sol** : décélérer en horizontal demande d'incliner (a_h = g·tanθ ; 5,7 m/s² à 30°, donc 2,2 m et 0,9 s pour annuler 5 m/s). Revenir de 30° à 0° prend ≥ 0,38 s en bang-bang à 14 rad/s², plus la dynamique du servo. Il faut donc **finir la translation avant le dernier mètre** : choix de séquence (« se rapprocher puis se redresser » contre « se redresser puis se rapprocher »).
3. **Zéro instable à 1,2 Hz** : la réponse en position commence dans le mauvais sens (§2). Seule une loi qui anticipe la trajectoire évite le dépassement.
4. **Saturations et retards** : cardan ±15°, vitesse du servo, τm = 30 ms (simulateur ; 26 ms au banc), retards de 10 ms (moteur) et 15 ms (servo) dans le simulateur, gaz bornés. Une commande saturée maintenant se paie plus tard, et seule la prédiction le voit.
5. **Énergie et temps** : compromis entre descendre vite (moins d'énergie en stationnaire) et arriver en douceur. C'est un coût cumulé, pas instantané.

Le MPC (`docs/controle_optimal.md`) traite 1 à 5 explicitement. La politique apprise (`docs/apprentissage.md`) les traite par amortissement du MPC et par l'objectif sur trajectoire complète de PPO.

## 7. Deux modes

| | Mode **drone** (suivi de consigne) | Mode **atterrissage localisé** |
|---|---|---|
| Entrée | consigne p_ref(t) ou v_ref (radiocommande, plan de vol) | bouton → cible fixe p* au sol |
| Objectif | erreur de suivi, stationnaire stable | J du §4 depuis un état **quelconque** du domaine |
| Contrôleur de base | cascade position → vecteur poussée → attitude → cardan/gaz | guidage (polynomial ou convexe) + suivi, ou MPC, ou politique apprise |
| Transition | — | sans à-coup : même boucle d'attitude interne ; u_{t−1} dans l'observation ; le guidage est recalculé dès qu'il s'écarte de l'état courant (comme EmboRockETH) |

L'atterrissage est le mode évalué en priorité (cœur du projet). Le mode drone sert de baseline de stabilisation et de générateur d'états initiaux réalistes au moment du bouton.

## 8. Hypothèses explicites

Corps rigide ; sol plat horizontal à z = 0 connu ; cible connue en coordonnées GPS ; vent horizontal (moyenne + Dryden), sans cisaillement vertical ; masse constante (batterie) ; aérodynamique quasi statique ; effet de sol éventuellement pris comme facteur multiplicatif de la poussée sous ~1 diamètre d'hélice. Pas de panne moteur dans l'évaluation principale (cas limite séparé).
