# Modèle physique 6 DDL de la fusée TVC

Code : `fusee_rl/dynamique.py` (dynamique), `fusee_rl/env.py` (environnement), `fusee_rl/linearisation.py` (équilibre, linéarisation), `fusee_rl/lqr.py` (LQR de validation). Paramètres : `params/fusee_params.json` (fiche de paramètres), complété par `params/fusee_params_provisoire.json` pour les capteurs, le vent, le sol et quelques coefficients (`fusee_rl/params.py`). Toutes les grandeurs sont en SI.

## 1. Repères, état, entrées

- **Monde W** : z vers le haut, origine au sol sur la cible. Gravité g = −g e_z.
- **Corps B** : origine au **pivot du cardan** (CAO), z_B selon l'axe de la fusée vers le nez. x_B et y_B sont les axes des pivots. Le CdG est en c = (0,5 ; 2,3 ; 141,5) mm.
- **Quaternion q** : corps → monde (w, x, y, z), R = R(q).
- **Cardan** : le cadre tourne de δx autour de x_B, le bloc moteur de δy autour de l'axe y du cadre. La direction de poussée est a(δ) = R_x(δx) R_y(δy) e_z = (sin δy, −sin δx cos δy, cos δx cos δy).

| état x (20) | unité | | entrée u (4) | unité |
|---|---|---|---|---|
| p (3) : position du CdG dans W | m | | δx_c, δy_c : consignes de cardan | rad, ±15° |
| v (3) : vitesse du CdG dans W | m/s | | g_h, g_b : gaz des moteurs haut / bas | 0-1 |
| q (4) : attitude | – | | | |
| ω (3) : vitesse angulaire dans B | rad/s | | **perturbations w** | |
| δ, δ̇ (2+2) : cardan | rad, rad/s | | vent V_w (3) dans W | m/s |
| Ω_h, Ω_b (2) : régimes des hélices | rad/s | | bruit de poussée b_T (1), normalisé | – |
| SoC (1) : état de charge | – | | | |

Dans l'environnement, l'action est normalisée : a = [δx_c/15°, δy_c/15°, g_h, g_b].

## 2. Équations du mouvement

- **Translation** : m v̇ = R F_B + F_sol + m g.
- **Rotation** (Euler avec moment cinétique interne) : I ω̇ = M_B − ω × (I ω + h) − ḣ.
  - I : inertie au CdG, cardan au neutre (CAO).
  - Moment cinétique interne : h = J_r (s_h Ω_h + s_b Ω_b) a + I_gx δ̇x e_x + I_gy δ̇y e_y′, avec e_y′ = R_x(δx) e_y.
  - s_h = −1 (hélice haute CW vue de dessus), s_b = +1.
  - ḣ contient le couple de réaction de l'accélération des rotors (J_r Ω̇ a), la gyroscopie du cardan (J_r Ω ȧ) et la **réaction du cardan sur le corps** (I_g δ̈).
- **Attitude** : q̇ = ½ q ⊗ (0, ω), q renormalisé après chaque pas.
- **Intégration** : RK4 à pas fixe dt = 2 ms (500 Hz). La commande est tenue sur n_sous = 5 pas (100 Hz).
- **Précision** : on force `jax_default_matmul_precision = highest`. En TF32, le défaut sur GPU récent, l'erreur relative de 10⁻³ sur R faussait la pénétration au sol (~0,4 mm) de 15 % de la force : bogue trouvé pendant les tests.

## 3. Forces et moments (dans B, bras r_i = point − c)

| terme | modèle | paramètres (fiche) |
|---|---|---|
| Poussée | T_i = k_T κ_i K_obs Ω_i² f_in, appliquée au pivot selon a(δ + δ_0) | k_T 1,57·10⁻⁶, κ_h 0,98, κ_b 0,747, K_obs 0,96 ; δ_0 désalignement (jeu) tiré dans ±servo_jeu/2 |
| Avance / anneau tourbillonnaire | voir encadré ci-dessous | k_p 0,0195, coefficients de Leishman, vrs_bruit 0,25 |
| Couple de roulis | M = −(s_h Q_h + s_b Q_b) a, Q_i = k_Q κ_Q,i Ω_i² (réaction de l'air) | k_Q 1,62·10⁻⁸, κ_Q,b 0,95 |
| Moteurs | Ω̇ = (Ω_ss(g, V_b) − Ω)/τ_m ; régime établi du modèle physique : d(g) V_b = R I + K_t Ω, K_t I = Q_0 + k_Q Ω², d = d0 + d1 g | τ_m 30 ms, retard ESC 10 ms (tampon), R 0,11 Ω, Q_0 10 mN·m |
| Batterie | V_b = OCV(SoC) − R_int I_b, I_b = Σ(R I² + K_t Ω I)/V_b + 0,6 A ; SoC̊ = −I_b/(3600 C) | OCV par cellule (table), R_int 39 mΩ, 1,3 Ah |
| Traînée de quantité de mouvement (air ingéré) | F = −c_ram √(T m g) (v_r − (v_r·a) a), au point z_ram | c_ram 0,025 s/m, z_ram 0,05 m (incertain : 0-0,10) |
| Fuselage, écoulement transverse | 24 bandes (4 tronçons × 6) : F_k = −½ ρ C_d,⊥ D_k L_k ‖v_⊥,k‖ v_⊥,k (v local, rotation comprise : amortissement) | C_d,⊥ 1,0, tronçons CAO |
| Fuselage, portance linéaire | Barrowman hors ailerons, mélange montée/descente s = ½(1 + tanh(v_z/0,5)) : F_i = −½ ρ A_ref C_Nα,i ‖v‖ v_⊥(z_i) | montée : nez 0,31, transition 1,69 ; descente : culot 2,0, rétreint −1,69, nez −0,31 (±60 %) |
| Traînée axiale | −½ ρ C_D A_ref \|v_z\| v_z, C_D 0,9 en montée et 1,1 en descente | A_ref = π 0,165²/4 |
| Ailerons (3 plaques radiales, corde selon z) | F_k = −½ ρ S (C_Nα,1 v_n \|v_z\| + C_d,⊥ \|v_n\| v_n) n_k, au centre (r = 116 mm, z = −52 mm), avec C_Nα,1 = C_Nα,3 ail A_ref /(1,5 S) | S 2 970 mm², C_Nα 1,04 (réf. A_ref) |
| Sol (z = 0) | 16 points : 3 patins (r = 150 mm, z = −106 mm), 12 points de la jupe, la pointe du nez. F_n = max(0, k δ − c ż), frottement −μ F_n v_t/√(v_t² + ε²) | k 10⁴ N/m, c 60 N·s/m, μ 0,6, ε 0,08 m/s |
| Servos de cardan | Consigne retardée (bus, 15 ms) et saturée à ±15° ; cascade : δ̇_d = sat_v((δ_c − δ)/τ_s), δ̈ = sat_a(k_v (δ̇_d − δ̇)) ; butée à 19° (ressort raide) | τ_s 20 ms, v_max 364°/s, a_max 1 500 rad/s², k_v 200 /s |

**Avance et anneau tourbillonnaire.**
- v_in = (vitesse du pivot par rapport à l'air) · a, positive en montée.
- On calcule l'écart d'écoulement à travers le disque Δλ, puis f_in = 1 − Δλ/(k_p Ω) :
  - **montée** : Δλ = v_in (loi d'avance identifiée au pendule) ;
  - **descente** : Δλ = v_in + v_i(v_in) − v_h, où v_i/v_h = (κ + k1 x + … + k4 x⁴)/κ est la loi empirique de Leishman (x = v_in/v_h ∈ [−2, 0]), normalisée pour donner v_h en stationnaire ;
  - v_h = √(T/(2ρA)), environ 20 m/s.
- Bruit de poussée : f_in est multiplié par (1 + 0,25 I(x) b_T), où b_T est un processus d'Ornstein-Uhlenbeck (τ = 0,15 s) et I(x) une bosse centrée sur x = −0,75 (largeur 0,3).

**Vent** (`env.py`) :
- vent moyen horizontal, tiré par épisode ;
- turbulence de type Dryden simplifiée : un 1er ordre par axe, τ = L/V (L = 30 m, V = max(‖v − V_moy‖, 2 m/s)), σ_w = 0,6 σ_u ;
- rafale « 1 − cos » optionnelle.

## 4. Environnement (`fusee_rl/env.py`)

- **API fonctionnelle** :
  - `reset(key, cfg, p, plages) → (état, obs)` ;
  - `step(état, a, cfg) → (état, obs, r, fini, info)` ;
  - `step_auto_reset` pour PPO.
  - Tout est jit/vmap.
- **Classe `FuseeEnv`** (API Gymnasium, sans dépendance) : N environnements, tableaux numpy, `terminated` / `truncated`.
- **Retards** :
  - tampon des commandes au pas physique : servo 15 ms, ESC 10 ms ;
  - tampon des mesures au pas de commande : baro 20 ms, flux 20 ms, GPS 100 ms, plus une tenue à 10 Hz.
- **Observation (31)** : chaque voie est bruitée selon la fiche, avec les biais tirés par épisode.

  | voies | contenu |
  |---|---|
  | 3 + 3 | gyro, accéléromètre (force spécifique) |
  | 4 | quaternion de l'AHRS, bruit 0,5° |
  | 1 | baromètre (bruit 5 cm + dérive) |
  | 3 + 3 | GPS position et vitesse |
  | 2 | télémètre (distance, validité ; portée 8 m, inclinaison < 30°) |
  | 3 | flux optique (vitesse horizontale dans B, validité) |
  | 2 | régimes (télémétrie ESC) |
  | 2 | cardan (codeur 0,06°) |
  | 1 | tension batterie |
  | 4 | action précédente |

  `obs_parfaite=True` donne l'état vrai (baselines « oracle »).
- **Randomisation** (`params.tirer`) :
  - chaque scalaire qui a une plage dans la fiche ;
  - CdG ± (2 mm en xy, 5 mm en z) ;
  - inertie ±15 % par axe ;
  - désalignement du cardan.
- **États initiaux** : x, y ∈ ±20 m, z ∈ [5, 30] m, v ∈ ±5 m/s, inclinaison ≤ 30°, lacet quelconque, régimes au stationnaire, SoC ∈ [0,6 ; 1].
- **Fins d'épisode** :

  | issue | condition |
  |---|---|
  | posé (succès) | 3 patins au sol, ‖v‖ < 0,3 m/s, ‖ω‖ < 0,5 rad/s, inclinaison < 10°, pendant 0,5 s |
  | écrasé | premier contact à plus de 3 m/s |
  | basculé | au sol, inclinaison > atan(r_pied/2/h_CdG) ≈ 17°, ou jupe / nez au sol |
  | sorti | hors de la boîte de 60 m |
  | tronqué | t_max = 20 s |

- **Récompense par défaut** :
  - −dt × coût quadratique (position, vitesse, inclinaison, ω, cardan) ;
  - succès : + 100 (1 − min(‖xy‖, 5 m)/5 m) ;
  - échec : −100.
  - Les campagnes d'évaluation utilisent leurs propres critères de succès (`docs/controle_optimal.md` §4).

## 5. Négligé, et pourquoi

| négligé | raison |
|---|---|
| Déplacement du CdG avec δ | partie mobile équilibrée à < 1 mm du pivot : erreur < 0,2 mm sur le CdG global ; inertie de la partie mobile dans I au neutre |
| Couplage translationnel du cardan (masse mobile) | idem, CdG mobile au pivot |
| Jeu dynamique du servo | remplacé par un désalignement fixe par épisode (±0,17°) ; un vrai jeu ferait un cycle limite de petite amplitude |
| Interaction hélices / ailerons, effet de sol sur la poussée | ailerons hors du disque (r > 85 mm > R_hélice 65 mm) ; l'effet de sol (h < 1 D) augmente la poussée de quelques % juste avant le toucher et va dans le sens de la sécurité |
| Écoulement interne (admission → jet) dans l'aérodynamique | non modélisable sans CFD ; couvert par les plages larges (C_Nα descente ±60 %, c_ram, z_ram) |
| Anneau tourbillonnaire : hystérésis, couple | loi moyenne de Leishman + bruit ; la commande doit l'éviter (freiner tôt) |
| Flexibilité, vibrations, couple d'hélice transitoire au démarrage | hors bande de la commande (> 50 Hz) |
| Terre ronde, Coriolis, variation de ρ et g | vols < 100 m |

## 6. Linéarisation et équilibre

- **Équilibre** (`linearisation.equilibre`) : Newton sur 8 inconnues (2 inclinaisons, 2 angles de cardan, 2 régimes, 2 gaz) et 8 équations (accélérations linéaire et angulaire nulles, régimes établis). Il est valable aussi dans un vent constant (continuation sur la vitesse du vent : `equilibres_vent`).
- **Linéarisation** : état réduit z (18) = [p, v, η (petite rotation dans B), ω, δ, δ̇, Ω] ; jacobiennes exactes par `jax.jacfwd`.
- **Résultats en stationnaire** (fiche de paramètres), détails dans `experiences/resultats_b/stabilite.json` :
  - une paire de pôles réels **instables** à **+1,97 et +1,98 s⁻¹** (constante de temps de 0,5 s ; `experiences/resultats_b/stabilite.json`) : couplage translation-attitude par la traînée de quantité de mouvement appliquée sous le CdG ;
  - pôles des servos (−100) et des moteurs (−33) ;
  - amortissement vertical −0,23 s⁻¹ (loi d'avance) ;
  - intégrateurs.
- **Commandabilité** :
  - rang 18/18 avec les 4 entrées ;
  - 17 sans le second moteur (un régime n'est plus commandable) ;
  - 12 sans le cardan.

## 7. Validation (chiffres : `experiences/resultats_b/validation.json`, figure `docs/figures/b_validation.png`)

| vérification | résultat | test |
|---|---|---|
| chute libre sans air (3 s) | écart max 5,9·10⁻⁵ m (RK4 float32) | `test_chute_libre` |
| sans poussée ni frottement (10 s, ω ≈ 6 rad/s) | énergie : dérive relative 7·10⁻⁵ ; moment cinétique (monde) 2·10⁻⁶ | `test_conservation_energie_moment` |
| quaternion | ‖q‖ − 1 ≤ 1,2·10⁻⁷ avec renormalisation (RK4 brut : 2·10⁻³ après 3 s) | `test_quaternion_norme` |
| stationnaire | Newton résidu < 2·10⁻³ ; dérive < 1 cm en 1 s ; gaz ≈ 0,56 / 0,58 | `test_stationnaire` |
| poussée max / poids | 2,3 batterie pleine (fiche : 29,3 N) | `test_unites_et_ordres_de_grandeur` |
| linéarisation | jacobiennes exactes = différences finies ; pôles +1,98 / +1,97 (instables), −0,23, −1,15 ± 1,8 j (×2), moteurs −33 / −36, servos −100 (×4), intégrateurs | `test_linearisation_poles_commandabilite` |
| commandabilité | rang 18/18 (4 entrées) ; 17 sans le 2ᵉ moteur ; < 18 sans cardan | idem |
| symétries | invariance en lacet ; miroir ±δx | `test_invariance_lacet`, `test_symetrie_miroir_cardan` |
| sol | repos sur 3 patins (pénétration m g / 3k) ; basculement au-delà de ≈ 17° ; chute de 0,5 m : pic 45 × poids, rebond 45 mm | `test_repos_au_sol`, `test_basculement` |
| retards | servo 15 ms, GPS 100 ms + tenue 10 Hz retrouvés exactement | `test_retard_servo`, `test_retard_gps` |
| cardan (échelon 10°) | t₉₀ = 58 ms (retard 15 ms + vitesse 364 °/s + τ 20 ms) | figure |
| débit GPU (RTX 5090, environnement complet, retards et capteurs) | 4 096 env. : 8,4·10⁶ pas physiques/s ; 65 536 env. : 4,9·10⁷ pas/s (9,9·10⁶ pas de commande/s) | `test_debit_gpu`, `b_debit_gpu.png` |

## 8. Stabilité : la poussée vectorielle seule suffit-elle ? (`experiences/b_stabilite.py`)

Résumé (détail et chiffres : `experiences/resultats_b/stabilite.json`) :
- autorité TVC à 15° : 0,46 N·m au stationnaire (14,5 rad/s²), 1,07 N·m à poussée max ; balourds 0,03-0,07 N·m, jeu du cardan 0,005 N·m : marges ×7 à ×15 ;
- l'instabilité du stationnaire (+1,98 s⁻¹) vient de la traînée de quantité de mouvement des hélices appliquée 9 cm sous le CdG ; elle se stabilise sans difficulté par la commande (LQR conçu pour un retard du servo de 10 ms : stable jusqu'à 80 ms de retard réel, instable à partir de 81 ms ; conçu sans modèle du retard : instable à partir de 74 ms. Calcul au pas de 1 ms ; la grille de 10 ms de `experiences/b_stabilite.py` donne « 90 ms » = premier point instable, et la figure `b_poles_marge_retard.png` montre la perte de stabilité vers 75-80 ms) ;
- vent : le stationnaire tient sans échec jusqu'à 3 m/s, 6,6 % d'échecs à 6 m/s (turbulence σ = 1,5 m/s, rafale 3 m/s), 33 % à 10 m/s ; cardan d'équilibre à 15° pour un vent constant de 11,5-14,5 m/s ;
- les **ailerons dégradent** la tenue au vent en stationnaire / descente (force latérale sous le CdG) ; les retirer gagne 3-5 m/s ; baisser le CdG de 3 cm aide un peu, le monter de 3 cm nuit beaucoup.
