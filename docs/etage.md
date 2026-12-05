# Étage réutilisable de classe CALLISTO — baselines, non vu découpé, faisabilité, généralisation

Modèle, expert et politique du premier modèle de l'étage : `docs/apprentissage.md` §6.

## 1. Protocole figé AVANT toute évaluation (22/11/2026)

Cette section a été versionnée seule, avant le premier calcul sur une batterie de test, et n'a plus été modifiée ensuite ;
les entorses sont listées au §8 « Limites ».

### 1.1 Batteries de test (`fusee_rl/etage/batteries.py`)
- 7 batteries de N = 1 000 épisodes : **vu, U-cardan, U-vent, U-etats, U-poussee, U-modele, U-tout**.
- Chaque U-x = conditions vues + **un seul** facteur pris dans la plage « non vu » du premier modèle (`docs/apprentissage.md` §6) :
  - U-cardan : 10 °/s et τ_cardan + 50 ms ;
  - U-vent : vent 10-15 m/s + rafale de 5 m/s ;
  - U-etats : départs non vus (altitude, vitesses, inclinaison, ω, masse 3 800 / 4 200 kg) ;
  - U-poussee : poussée −5 % ;
  - U-modele : bras ±8 %, inertie ±25 %, aéro × 0,7-1,3 (ajoutée aux quatre batteries précédentes) ;
  - U-tout : tout combiné, même définition que l'ancien « non vu » de E (nouveaux tirages).
- Une seule graine de test, `GRAINE_TEST_H = 20261303`, pour toutes les batteries : l'épisode i a le même tirage de
  base partout (appariement entre batteries). « vu » rejoue exactement le test vu du premier modèle.
- Les graines de test ne servent qu'à l'évaluation finale. Réglage, entraînement et sélection : graines 7777
  (validation vu), 7878 (validation E), 8500 + g (CMA-ES), 9000 + i (DAgger).

### 1.2 Méthodes comparées (mêmes mesures bruitées, mêmes contraintes, même toucher à 0,1 m, mêmes critères)
1. **Expert E v1** et **expert E v2** (premier modèle, inchangés ; v2 = correctif `h_courbe`, documenté dans `docs/apprentissage.md` §6).
2. **Politique amortie E** (premier modèle, inchangée).
3. **Baseline publiée : guidage convexe 3 DDL rejoué à 2 Hz + attitude PD** (architecture de Lee & Lee 2023 et du
   « LQR » de Carradori 2024) : SOCP à convexification sans perte (Açıkmeşe & Ploen 2007, code de `experiences/c2_verif_convexe.py`) ramené au plan,
   masse maximale finale, durée de vol libre (recherche unidimensionnelle), traînée évaluée le long du plan précédent,
   perturbation estimée comme l'expert ; mêmes gains d'attitude et même phase terminale que l'expert v2.
   Réglages fixés a priori ; mise au point sur les graines de validation vu / E seulement.
4. **Cascade PID réglée par CMA-ES** (comme dans `docs/controle_optimal_v2.md`) : profil de freinage vertical + PD horizontal + attitude PD,
   intégrales ; deux réglages : sur « vu » et sur « E » (graines 8500 + g), sélection sur la validation de la même
   distribution (7777 ou 7878).
5. **Politique amortie élargie** : DAgger sur la distribution d'entraînement élargie **E** (`tirer_elargi`, définie
   ci-dessus et figée : chaque U-x reste hors de E sur au moins un axe). Expert étiqueteur : expert v2, éventuellement
   amélioré **sur E seulement** (graines d'entraînement et de validation E). Variante : enseignant privilégié
   (paramètres et état vrais). Itération et variante retenues : **meilleur succès sur la validation E (7878)** ;
   la validation vu (7777) est rapportée, pas utilisée pour choisir.

### 1.3 Oracle de faisabilité (même logique que `fusee_rl/controle/oracle.py`)
- **Preuve de faisabilité** : un contrôleur à connaissance parfaite (paramètres vrais, état vrai sans bruit,
  perturbation exacte) réussit l'épisode dans le simulateur vrai (même scénario, même physique). Plusieurs oracles
  peuvent être essayés ; un seul succès suffit.
- **Preuve d'impossibilité** : borne de freinage vertical (poussée maximale vraie dès t = 0, masse minimale,
  traînée majorée) : si même ainsi |v_z| > 2 m/s au sol, l'épisode est impossible.
- Rapport : faisable / impossible / indéterminé par épisode, et **succès parmi les cas faisables**.

### 1.4 Statistiques
- Succès avec IC de Wilson à 95 % ; comparaisons appariées par McNemar exact (bilatéral).
- Ergols, |x|, v_z au toucher : moyenne et IC bootstrap ; classes d'échec de `fusee_rl/etage/evaluation.py`.

## 2. Ce qui a été construit

| fichier | rôle |
|---|---|
| `fusee_rl/etage/batteries.py` | 7 batteries figées + distribution d'entraînement élargie E (§1) |
| `fusee_rl/etage/simulation_h.py` | boucle fermée de E généralisée : contrôleur fabriqué **par épisode** (réglage vectorisé, oracle à paramètres vrais, option sans bruit) ; identique bit à bit à `evaluation.simuler` (testé) |
| `fusee_rl/etage/socp.py`, `convexe.py` | **baseline publiée** : SOCP à convexification sans perte (A&P 2007) ramené au plan, re-résolu à 2 Hz depuis l'état mesuré, t_f libre, traînée le long du plan précédent, même observateur, même phase terminale et même attitude PD que l'expert v2 ; SOCP en sous-processus via `jax.pure_callback` |
| `fusee_rl/etage/cascade.py` | cascade PID (profil de freinage, PD horizontal, intégrales, attitude PD), 12 gains réglés par CMA-ES |
| `fusee_rl/etage/oracle.py` | oracle de faisabilité : expert à connaissance parfaite (paramètres et état vrais, perturbation exacte) ; borne de freinage vertical optimiste |
| `fusee_rl/etage/dagger_h.py` | DAgger sur E, enseignant nominal ou **privilégié** (étiquettes de l'oracle, l'élève ne voit que des mesures bruitées) |
| `experiences/h_*.py` | réglages, DAgger, évaluation, oracle, benchmark, analyse (§9) |
| `tests/test_etage.py` | 7 tests (batteries, chute libre, simulation généralisée, SOCP sur Lee & Lee, borne de freinage, paramètres vrais) |

- **Expert v3** : l'expert v2, avec sa phase terminale et son attitude (10 paramètres : freinage 3,3 m/s², phase terminale sous 60 m au lieu de 40, gains d'attitude 2,2 et 2,0, marge de poussée 0,98) **réglées par CMA-ES sur E** (graines 9500 + g ; validation E 7878 : 80,2 → 99,0 %). Le guidage iLQR n'est pas touché.
- **Cascades** : CMA-ES (100 générations × 24 jeux × 512 tirages, environ 5 min de GPU). Réglée sur vu : validation vu 99,2 %. Réglée sur E : validation E 96,6 %.
- **DAgger élargi** : 4 variantes (enseignant v2 ou v3, nominal ou privilégié), 1 clonage + 6 itérations de 2 048 épisodes, MLP 16-64-64-2 (comme E). Retenue par la règle figée (meilleure validation E) : **enseignant privilégié v3, itération 3** (validation E 94,6 %, vu 98,8 %). L'enseignant v3 nominal suit de près (94,4 %) ; les deux sont rapportés.

![](figures/h_dagger.png)

## 3. Résultats par batterie (N = 1 000 appariés, graine 20261303 ; tableau complet : `experiences/resultats_h/tableau.md`)

| méthode | vu | U-cardan | U-vent | U-etats | U-poussee | U-modele | U-tout |
|---|---|---|---|---|---|---|---|
| expert E v2 | 97,4 | 95,1 | 78,8 | 59,2 | **0,0** | 87,4 | 0,1 |
| **guidage convexe 2 Hz + PD (publié)** | 97,5 | 97,3 | 82,7 | 39,5 | **0,0** | 96,0 | 0,0 |
| cascade PID CMA-ES (réglée sur vu) | 99,3 | 30,7 | 97,1 | 71,1 | 100 | 96,4 | 65,9 |
| cascade PID CMA-ES (réglée sur E) | 99,6 | 80,8 | 97,1 | 95,1 | 100 | 99,1 | 77,4 |
| expert v3 (terminal réglé sur E) | 99,6 | 99,8 | 99,7 | 96,5 | 96,2 | 99,5 | **82,4** |
| politique amortie E (d'origine) | 97,4 | 97,1 | 88,0 | 49,3 | 30,9 | 91,3 | 6,6 |
| amortie élargie (enseignant v3) | 99,0 | 99,0 | 98,5 | 92,8 | 80,1 | 98,6 | 59,0 |
| **amortie élargie (enseignant privilégié v3, retenue)** | 98,6 | 98,6 | 98,9 | 89,5 | **100** | 98,0 | **78,5** |
| épisodes prouvés faisables (oracle) | 99,9 | 99,9 | 99,7 | 98,0 | 100 | 99,7 | 94,3 |

IC de Wilson à 95 % : ±0,5 à ±1 point vers 99 %, ±2,5 à ±3 points vers 80 %, ±3 points vers 50 % (valeurs exactes dans `tableau.md`).

**McNemar** (exact, bilatéral ; « retenue seule / autre seule ») :
- contre la politique d'origine : U-tout 721 / 2 (p = 10⁻²¹²), U-poussee 691 / 0, U-etats 411 / 9 ; elle est aussi meilleure sur le vu (12 / 0, p = 5·10⁻⁴) ;
- contre le guidage convexe publié : meilleure partout (vu 18 / 7, p = 0,04 ; U-tout 785 / 0) ;
- contre la cascade réglée sur E : U-cardan 189 / 11 (p = 5·10⁻⁴³), U-vent 22 / 4 ; moins bonne sur U-etats (6 / 62) et le vu (0 / 10) ; égale sur U-tout (197 / 186, p = 0,61) ;
- contre l'expert v3 : moins bonne de 1 à 7 points (U-tout 95 / 134, p = 0,01 ; U-etats 12 / 82), sauf sur U-poussee (38 / 0) ;
- expert v3 contre v2 : meilleur sur toutes les batteries (U-poussee 962 / 0, U-tout 823 / 0).

![](figures/h_succes_batteries.png)

### Ce que le découpage apprend
1. **Le « 0 % non vu » du premier modèle venait d'un seul facteur : la poussée réelle −5 %.** Sur U-poussee, l'expert v1/v2 et le guidage convexe (même phase terminale) font 0 %, tous en touchers trop durs (99 %). La phase terminale suit un profil de freinage par anticipation m(g + a)/cos, calculé avec la poussée nominale : sans marge ni intégrale, 5 % de poussée en moins fait toucher à plus de 2 m/s.
2. Les autres facteurs, pris seuls, coûtent à l'expert v2 de 2 à 38 points : cardan à 10 °/s −2, modèle −10, vent −19 (inclinaison au toucher), départs non vus −38 (hors cible).
3. **La baseline publiée** (guidage convexe 2 Hz) égale l'expert iLQR sur le vu (97,5 contre 97,4 %, p = 1) et consomme le moins (524 kg contre 541). Elle hérite de la même faiblesse terminale (U-poussee 0 %) et décroche sur les départs non vus (39,5 % : son plan, rejoué entre deux résolutions, finit hors cible).
4. **Un PID bien réglé égale tout sur la distribution de réglage** (99,6 % sur le vu), mais il est fragile hors de cette distribution : avec un cardan plus lent, 31 % (réglé sur vu, 55 % de pertes de contrôle) ou 81 % (réglé sur E). C'est la même conclusion que pour le démonstrateur (`docs/controle_optimal_v2.md`).
5. **La généralisation de la politique vient surtout de l'enseignant** :
   - DAgger sur E avec l'expert v2 : 0 % sur U-poussee et 5,6 % sur U-tout, aussi mauvais que l'enseignant ;
   - avec l'expert v3 : 80 % et 59 % ;
   - avec l'**enseignant privilégié**, qui étiquette en connaissant la vraie poussée : la politique apprend à se servir de son observateur de perturbation et compense la poussée manquante (U-poussee 100 %, contre 96,2 % pour l'expert v3 qu'elle imite).

## 4. Faisabilité (oracle, `experiences/resultats_h/oracle.json`)

| | vu | U-cardan | U-vent | U-etats | U-poussee | U-modele | U-tout |
|---|---|---|---|---|---|---|---|
| prouvés faisables | 999 | 999 | 997 | 980 | 1 000 | 997 | 943 |
| prouvés impossibles | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| indéterminés | 1 | 1 | 3 | 20 | 0 | 3 | 57 |
| retenue, % des faisables | 98,7 | 98,7 | 99,2 | 91,3 | 100 | 98,3 | 78,5 |
| meilleur contrôleur réel, % des faisables | 99,7 (cascade E) | 99,8 (v3) | 99,7 (v3) | 97,3 (v3) | 100 | 99,6 (v3) | 84,4 (v3) |

- Oracles (dans l'ordre, chacun seulement sur les épisodes encore non prouvés) : expert v2 privilégié (il prouve 36 à 99 % selon la batterie), 3 variantes du même, puis 2 cascades privilégiées. Chaque succès est une trajectoire réelle du simulateur vrai.
- **Aucune impossibilité** : même avec la poussée maximale vraie, sans traînée favorable, l'étage peut s'arrêter au plus bas à 1 188 m (U-tout), bien au-dessus du sol. À cette échelle, le freinage n'est jamais le facteur limitant ; ce qui manque, c'est la commande.
- Contrôle de cohérence : aucun succès d'une méthode sur un épisode certifié impossible (il n'y en a pas) ; le taux parmi les faisables est une borne haute (les indéterminés sont exclus).

![](figures/h_faisabilite.png)

## 5. Cas benchmark de Lee & Lee rejoué en boucle fermée (`experiences/resultats_h/benchmark.json`)

- Départ : 600 m, déport (50, −50) m, vitesse (−60 ; −10, 10) m/s, 4 000 kg. Le cas est plan : x0 = 70,7 m, v_x0 = −14,1 m/s vers la cible.
- **Hypothèses** : départ vertical, sans vent, 200 tirages de bruit de mesure.
- Publié : **247,40 kg, 12,12 s**. Ce chiffre vient d'une trajectoire optimisée en 6 DDL, rapportée par Carradori 2024.

| | succès | ergols | durée |
|---|---|---|---|
| borne convexe plane (boucle ouverte, sans traînée ni attitude) | — | 247,4 kg | 11,25 s |
| politique élargie retenue | 200 / 200 | 326,3 ± 0,4 kg | 18,5 s |
| expert v3 | 200 / 200 | 335 ± 9 kg | 19,1 s |
| cascade CMA-ES (E) | 200 / 200 | 309,1 kg | 17,2 s |
| expert v1 = v2 | 193 / 200 | 316 ± 13 kg | 17,7 s |
| guidage convexe 2 Hz + PD | 0 / 200 | 293 kg | 16,0 s |

- **Le solveur reproduit le chiffre publié à 0,01 % près** : 247,43 kg contre 247,40 kg (test `test_guidage_convexe_plan_reproduit_lee_et_lee`).
- **En boucle fermée, avec un cardan lent et des marges, il faut 25 à 35 % d'ergols de plus.** Raisons : départ vertical, toucher à environ 1 m/s, profil terminal prudent, marges de poussée.
- La baseline convexe arrive avec |v_x| = 2,7 m/s (seuil : 1,5 m/s) : son plan se termine à 45 m, et la phase terminale ne rattrape pas l'écart.
- L'oracle v2 sans bruit échoue de justesse : θ = 3,16° au toucher sur GPU, pour un seuil de 3° ; sur CPU, il réussit avec 2,33°. C'est l'ordre de grandeur du non-déterminisme numérique, voir le §8.

![](figures/h_benchmark.png)

## 6. Calcul
- Politique amortie : 10,7 kFLOP par décision, inchangé depuis le premier modèle (MLP 16-64-64-2).
- Expert : environ 1 MFLOP par résolution iLQR à 10 Hz.
- Guidage convexe : 3 SOCP (Clarabel) toutes les 0,5 s, de 15 à 45 ms chacun sur un cœur CPU.
- Cascade : quelques dizaines de FLOP par pas.

## 7. Conclusions
- Étage de classe CALLISTO (4 t, T_min > poids, cardan de 15 °/s) : sur 7 000 épisodes de test, **94 à 100 % des cas non vus sont prouvés faisables** par un oracle à connaissance parfaite ; les échecs viennent des contrôleurs, pas de la physique.
- Le non vu découpé facteur par facteur montre que **le 0 % non vu d'origine venait d'un seul facteur : une poussée réelle inférieure de 5 %**. Expert et guidage convexe publié tombent à 0 % sur ce seul facteur.
- **La politique amortie élargie (DAgger, enseignant privilégié) passe de 6,6 % à 78,5 % sur le non vu combiné** (McNemar p < 10⁻²⁰⁰), et de 30,9 % à 100 % sous une poussée −5 %, pour 10 kFLOP par décision.
- Baseline publiée (guidage convexe à 2 Hz + PD d'attitude) : 97,5 % sur le vu, avec le moins d'ergols (524 kg), mais 0 % dès que la poussée manque de 5 %.
- Un PID réglé par CMA-ES égale tout sur sa distribution de réglage (99,6 %), mais tombe à 31-81 % avec un cardan plus lent.
- Solveur de guidage reproduit : 247,43 kg contre 247,40 kg publiés (Lee & Lee). En boucle fermée avec un cardan lent : 326 kg.

## 8. Limites et entorses
1. **Ordre des opérations.** Batteries et règles versionnées avant tout calcul. Les tests des méthodes déjà figées (convexe, cascades, experts, politique E) ont été lus avant la fin des deux DAgger v3. Ces DAgger et leur règle de choix étaient alors déjà lancés, sans intervention possible. Aucune méthode n'a été modifiée après lecture d'un test.
2. **La distribution E a été définie en connaissant les PLAGES des batteries U** (pour rester en dehors sur au moins un axe, ce qui est testé), pas leurs résultats. L'expert v3 et les cascades E sont réglés sur E. Sur les axes où E chevauche une batterie U (vent jusqu'à 12 m/s, départs), le test est en partie une interpolation.
3. **T_min < poids au départ pour m0 > 4 077 kg.** Cela concerne une partie du vu (3 900-4 100 kg) et les départs à 4 200 kg (U-etats, U-tout). Le cadrage « T_min > poids » ne vaut alors qu'après 2 à 9 s de combustion à T_min (14,5 kg/s), pendant la descente rapide initiale, encore à plusieurs centaines de mètres au moins (vérifié par `tests/test_etage_modele.py`). Les plages, figées, n'ont pas été corrigées.
4. **La baseline convexe garde la phase terminale de l'expert v2** (choix a priori, §1.2). Son 0 % sur U-poussee vient de cette phase terminale, pas du guidage convexe. Une variante « convexe + terminal v3 » n'a pas été évaluée : elle aurait été conçue après lecture des tests.
5. **Choix de la politique retenue** : la règle donne l'enseignant privilégié v3 à 94,6 % en validation E, contre 94,4 % pour v3 nominal ; l'écart est dans le bruit (±2 points sur 500 épisodes). Sur le test, la variante privilégiée est meilleure sur U-poussee et U-tout, moins bonne sur U-etats.
6. **Une seule graine d'entraînement** par variante DAgger et par réglage CMA-ES.
7. **Oracle « dans le modèle »** : faisable veut dire faisable dans ce simulateur plan, avec connaissance parfaite. Les indéterminés (jusqu'à 5,7 % sur U-tout) sont exclus du « % des faisables ».
8. **Modèle plan**, hypothèses sur τ, CdA et le toucher à 0,1 m (premier modèle) ; pas de 6 DDL, pas de moment aérodynamique.
9. **Non-déterminisme GPU** : l'oracle du benchmark donne θ = 3,16° sur GPU et 2,33° sur CPU. Les relances varient de ±1 point.

## 9. Refaire (durées indicatives sur un GPU partagé)
```
S="env XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.22"
$S .venv/bin/python experiences/h_cmaes_cascade.py --dist vu --gen 100 --pop 24 --n_train 512      # ≈ 5 min
$S .venv/bin/python experiences/h_cmaes_cascade.py --dist E  --gen 100 --pop 24 --n_train 512      # ≈ 5 min
$S .venv/bin/python experiences/h_cmaes_expert.py                                                   # expert v3, ≈ 40 min
for e in nominal privilegie; do for x in v2 v3; do
  $S .venv/bin/python experiences/h_dagger.py --enseignant $e --expert $x; done; done              # ≈ 30 min chacun
$S .venv/bin/python experiences/h_evaluation.py --methodes expert_v1,expert_v2,expert_v3,convexe,cascade_vu,cascade_E,amortie_E,amortie_elargie_nominal,amortie_elargie_privilegie,amortie_elargie_nominal_v3,amortie_elargie_privilegie_v3
                                                     # experts ≈ 1-2 min par batterie, politiques ≈ 10 s, convexe ≈ 3 min (9 processus)
$S .venv/bin/python experiences/h_oracle.py                                                         # ≈ 6 min par batterie
$S .venv/bin/python experiences/h_benchmark.py 200 expert_v1,expert_v2,expert_v3,convexe,cascade_vu,cascade_E,amortie_E,amortie_elargie_nominal_v3,amortie_elargie_privilegie_v3
JAX_PLATFORMS=cpu .venv/bin/python experiences/h_analyse.py                                         # tableau.md + figures h_*.png (< 1 min)
JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_etage.py                                # 7 tests, ≈ 10 s
```
