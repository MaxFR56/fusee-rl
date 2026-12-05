# Contrôle optimal v2 : pourquoi pas 100 %, borne a posteriori, nouveaux contrôleurs

Code : `fusee_rl/controle/{oracle,relaxation,reglage,lqr_integral,mpc_plus}.py`. Scripts : `experiences/f_*.py`. Résultats : `experiences/resultats_f/`, avec le tableau complet dans `experiences/resultats_f/tableau.md`. Figures : `docs/figures/f_*.png`. Mêmes simulateur, estimateur, contraintes, critères de succès et 1 000 épisodes appariés par batterie que `docs/controle_optimal.md` et `docs/apprentissage.md` (graine de test 20261203 + indice).

## 1. La question et la réponse courte

> Question : pourquoi aucun contrôleur n'atteint-il 100 % de succès, et un contrôle optimal mieux réglé (LQR, PID, MPC) le pourrait-il ?

- **Sur le cas nominal (N), on a déjà 100 %** : MPC, politique amortie, cascade réglée.
- **Sur les autres batteries, 100 % est en partie physiquement impossible.** On le montre épisode par épisode (§2) :
  - **U-etats** : 43 départs sur 1 000 sont **prouvés impossibles**. La fusée est à 1-2 m du sol et tombe à 4-8 m/s : même à pleine poussée, elle ne peut pas freiner sous 1 m/s avant le contact.
  - **U-vent** (5-8 m/s, rafales) : il faut s'incliner de 9 à 19° pour tenir contre le vent, alors que le critère exige ≤ 5° au toucher. Un optimiseur qui **connaît les rafales à l'avance** se pose pourtant dans **75 %** des cas, par une manœuvre de dernière seconde synchronisée avec le vent. Les contrôleurs, qui ne voient pas venir la rafale, n'en réussissent que 13-14 %. Les 25 % restants sont sans solution connue.
  - **U-tout** (tout combiné) : 28 % seulement sont prouvés faisables.
- **Sur V (conditions vues), tout est faisable** : les 1 000 épisodes ont une trajectoire réussie connue. Ce qui manque aux contrôleurs se répartit ainsi (MPC de D, en % des 1 000 épisodes) :
  - estimation (GPS bruité) : 2,8 points ;
  - modèle et vent : 1,7 point ;
  - « structure » du contrôleur (références de la tâche, horizon, saturations, logique de toucher) : 2,6 points.
- **Le meilleur contrôleur sur V atteint 96,5 % des épisodes faisables.** C'est le MPC avec les références de la tâche réglées par CMA-ES (transférées de la cascade réglée). Une **cascade PID bien réglée** fait presque aussi bien : 95,9 %, contre 69,2 % avec les gains choisis à la main.
- **Hors distribution, en revanche, ces réglages se généralisent moins bien.** Sur U-etats : 47,8 % et 56,4 %, contre 73,0 % pour le MPC de D.
- **Sur les capteurs dégradés (U-capteurs), le problème est l'estimation.** 99 % des épisodes sont faisables. Le MPC réussit 9 % avec l'estimateur, mais **95 %** avec l'état vrai : sans télémètre, la hauteur n'est connue qu'à ±1 m. Aucun contrôleur ne compense cela.

## 2. Borne a posteriori (« perfect foresight ») : un atterrissage réussi existe-t-il ?

**Idée** (`oracle.py`). Le simulateur de B est **déterministe** une fois le scénario fixé :
- le vent turbulent, le bruit de poussée et les bruits de mesure sont tirés de la clé de l'épisode et ne dépendent pas des commandes ;
- un optimiseur qui déroule des **copies exactes** de l'environnement connaît donc parfaitement le futur ;
- toute trajectoire réussie qu'il trouve est rejouée dans le vrai simulateur avec les mêmes critères. C'est une **preuve d'existence**.

Le test `test_simulateur_deterministe_et_copie_exacte` vérifie l'identité bit à bit.

**Preuves de faisabilité**, de la moins chère à la plus chère :
1. succès de n'importe quelle méthode déjà évaluée sur le même épisode (D, E, F) ;
2. **cascade privilégiée** : paramètres vrais, état vrai ;
3. **MPC privilégié** : paramètres vrais, état vrai, perturbation d'accélération exacte calculée par le simulateur ;
4. **MPPI à modèle exact** : toutes les 0,1 s, 128 séquences lissées de corrections (accélération 3D et cardan) autour de la cascade privilégiée, déroulées sur 5 s dans des copies exactes. On garde la meilleure. L'ancien plan reste candidat, si bien que le coût prédit ne croît jamais et que la prédiction est exacte.

**Preuves d'impossibilité** (`relaxation.py`, contraintes toutes plus permissives que la physique) :
- **certificat vertical** : on freine au maximum physiquement possible. Les bornes utilisées :
  - poussée plein gaz au point fixe tension en charge / régime, avec gain d'effet d'avance et bruit d'anneau tourbillonnaire réalisé ;
  - redressement de l'attitude au plus vite permis par le cardan en butée ;
  - traînée verticale maximale du fuselage sur les attitudes ≤ 60° ;
  - composante verticale exacte de la traînée des hélices ;
  - contact au plus bas possible.
  Si |v_z| au contact reste > 1,02 m/s, l'épisode est impossible.
- **relaxation convexe 3D** : point matériel, temps libre, SOCP résolu par Clarabel, poussée et cône d'attitude bornés comme ci-dessus.

**Contrôles de validité** :
- sur 40 épisodes prouvés faisables par batterie, la relaxation donne bien « faisable » (relâchement 0) ;
- aucun épisode certifié impossible n'est réussi par aucune méthode (vérifié dans `f_analyse.py`).

| batterie | faisables | impossibles | indéterminés | d'où viennent les preuves |
|---|---|---|---|---|
| N | 1 000 | 0 | 0 | toutes les méthodes |
| V | **1 000** | 0 | 0 | méthodes 988, MPC privilégié 966, MPPI exact +4/6 (le reste par les méthodes de F) |
| U-etats | 820 | **43** | 137 | MPPI exact : 2/146 seulement → les indéterminés sont très probablement impossibles (départs bas, rapides et inclinés de 20-35°) |
| U-vent | **746** | 0 | 254 | méthodes 295, MPC privilégié 238, **MPPI exact +311/596** (anticipation des rafales) |
| U-modele | 972 | 0 | 28 | MPPI exact +23/61 |
| U-capteurs | 992 | 0 | 8 | les capteurs ne changent pas la physique : même faisabilité que V |
| U-tout | 285 | 16 | 699 | MPPI exact +141/840 |

**Pourquoi 100 % est impossible, en mots simples :**
- **départ trop bas et trop rapide** (U-etats, U-tout) : la distance de freinage dépasse l'altitude. On le prouve pour 4,3 % de U-etats, et c'est très probable pour 14 % de plus ;
- **vent fort** (U-vent) : tenir contre le vent demande de s'incliner bien plus que les 5° permis au toucher. Seule une manœuvre de dernière seconde, synchronisée avec la rafale, permet de se poser droit. C'est possible dans 75 % des cas si l'on connaît le vent futur, presque jamais sinon : le MPC privilégié, qui connaît la perturbation présente exacte, réussit 24 %, et le MPC réel 13 % ;
- **ce qui n'est pas impossible mais seulement raté** : l'estimation (GPS, absence de télémètre), le modèle faux, et la structure du contrôleur (§4).

## 3. Taux de succès rapportés aux épisodes faisables

Succès / faisables, en % (le tableau complet, avec IC de Wilson et bornes basses, est dans `experiences/resultats_f/tableau.md`) :

| batterie (faisables) | cascade (D) | cascade CMA-ES | cascade CMA-ES + réf. | LQR (D) | LQR + intégrale | MPC (D) | MPC + coût terminal LQR | MPC + réf. réglées | MPPI | amortie 48×48 (E) |
|---|---|---|---|---|---|---|---|---|---|---|
| N (1 000) | 98,9 | 99,7 | 100 | 99,0 | 99,1 | 100 | 100 | 100 | 100 | 100 |
| V (1 000) | 69,2 | 86,5 | 95,9 | 74,3 | 80,2 | 92,9 | 93,3 | **96,5** | 82,2 | 92,3 |
| U-etats (820) | 54,4 | 68,3 | 58,3 | 46,2 | 42,3 | 89,0 | **90,1** | 68,8 | 83,2 | 88,3 |
| U-vent (746) | 7,9 | 9,9 | **18,6** | 6,6 | 9,0 | 17,6 | 17,6 | 16,4 | 9,7 | 16,5 |
| U-modele (972) | 33,8 | 32,2 | 57,8 | 15,4 | 38,3 | 66,0 | 65,0 | 66,6 | 49,5 | **69,9** |
| U-capteurs (992) | 4,9 | 5,5 | 10,1 | 7,6 | **10,2** | 9,1 | 8,4 | 9,5 | 6,5 | 9,0 |
| U-tout (285) | 0 | 0 | 0 | 0 | 0 | 1,4 | 1,8 | 1,1 | 0,4 | 2,1 |

Lecture :
- **V** (tout est faisable, donc taux brut = taux / faisables) : MPC + références réglées 96,5 %, cascade + références 95,9 %, MPC de D 92,9 %, amortie 92,3 %, cascade CMA-ES (gains seuls) 86,5 %, MPPI 82,2 %, LQR + intégrale 80,2 %, LQR 74,3 %, cascade de D 69,2 %.
- **U-etats** (rapporté aux 820 faisables) : MPC + coût terminal 90,1 %, MPC 89,0 %, amortie 88,3 %. Les variantes à références réglées tombent à 58-69 %.
- **U-vent** (746 faisables) : tous ≤ 19 %. La solution existe, mais il faut connaître la rafale qui arrive.
- **U-capteurs** : tous les contrôleurs restent ≤ 10 % des faisables. La cause est l'estimation (§4).

## 4. Pourquoi les échecs faisables : décomposition (`docs/figures/f_decomposition_echecs.png`)

On relance les contrôleurs de D sur les MÊMES épisodes avec de plus en plus d'information :
- avec l'état vrai (`f_info.py`) ;
- puis avec l'état vrai, les paramètres vrais et la perturbation exacte (oracle privilégié).

Un échec faisable est classé :
- **estimation** s'il disparaît avec l'état vrai ;
- **modèle / perturbations** s'il disparaît seulement avec toute l'information ;
- **structure** s'il reste : horizon, saturations, références, logique de toucher, réglage.

| batterie (MPC de D) | succès | estimation | modèle / pert. | structure / anticipation | indéterminé | impossible |
|---|---|---|---|---|---|---|
| N | 100 | 0 | 0 | 0 | 0 | 0 |
| V | 92,9 | 2,8 | 1,7 | 2,6 | 0 | 0 |
| U-etats | 73,0 | 2,9 | 2,4 | 3,7 | 13,7 | 4,3 |
| U-vent | 13,1 | 4,2 | 12,8 | **44,5** | 25,4 | 0 |
| U-modele | 64,2 | 7,9 | **18,4** | 6,7 | 2,8 | 0 |
| U-capteurs | 9,0 | **85,9** (état vrai : 95,2 %) | 2,3 | 2,0 | 0,8 | 0 |
| U-tout | 0,4 | 3,3 | 9,7 | 15,1 | 69,9 | 1,6 |

« Structure / anticipation » : raté même avec l'état, les paramètres et la perturbation **présente** exacts. Sur U-vent, c'est presque entièrement l'**anticipation des rafales futures**, que seul le MPPI à modèle exact possède : ce n'est pas un défaut de réglage.

- Pour la cascade de D, la part « structure » domine sur V (15,4 points). C'est précisément ce que le réglage CMA-ES récupère : +17 points avec les gains seuls, +27 avec les références.
- Pour le MPC sur V, les trois causes ont le même poids (≈ 2-3 points chacune). C'est pourquoi aucune variante d'horizon ou de coût terminal ne le fait bouger.

## 5. Nouveaux contrôleurs : réglage équitable et résultats

Règle :
- réglage sur des tirages d'entraînement de V (graines 4242 + g) ;
- sélection sur la validation (graine 777, 500 épisodes, comme E) ;
- les graines de test ne servent qu'à l'évaluation finale ;
- un seul test par variante retenue ; les variantes écartées en validation ne sont pas testées. Exceptions : le MPC + références, évalué une fois sur les deux jeux, et le MPC + coût terminal à N = 20 seulement.

| contrôleur | réglage (validation 777) | V test | U-etats | U-vent | U-modele | U-capteurs |
|---|---|---|---|---|---|---|
| cascade PID de D (gains à la main) | 68,2 % | 69,2 | 44,6 | 5,9 | 32,9 | 4,9 |
| **cascade PID réglée CMA-ES** (7 gains, 30 générations × 12 × 192 épisodes) | 87,6 % | **86,5** | 56,0 | 7,4 | 31,3 | 5,5 |
| **cascade CMA-ES + références** (7 gains + 8 références, 40 générations × 16) | 96,4 % | **95,9** | 47,8 | 13,9 | 56,2 | 10,0 |
| LQR de D | 76,6 % | 74,3 | 37,9 | 4,9 | 15,0 | 7,5 |
| **LQR + intégrale** (Riccati augmenté, q_i = 0,1 × (0,3 ; 0,3 ; 0,6) choisi parmi 5) | 82,4 % | **80,2** | 34,7 | 6,7 | **37,2** | 10,1 |
| MPC iLQR de D (N = 20, 0,8 s) | 93,8 % | 92,9 | 73,0 | 13,1 | 64,2 | 9,0 |
| MPC + coût terminal LQR (Riccati infini, N = 20 / 30 / 40) | 93,6 / 92,4 / 90,8 % | 93,3 | 73,9 | 13,1 | 63,2 | 8,3 |
| **MPC + références réglées** (références de la cascade CMA-ES, sans nouveau réglage) | 95,6 % | **96,5** | 56,4 | 12,2 | 64,7 | 9,4 |
| MPPI (modèle de D, K = 1 024, N = 15 ; 8 variantes en validation) | 82,8 % | 82,2 | 68,2 | 7,2 | 48,1 | 6,4 |

Valeurs réglées (`resultats_f/cmaes_gains_ref.json`) :
- gains : k_pos 0,55 ; k_v 3,9 / 3,5 s⁻¹ ; k_i 0,73 / 3,6 s⁻² ; attitude 86 s⁻² / 19,6 s⁻¹ ;
- références : descente ≤ **1,0 m/s** (en butée basse ; D : 3 m/s), freinage 0,98 m/s², vitesse au contact 0,70 m/s, cône **74°** (D : 55°), vitesse horizontale max 2,75 m/s, inclinaison max **34°** (D : 25°), 12,5° sous 1,2 m.

L'optimiseur a choisi de **descendre lentement, de rester plus haut, et de s'autoriser à s'incliner davantage pour translater**. C'est parfait sur V, mais coûteux quand l'épisode démarre vite et bas (U-etats).

Ce qu'on retient :
1. **Un PID bien réglé n'est pas loin du MPC sur la distribution de réglage.** Le grand écart de D (69 contre 93 %) venait surtout des gains et des références choisis à la main.
2. **L'horizon et le coût terminal ne sont pas le facteur limitant.** Le coût terminal LQR rend l'horizon court (0,8 s) aussi bon, mais ne rend pas les horizons longs meilleurs, car le modèle est faux au-delà d'environ 1 s.
3. **L'intégrale est ce qui compte face au modèle faux** : LQR 15 → 37 % sur U-modele. Le MPC l'a déjà sous forme d'estimation de perturbation.
4. **MPPI** fait moins bien que l'iLQR (82 contre 93 %) sur le même modèle et le même coût. Le mode instable (+2 s⁻¹) et l'absence de rétroaction entre deux résolutions le pénalisent.
5. **Compromis vu / non vu** : régler les références sur V (+3,6 points) coûte 17 points sur U-etats. Les résultats principaux gardent donc les références de `docs/controle_optimal.md` pour le MPC et la politique amortie ; le réglage CMA-ES est présenté comme une **étude de sensibilité** (« le PID bien réglé atteint 96 % sur V »).

McNemar apparié contre la référence de D : voir `experiences/resultats_f/tableau.md` §4. Ce qui est significatif (p < 0,01) :
- cascade CMA-ES contre cascade de D, sur V (191 contre 18, p = 10⁻³⁷) ;
- cascade CMA-ES + références contre **MPC de D**, sur V (54 contre 24, p = 0,0009) ;
- LQR + intégrale contre LQR, sur V (115 contre 56) et U-modele (254 contre 32) ;
- MPC + références contre MPC, sur V (53 contre 17, p = 2·10⁻⁵), et en défaveur sur U-etats (47 contre 213) ;
- MPPI contre MPC : en défaveur partout (V : 13 contre 120).

Non significatif : MPC + coût terminal contre MPC.

## 6. Pistes non explorées, et pourquoi

- **TVLQR le long d'une trajectoire optimale (G-FOLD 3D) et MPC à tube robuste.** La décomposition montre que la marge du MPC sur V est faible (≈ 2,5 points de « structure ») et que les pertes hors distribution viennent de l'estimation (U-capteurs), de la physique (U-etats, U-vent) et du modèle (U-modele). Un suivi de trajectoire plus fin n'y changerait presque rien.
- **Réglage CMA-ES des poids du MPC lui-même** : environ 1 h de GPU. Le transfert des références réglées en donne déjà l'essentiel.

## 7. Limites et entorses

- **La borne a posteriori est une borne dans le modèle.** Faisable veut dire « faisable dans notre simulateur avec connaissance parfaite ». Les indéterminés ne sont ni prouvés faisables ni prouvés impossibles. Le taux / faisables est donc une borne haute du « vrai » taux / faisables ; la borne basse est dans `experiences/resultats_f/tableau.json`.
- **Le certificat d'impossibilité repose sur des bornes échantillonnées** (aéro du fuselage, × 1,2) et sur des vitesses air bornées par l'état initial et le vent. Ses hypothèses sont écrites dans l'en-tête de `relaxation.py`. La relaxation 3D, avec sa borne aéro isotrope, ne certifie presque rien : tous les certificats viennent du canal vertical.
- **L'analyse de faisabilité utilise les graines de test.** C'est le but : dire si chaque épisode de test est faisable. Aucun contrôleur n'a été réglé avec.
- **Une sélection a vu un résultat de test**, ce qui est documenté : le choix de présenter le MPC + références comme ablation (et non comme méthode principale) a été fait après avoir vu son test sur U-etats. Les deux lectures sont rapportées.
- **GPU non déterministe** : ±1 point d'une relance à l'autre (D).

## 8. Refaire

```
.venv/bin/python -m pytest -q tests/test_f.py                         # 8 tests (≈ 2 min, CPU possible)
.venv/bin/python experiences/f_oracle.py --etapes 0,1,2               # borne : preuves bon marché + certificats (≈ 20 min)
.venv/bin/python experiences/f_oracle.py --etapes 3                   # MPPI à modèle exact (≈ 5-15 min par lot de 96 ; ≈ 3 h en tout)
.venv/bin/python experiences/f_info.py                                # ablations « état vrai » (MPC, cascade)
.venv/bin/python experiences/f_cmaes_cascade.py --variante gains --test ; ... --variante gains_ref --gen 40 --test
.venv/bin/python experiences/f_controleurs.py validation <noms> ; f_controleurs.py test lqr_i_q0.1,mppi_K1024_N15_s0.4,mpc_tlqr_N20,mpc_refcmaes
.venv/bin/python experiences/f_oracle.py --etapes 0                   # rafraîchir les preuves avec les succès de F
JAX_PLATFORMS=cpu .venv/bin/python experiences/f_gaudet_drdv.py 10000  # reproduction Gaudet 2020
.venv/bin/python experiences/f_analyse.py                             # tableau.md + figures f_*.png
```
(calculs GPU : `XLA_PYTHON_CLIENT_PREALLOCATE=false` évite de réserver toute la mémoire du GPU)
