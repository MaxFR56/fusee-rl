# Banc réel : pendule inversé à poussée orientable

Prototype « réel » du projet fusée (IFT6162), construit, usiné et câblé par l'auteur avant la fusée. Il porte les mêmes composants que l'engin simulé et a servi à identifier les actionneurs, à valider la démarche de modélisation et à faire voler deux lois de commande.

## Le banc

- **Mécanique** : bras en aluminium 6061 pivotant sur un codeur incrémental (600 impulsions/tour, 2 400 pas en quadrature, lu à 500 Hz) ; au bout du bras, une tête orientable par un servo Feetech ST3025 (bus série 1 Mbit/s, codeur 4 096 pas/tour, même firmware de position que les STS3032 du cardan de la fusée). Bâti en tubes d'acier soudés, plateau en contreplaqué, lest en fonte. Ensemble mobile 981 g, centre de gravité à 286 mm du pivot, J = 0,120 kg·m² (bilan de masses depuis la CAO, pesées du 22/10/2026) ; pôle instable 4,79 rad/s.
- **Propulsion** : moteur EMAX ECO II 2207 1900 KV + hélice Gemfan 51466, contrôleur de vitesse 35 A sous firmware AM32 (DShot300 + télémétrie du régime), hacheur de freinage (résistance 2 Ω) pour absorber la récupération, mesure de la tension du bus.
- **Électronique** : ESP32-S3 (boucle de commande à 100 Hz, période 10,00 ms ± 0,1, journalisation horodatée à la microseconde) relié en USB à un Raspberry Pi Zero 2 W qui exécute la loi de commande ; alimentation de laboratoire 12 V (8,5 A) pilotée depuis le PC.
- **Banc de poussée** : le même moteur monté sur une jauge de contrainte 5 kg (NAU7802), étalonnée sur 19 points (résidus ≤ 3,5 g).

Nomenclature sommaire (composant – rôle – quantité) : bras alu 6061 (bras + 2 pesons) – 1 ; tubes d'acier carrés 1-1/4" – cadre – ≈ 10 m ; plateau contreplaqué 800 × 500 – 1 ; disques de fonte 5 lb – lest – 8 ; arbre Ø10 + 2 paliers KP000 + bague collectrice 12 voies – pivot – 1 ; codeur incrémental 600 ppr – angle du bras – 1 ; servo ST3025 – tête – 1 ; moteur 2207 + ESC 35 A + hélice 51466 – propulsion – 1 ; ESP32-S3 + Raspberry Pi Zero 2 W – commande – 1 + 1 ; alimentation 12 V 100 W + boîtier secteur – puissance – 1 ; cellule 5 kg + NAU7802 – banc de poussée – 1 ; écran polycarbonate – sécurité – 1.

## Pourquoi il existe

Même moteur, même hélice, même famille de contrôleur et de servo que la fusée, et un calculateur embarqué du même type avec les mêmes retards. Les équations du pendule ont été écrites comme celles de la fusée (repères, projections, moment cinétique au pivot, actionneurs identifiés), puis confrontées à des mesures que le modèle n'avait jamais vues.

## Ce qui a été mesuré, et comment

| Mesure | Essai | Résultat |
|---|---|---|
| Poussée et couple de l'hélice en fonction du régime | escalier DShot 0 → 100 → 0 %, **39 paliers** de 3 s, 28/10/2026, régime par la télémétrie | T = k_T Ω², k_T = 1,557·10⁻⁶ N·s²/rad² (rms 4,5 %) ; k_Q = 1,66·10⁻⁸ N·m·s²/rad², Q₀ = 0,0097 N·m |
| Constante de temps et retard du moteur | **41 échelons** entre gaz non nuls, 29/10/2026 | premier ordre retardé sur le régime : τ médian **26 ms**, retard médian **4,6 ms** (les grands échelons sont plus lents, 34-44 ms) |
| Servo | **194 consignes** aléatoires, moteur tournant, 14/11/2026 | second ordre saturé retardé : 21,5 ms de l'envoi à la lecture, 1ᵉʳ ordre équivalent ≈ 18 ms, vitesse max 9,4 rad/s, erreur **0,38° rms** |
| Pas effectif de l'hélice | poussée en place sur le pendule, 14/11 | 123 mm/tr (nominal 118) |
| Dynamique du bras (gravité, frottements visqueux, sec et aérodynamique) | **21 lâchers libres**, moteur coupé, 11° à 141°, 14/11/2026 | validation croisée (ajusté sur deux séries, prédit la troisième) : période à **2,8 %** près, erreur rms 7-9 % de l'amplitude |
| Modèle complet en boucle fermée | journaux NMPC du 15/11 et PPO du 14/11, jamais utilisés pour l'identification | le modèle prédit l'angle du bras à 2,0° près à 0,5 s, contre 33° pour une extrapolation de la vitesse |

## Ce qui a volé dessus

- **Commande prédictive non linéaire** (acados, SQP temps réel, horizon 1 s, résolue toutes les 10 ms, solveur en C sur le Pi dans un processus séparé) : pompage depuis le bas, redressement et tenue au sommet, puis rejet de poussées de couple. Journal du 15/11/2026 (`../donnees/pendule/20261115_115045_nmpc_poussees.csv.gz`).
- **Politique apprise** (PPO en JAX sur le simulateur identifié, inférence numpy sur le Pi) : attente, pompage, redressement et tenue 15 s. Journal du 14/11/2026 au soir (`../donnees/pendule/20261114_215656_pol50.csv.gz`).

## Ce que la fusée en tire

Seize constantes du simulateur de la fusée viennent de ces mesures (k_T, k_Q, Q₀, τ et retard moteur, rapport cyclique du contrôleur, loi empirique de poussée, pulsation, amortissement, retard et vitesse du servo, étalonnage de la jauge, facteur d'obstruction, pas effectif…). Le simulateur garde volontairement τ_m = 30 ms et un retard moteur de 10 ms, plus prudents que les médianes du banc. Un test automatique du dépôt (`tests/test_donnees.py`) les recalcule depuis les données brutes.

## Carte du dossier

- `firmware/` — croquis ESP32-S3 (boucle du pendule, banc de poussée, outils servo, codeur, lien AM32) ; voir `firmware/LISEZMOI.md`.
- `identification/` — scripts d'acquisition et d'analyse : codeur, servo, banc de poussée, alimentation de laboratoire.
- `masses/` — bilan de masses et d'inertie depuis la CAO (`Masses.md`, `masses.csv`, scripts FreeCAD).
- `modele/` — simulateur du pendule : modèle de base (`sim_base/`, avec les identifications des lâchers, de la poussée et de la tête) et simulateur fidèle (`env_fidele.py`, paramètres identifiés `params_fideles.json`).
- `commande/nmpc/` — commande prédictive (acados) et son déploiement sur le Raspberry Pi ; `commande/energie/` — loi à énergie régulée + LQR ; `commande/rl/` — PPO (JAX), politiques `.npz`, inférence numpy, modèle du bus 12 V, superviseur « tête seule » (`commande/rl/tete_seule3/`, exploratoire, non déployé).
- `figures/` — rendu CAO du banc, validation du simulateur fidèle sur les journaux, prédiction du modèle sur le journal NMPC, essais simulés.

## Où sont les données brutes

Dans `../donnees/` à la racine du dépôt (`moteur/` paliers et échelons, `servo/` essai aléatoire, `pendule/` journaux NMPC et PPO, `pendule_lachers/` lâchers libres), décrites dans `../donnees/README.md`, et sur le site du projet, section « Banc réel ». Les scripts gardent l'arborescence du projet d'origine du banc (journaux `banc/essais/donnees/`, paramètres `sim/params/` = `modele/sim_base/params/` ici, sorties `sorties/`) : la racine se règle par la variable d'environnement `PENDULE_RL`, et le dossier de travail sur le Raspberry Pi par `BANC_DIR`.

---

## In English

**What it is.** A thrust-vectored inverted pendulum, built by the author as the real-world prototype of the rocket project: an aluminium arm pivoting on an incremental encoder (2,400 counts/rev, 500 Hz), carrying a head steered by a Feetech ST3025 servo (1 Mbit/s bus, same position firmware as the rocket's gimbal servos). On the head, the same EMAX ECO II 2207 motor and Gemfan 51466 propeller as the rocket, with a 35 A AM32 ESC (DShot300 + RPM telemetry) and a braking chopper. An ESP32-S3 runs the 100 Hz loop and logs everything with microsecond timestamps; a Raspberry Pi Zero 2 W runs the control law; a 12 V lab supply powers it. A strain-gauge thrust stand (5 kg cell, NAU7802) carries the same motor. Moving assembly 981 g, CG at 286 mm, J = 0.120 kg·m² (from CAD and weighings), unstable pole 4.79 rad/s.

**Why.** Same actuators and the same kind of embedded computer and delays as the rocket; the pendulum equations were derived the same way (frames, angular momentum about the pivot, identified actuators) and then checked against measurements the model had never seen.

**What was measured.** Thrust and torque vs. speed (39 DShot steps, 28 Oct 2026: k_T = 1.557e-6 N·s²/rad², 4.5 % rms); motor time constant and delay (41 steps, 29 Oct: medians 26 ms and 4.6 ms); servo (194 random setpoints, 14 Nov: 21.5 ms delay, 18 ms equivalent first order, 9.4 rad/s max speed, 0.38° rms error); effective propeller pitch (123 mm/rev); arm dynamics from 21 free drops (11° to 141°, 14 Nov): cross-validated period within 2.8 %, rms error 7-9 % of amplitude; closed-loop logs never used for identification: 2.0° median error at 0.5 s vs. 33° for naive extrapolation.

**What flew on it.** Nonlinear model predictive control (acados, 10 ms, C solver in a separate process on the Pi): pump-up, swing-up and hold, log of 15 Nov 2026. A learned policy (PPO in JAX on the identified simulator, numpy inference on the Pi): wait, pump-up, swing-up and 15 s hold, log of the evening of 14 Nov 2026.

**What the rocket gets.** Sixteen simulator constants come from these measurements (thrust and torque coefficients, motor time constant and delay, servo bandwidth, damping, delay and speed, gauge calibration, obstruction factor, effective pitch…); a repository test recomputes them from the raw data.

**Folder map.** `firmware/` ESP32 sketches; `identification/` acquisition and analysis scripts; `masses/` CAD mass budget; `modele/` base and high-fidelity simulators with identified parameters; `commande/` NMPC (acados) and its Pi deployment, energy-based swing-up, PPO policies and numpy inference, 12 V bus model; `figures/`. Raw data: `../donnees/` (motor, servo, pendulum logs, free drops) and the project site, section "Banc réel". Scripts keep the layout of the bench's original project; set its root with the `PENDULE_RL` environment variable (and `BANC_DIR` for the working folder on the Raspberry Pi).
