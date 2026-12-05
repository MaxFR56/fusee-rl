# Données d'identification des actionneurs (banc réel)

**English summary.** This folder publishes the raw bench data used to identify the actuator models of the
simulator (motor + propeller, and gimbal servo), with their provenance. `identification.py` re-derives the
constants from these data with plain numpy/scipy, and `tests/test_donnees.py` checks them against
`params/fusee_params.json` (CPU, about 15 s). Data come from the author's earlier project, a thrust-vectored
inverted pendulum (same motor, propeller, ESC and servo family as the rocket), recorded in October-November 2026
on a 12 V lab supply. Main limits: isolated propeller (not coaxial), 12 V instead of 6S, ST3025 servo instead of
STS3032 (same Feetech firmware).

Recalculer : `python donnees/identification.py` (tableau) ; `python -m pytest tests/test_donnees.py -q` (≈ 15 s, CPU).
Régénérer les fichiers à partir des journaux bruts (hors dépôt) : `donnees/preparer_donnees.py`.

## Constantes recalculées par le test

| Constante (`params/fusee_params.json`) | Simulateur | Recalculé ici | Écart | Tolérance du test | Données |
|---|---:|---:|---:|---|---|
| `kT_haut` (N·s²/rad²) | 1,57·10⁻⁶ | 1,557·10⁻⁶ | −0,8 % | ±10 % | escalier DShot 28/10 |
| `kQ_haut` (N·m·s²/rad²) | 1,62·10⁻⁸ | 1,660·10⁻⁸ | +2,5 % | ±25 % | idem (courant alim) |
| `Q0_moteur` (N·m) | 0,010 | 0,0097 | −2,9 % | ±25 % | idem |
| `tau_moteur` (s) | 0,030 | 0,026 (médiane de 41 échelons) | −14 % | [0,017 ; 0,045] | échelons 29/10 |
| `retard_moteur` (s) | 0,010 | 0,0046 (médiane) | −5 ms | [0,002 ; 0,020] | idem |
| loi `F_stat = a uV + b (uV)²` (g) | 6,19 ; 4,31 (§ modèle empirique, hors fiche) | 6,185 ; 4,312 | < 0,1 % | ±5 % sur F | paliers PWM 21/10 |
| `servo_omega` (rad/s) | 195 | 212 (ζ = 1,92 ajusté) | +9 % | ±25 % | servo aléatoire 14/11 |
| `servo_tau` (s), 1ᵉʳ ordre équivalent 2ζ/ω_s | 0,020 | 0,0181 | −9 % | ±25 % | idem |
| `servo_retard` (s), commande → tête | 0,015 | 0,0170 (= 21,5 ms ajusté − 4,5 ms de lecture) | +2 ms | ±6 ms | idem |
| `servo_vitesse_vide` (rad/s, arbre) | 11,6 (fiche STS3032, 6 V) | 9,4 (ST3025 mesuré, 12 V, en charge) | −20 % | rapport dans [0,5 ; 2] | idem |
| étalonnage de la jauge | — | lu = 1,0017 m − 0,9 g (19 points) | 0,2 % | pente à ±0,5 % | 20/10 |

Les 10 tests passent (≈ 16 s, CPU) ; aucun `xfail`.

## Bancs

**Banc de poussée moteur** (21/10 → 29/10/2026)
- Moteur EMAX ECO II 2207 1900KV (12N14P, 7 paires de pôles) + hélice Gemfan 51466 isolée (pas de coaxial), montée « en poussée ».
- ESC F35A (firmware AM32) ; commande PWM le 21/10, DShot300 + télémétrie à partir du 28/10 (eRPM, ≈ 200 Hz ; résolution ±100 eRPM, soit ±1,5 rad/s).
- Jauge de contrainte 5 kg → NAU7802 (gain 128, 80 ou 320 échantillons/s) → ESP32-S3, qui horodate tout (`t_esp_s`).
- Alimentation de labo RD6012W à 12,0 V (limite 8,5 A), lue par le PC à ≈ 2 Hz (tension, courant) ; seule mesure de courant fiable.
- Étalonnage de la jauge (20/10) : masse de référence 952 g → k = 391,06 comptes/g ; ajustement final sur 19 points stables (charge + décharge, 0 à 3,1 kg) : lu = 1,0017 m − 0,9 g, résidus ≤ 3,5 g, rms 1,7 g → **k = 391,7 comptes/g** retenu. Retour à zéro après 0 → 4,5 kg → 0 : +0,5 g. Léger fluage près de la pleine échelle (> 4 kg), hors de la plage utile (≤ 0,45 kgf).
- Scripts d'origine (publiés dans `../pendule/identification/poussee/`) : acquisition `moteur.py`, analyses `analyse_moteur.py`, `analyse_rpm.py`, `analyse_cage.py`.

**Pendule inversé à poussée vectorielle** (14-15/11/2026)
- Bras pivotant (codeur 2400 pas/tour, 500 Hz) ; au bout, une tête orientable portant le même moteur + hélice + ESC, orientée par un servo Feetech ST3025 (bus série 1 Mbit/s, codeur 4096 pas/tour, lu à 100 Hz ; alimenté en ≈ 11,8 V).
- ESP32-S3 : boucle de commande à 100 Hz (période 10,00 ms ± 0,1), journalise tout avec son horloge µs.
- Même firmware de position (PD interne Feetech) que les STS3032 du cardan de la fusée.
- Scripts d'origine (publiés dans `../pendule/modele/`) : `servo_id.py`, `sim_base/servo_pendule.py`, lecteur de journaux `journaux.py`.

## Fichiers

Tous les CSV : séparateur virgule, une ligne d'en-tête ; les lignes `# …` sont des commentaires. `.csv.gz` lisibles par `numpy.genfromtxt(f, delimiter=",", names=True)` (numpy décompresse) ou `csv` + `gzip` (`identification.lire_csv`). Total ≈ 0,8 Mo.

### `moteur/` — banc de poussée

| Fichier | Contenu | Colonnes (unités) |
|---|---|---|
| `20261028_172846_dshot_tlm_escalier_5-100pc.csv.gz` | escalier DShot 28/10 : 0 → 100 → 0 % par pas de 5 %, paliers de 3 s, 12 V | `t_s` temps PC (s), `gaz_pm` commande (‰), `g` poussée jauge (g), `t_esp_s` horloge ESP32 (s), `vbus_moy`, `vbus_max` tension bus (V) |
| `…_escalier_5-100pc_tlm.csv.gz` | télémétrie ESC du même essai | `t_s`, `t_esp_s`, `erpm` (tr électriques/min), `V` (lit 11,2 V pour 12,0), `A` (**faux** : pas de capteur sur ce F35A, ≈ 54 A au repos ; ne pas utiliser), `temp_C` |
| `…_escalier_5-100pc_rd.csv.gz` | alimentation RD6012W, même essai | `t_s` temps PC (s), `V`, `A` |
| `20261029_082941_dshot_tlm_echelons{,_tlm,_rd}.csv.gz` | 29/10 : 41 échelons entre gaz non nuls (15→20, 20↔30, 30↔45, 45↔60, 60↔70, 70→20, 20↔60, 40↔60, 40→15 %), paliers de 1,5 s, jauge à 320 éch./s | mêmes colonnes |
| `paliers_pwm_2026-10-21.csv` | 21/10, PWM : résumé de 246 paliers (6 essais : escaliers 12 V, 11,1 V, 12,6 V, pas fins 2,5 %), moyenne sur chaque palier | `essai`, `gaz` (fraction), `sens` (montée/descente), `poussee_g`, `sd_g` (écart-type, g), `courant_A`, `tension_V` (alim ; vides sur 21 paliers) |
| `jauge_etalonnage_2026-10-20.csv` | étalonnage de la jauge (masses empilées puis retirées) | `sens`, `etape`, `masse_ref_g`, `lu_g`, `ecart_type_g`, `stable` (1 = lecture stable), `comptes`, `residu_lin_g` |
| `ref_transitions_cage_2026-10-26.csv` | vérification : ajustements (t_d, τ) déjà publiés de 230 transitions **sur la poussée** (jauge), moteur en cage, 26/10 | `file`, `u0`, `u1` (%), `td_ms`, `tau_ms`, `rms_g` |
| `ref_transitions_moyennes_2026-10-21-26.csv` | idem, moyennes par transition (21-26/10) | `u0_pct`, `u1_pct`, `n`, `td_mean_ms`, `td_sd_ms`, `tau_mean_ms`, `tau_sd_ms`, `fit_rms_mean_g` |

Ce qu'on en tire (fonctions de `identification.py`) :
- **Régime** Ω = eRPM / 7 · 2π/60 (rad/s).
- **`kT_haut`** (`paliers_escalier`, `poussee_kT`) : sur chacun des 39 paliers, moyennes après 1,2 s ; zéro de la jauge corrigé de sa dérive (+11 g en fin d'essai, droite entre les paliers à gaz nul du début et de la fin) ; T = k_T Ω² par moindres carrés → 1,557·10⁻⁶ N·s²/rad², rms 4,5 % sur u ≥ 0,2.
- **`kQ_haut`, `Q0_moteur`** (`couple_kQ_Q0`) : en régime établi K_t I = Q_0 + k_Q Ω², K_t = 1/KV = 5,03·10⁻³ N·m/A (fiche), courant moteur I = I_alim / u (puissance conservée dans l'ESC). Paliers u ≥ 0,1 hors limitation de courant de l'alim (u ≥ 0,85 : 8,5 A, la tension s'effondre). Incertitude ±20 % (hypothèse I = I_alim/u, rendement de l'ESC).
- **`tau_moteur`, `retard_moteur`** (`echelons_regime`) : sur le **régime** (télémétrie, sans le filtre de la jauge), Ω(t) = Ω₁ + (Ω₀ − Ω₁) e^{−(t − t₀ − t_d)/τ} ; t₀ = instant de la commande (±1,5 ms). 41 échelons : t_d = 1,3 / 4,6 / 6,8 ms (5ᵉ / 50ᵉ / 95ᵉ centiles), τ = 20 / 26 / 42 ms. Montées 27 ms, descentes 25 ms ; les grands échelons (20 ↔ 60-70 %) sont plus lents (τ 34-44 ms).
- **Loi empirique** (`loi_empirique`) : F_stat(u, V) = 6,185 uV + 4,312 (uV)² g sur les 213 paliers u ≤ 0,78 avec tension, rms 5,6 g.
- **Vérification** : sur la poussée (jauge filtrée), les transitions publiées donnent t_d médian 12 ms (7-71 ms) et τ médian 31 ms (18-55 ms) : le filtre de la NAU7802 ajoute ≈ 8-15 ms de retard apparent.

**Ce que retient le simulateur, et pourquoi.**
- `tau_moteur` = 30 ms (au lieu de 26) : milieu entre le régime au banc (20-30 ms, petits échelons) et le pendule (τ_m = 39 ms sur la poussée, 12 V) ; les grands échelons sont plus lents. À 6S, Ω plus grand → τ un peu plus court (2 k_Q Ω).
- `retard_moteur` = 10 ms (au lieu de 4,6) : le banc mesure le retard ESC + moteur à partir de l'instant de la commande ; sur le pendule, le retard commande → poussée identifié vaut 10 ms (il inclut l'envoi par la boucle de l'ESP32). Valeur prudente pour la commande.

### `servo/` — servo de cardan (ST3025 sur le pendule)

| Fichier | Contenu | Colonnes (unités) |
|---|---|---|
| `20261114_145841_aleatoire_G_servo.csv.gz` | essai du 14/11 : 194 consignes de position aléatoires (une toutes les 0,3-1,5 s, entre −1,39 et +1,39 rad), 200 s, moteur tournant (gaz 10-45 %), bras libre ; 20 000 lectures à 100 Hz | `t_s` horloge ESP32 (s, 0 = 1ʳᵉ lecture), `phi_mes_rad` position lue, `phi_cmd_rad` dernière consigne envoyée, `gaz` (fraction) |
| `20261114_145841_aleatoire_G_consignes.csv` | les consignes elles-mêmes, à l'instant exact de leur envoi | `t_s`, `phi_cmd_rad` |

Convention : φ = −(pas − 2112,65)·2π/4096 rad (angle de la tête par rapport au bras, 0 = alignée ; 2112,65 = étalonnage du 14/11) ; consignes bornées à 925-3180 pas par le firmware. C'est l'angle de l'**arbre du servo** (sur la fusée, la biellette donne 15/22 au cardan).

Ce qu'on en tire (`servo_ajuste`, `servo_constantes`, `servo_vitesse_max`) :
- Modèle : φ̈ = sat_A(ω_s² (φ_c(t − t_d) − φ) − 2ζ ω_s φ̇), |φ̇| ≤ v_max, ajusté sur 20-45 s (Euler 1 ms, moindres carrés, ≈ 8 s) : t_d = 21,5 ms, ω_s = 212 rad/s, ζ = 1,92, A = 1 950 rad/s², v_max = 8,9 rad/s, erreur 0,38° rms.
- Robustesse (autres fenêtres de 25 s) : à 60 s, t_d 20,1 ms, ω_s 220, 2ζ/ω_s 17,6 ms ; à 120 s, t_d 20,9 ms, ω_s 182, 2ζ/ω_s 18,5 ms.
- **ω_s seul est mal identifié** : la réponse est très amortie (ζ ≈ 1,9 ; pôles réels ≈ −60 et −750 rad/s). À ζ imposé, l'erreur est la même pour tout ζ ≥ 1,5 (ω_s = 170 à ζ 1,59 ; 245 à ζ 2,2), et se dégrade en dessous (0,40° à ζ = 1 avec ω_s = 96 ; 0,50° à ζ = 0,7). Grandeurs bien identifiées : **le pôle lent (≈ 60 rad/s), le 1ᵉʳ ordre équivalent 2ζ/ω_s ≈ 18 ms, le retard et la vitesse max**.
- **Retard** : t_d = 21,5 ms va de l'**envoi** de la consigne à la **position lue**. La lecture date d'environ 4,5 ms (identifié à part sur le pendule par le rejeu du bras, qui voit la vraie tête par la réaction) → **commande → tête ≈ 17 ms**. L'identification en boucle fermée (simulateur fidèle du pendule, `../pendule/modele/`) donne 23 ms de la décision de l'ESP32 à la tête, dont 10 ms (une période de la boucle de l'ESP32, 20 sous-pas du modèle) et ≈ 13 ms d'envoi + servo (`s_td` = 12,9 ms) : c'est ce terme que représente `servo_retard` (15 ms, la période de commande étant modélisée à part dans le simulateur). Les deux estimations (13 et 17 ms) encadrent la valeur retenue.
- **Vitesse max de l'arbre** : 9,4 rad/s (99,9ᵉ centile de |φ̇|, 537°/s ; pointe 9,7), en charge (tête + moteur), sous 11,8 V. La fiche du STS3032 de la fusée donne 11,6 rad/s à vide sous 6 V : autre modèle, seul l'ordre de grandeur est vérifié.

### `pendule/` — essais réels du pendule (exemples, pour comparer la simulation aux journaux)

| Fichier | Essai |
|---|---|
| `20261114_145306_poussee_E.csv.gz` | 14/11, poussée en place, boucle ouverte : tête à 0 puis ±90° (consignes fixes), paliers de gaz 10 → 50 % de 8 s ; le bras reste sous 25° (215 s) |
| `20261114_215656_pol50.csv.gz` | 14/11, politique d'apprentissage par renforcement au banc : attente, pompage, redressement puis tenue en haut 15 s (36 s) |
| `20261115_115045_nmpc_poussees.csv.gz` | 15/11, commande prédictive non linéaire (NMPC) au banc : pompages, redressements et tenues successifs (73 s) |

Colonnes (100 Hz, aux instants des lectures du servo) : `t_s` horloge ESP32 (s), `alpha_rad` angle du bras (0 = pendant, π = en haut ; codeur 2400 pas/tour, même origine que le firmware, non replié : le bras peut faire plusieurs tours après une chute), `phi_rad` angle de la tête (convention ci-dessus), `phi_cmd_rad` dernière consigne servo, `gaz` commande ESC (fraction), `bus_V` tension du bus (V). Contenu : uniquement des mesures, aucun en-tête d'origine.

## Limites

- **Hélice isolée** : le rotor coaxial de la fusée a ses propres facteurs (`coax_poussee_*`, `K_obstruction`), non mesurés ici.
- **12 V et non 6S** : k_T, k_Q, Q_0 sont des propriétés de l'hélice / du moteur (indépendantes de la tension) ; τ et la poussée max dépendent du régime atteint.
- **Plage** : Ω ≤ 1 640 rad/s (limite de courant de l'alim à 8,5 A) ; au-delà, extrapolation de T = k_T Ω².
- **Hystérésis** de la jauge entre montée et descente (quelques g à mi-course) ; dérive du zéro corrigée linéairement.
- **Cage** (24/10) : −1 à −3,6 % de poussée entre 55 et 80 % ; DShot : +3-4 % de poussée à commande égale par rapport au PWM.
- **Jauge filtrée** : 8-15 ms de retard apparent sur la poussée ; la dynamique vient donc du régime (télémétrie).
- **ST3025 ≠ STS3032** : même firmware PD Feetech, mais réducteur, couple, vitesse et tension différents ; le servo du pendule porte la tête et subit les réactions du bras.
- Le courant de télémétrie de l'ESC est faux (pas de capteur) : colonne laissée telle quelle pour l'authenticité des fichiers.
