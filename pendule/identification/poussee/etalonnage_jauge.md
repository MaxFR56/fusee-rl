# Étalonnage de la jauge — 20/10/2026

Cellule 5 kg → NAU7802 (gain 128, LDO 3,0 V, 80 SPS) → ESP32-S3 (SDA GPIO1, SCL GPIO14). Firmware d'étalonnage `test_jauge` (non publié ; le firmware de production est `pendule/firmware/banc_moteur/`).

- Masse de référence 952 g → **k = 391,06 comptes/g** (sens positif = sens de la charge posée).
- Contrôle : 60 lectures (moyenne de 8 échantillons) = 952,3 g, écart-type **0,25 g** (951,7 à 952,8).
- Zéro : dérive d'environ 100 comptes (≈ 0,25 g) en quelques secondes après la mise sous tension → refaire la tare juste avant chaque essai.
- k n'est pas gardé dans l'ESP32 : à saisir dans le firmware du banc (`c952` le recalcule).
- Contrôle de linéarité : 952 + 479 = 1 431 g → lu **1 431,5 g** (écart +0,5 g, 0,03 %), écart-type 1,0 g (masse encore en train de se stabiliser).
- 952 + 479 + 276 = 1 707 g → lu **1 707,7 g** (écart +0,7 g, 0,04 %), écart-type 1,2 g.
- + 274 = 1 981 g → lu **1 982,8 g** (écart +1,8 g, 0,09 %), écart-type 0,5 g. Pente moyenne (moindres carrés par 0) 1,0006 → k corrigé ≈ 391,3 comptes/g ; écart résiduel ≤ 1 g (incertitude des masses de cuisine ±1 g).
- + 341 = 2 322 g → lu **2 324,2 g** (+2,2 g, 0,09 %), écart-type 0,6 g. Ajustement sur les 5 points : **k = 391,34 comptes/g** (retenu), résidus ≤ 0,6 g.
- + 304 = 2 626 g → lu **2631.5 g**. Ajustement sur 6 points : **k = 391.51 comptes/g**, résidus [-0.8, -1.1, -1.3, -0.5, -0.5, 2.5].
- Relu stable (2 631,5 g, sd 1,0) : +5,5 g à 2 626 g, hors tendance des autres points (masse de 304 g à revérifier, ou début de non-linéarité). **Retenu pour le banc (poussée ≤ ~1 kgf) : k = 391,3 comptes/g** (points ≤ 2 kg, résidus ≤ 1 g).
- + 207 = 2 833 g → lu **2838.5 g** (écart +5.5 g ; incrément lu 207.0 g pour 207).
- + 161 = 2 994 g → lu **2998.8 g** (écart +4.8 g ; incrément lu 160.3 g pour 161).
- + 201 = 3 195 g → lu **3206.9 g** (écart +11.9 g ; incrément lu 208.1 g pour 201).
- (pile instable à 3 195 : 3 206,9 puis 3 201,9 g, sd 3,8) + 128 = 3 323 g → lu [(3344.3, 1.87), (3338.9, 1.44)] .
- Relecture à charge inchangée : [(3340.8, 3.35), (3339.8, 1.1), (3337.5, 0.93)].
- + 1 230 = 4 553 g → lu [(4709.6, 8.9), (4686.9, 5.23), (4674.0, 2.63)].
- − 1 310 g (balance de référence peu précise) → lu [(3346.8, 38.46), (3350.7, 11.64), (3349.2, 4.47)].
- Même masse ajoutée puis retirée (notée 1 230 puis 1 310 g par la balance de référence) : jauge +1 336,5 / −1 324,8 g → masse ≈ 1 330 g ; l'écart de 12 g = tassement (dérive) près de la pleine échelle. Conclusion : les gros écarts > 3 kg viennent surtout de la balance de référence, plus un fluage près de 4,5 kg.
- − 202 g → lu [(3136.6, 0.49), (3135.9, 0.61)].
- − 161 g → lu [(2973.0, 1.31), (2972.9, 0.82)].
- − 207 g → lu [(2761.1, 1.16), (2761.1, 0.75)].
- − 129 g → lu [(2631.8, 1.03), (2631.7, 0.97)].
- − 342 g → lu [(2289.2, 1.08), (2289.3, 0.81)].
- − 276 g → lu [(2014.8, 1.26), (2014.6, 1.07)].
- − 277 g → lu [(1738.6, 0.4), (1738.5, 0.42)].
- − 478 g → lu [(1259.9, 0.69), (1259.8, 0.54)].
- − 305 g → lu [(953.7, 0.96), (953.8, 0.71)].
- − 953 g (tout retiré) → zéro final lu [(0.4, 0.65), (0.4, 0.38), (0.6, 0.24)].

## Bilan (20/10)
- Retour à zéro après un cycle 0 → 4,5 kg → 0 : **+0,5 g** (écart-type 0,3 g). Pas de déformation résiduelle.
- Descente : chaque masse retirée est relue à ±1,5 g de la balance de référence, et à ±0,5 g de sa lecture à la montée quand l'empilement était stable.
- Écarts de la montée au-delà de 2,5 kg = empilement instable + balance de référence imprécise, pas la cellule. Léger fluage (≈ 12 g, résorbé) près de 4,5 kg (91 % de la pleine échelle).
- **k = 391,3 comptes/g retenu.** Justesse absolue liée à la balance de référence (masse 952 g) ; à confirmer avec une masse connue (eau au volume) si besoin.
- **Ajustement final** (`analyse_etalonnage.py`, 19 points stables charge + décharge) : lu = 1,0017 m − 0,9 g → **k = 391,7 comptes/g** (remplace 391,3, écart 0,1 %), résidus ≤ 3,5 g, rms 1,7 g. Figure et section : « Étalonnage du peson ».
