# Validation mesuré / simulé (volet M, 2026-11-26)

## Lâchers libres du bras (21 trains)

| lâcher | trains | amplitude initiale | RMS ajusté | RMS non vu (validation croisée) | RMS/amplitude non vu | écart de période non vu | écart d'amplitude à 10 s non vu |
|---|---|---|---|---|---|---|---|
| petit | 13 | 11-32° | 0.96° | 1.31° (max 1.56°) | 6.8 % | 2.76 % | 7.6 % |
| moyen | 6 | 74-108° | 3.91° | 5.71° (max 11.00°) | 6.4 % | 0.64 % | 2.6 % |
| grand | 2 | 140-141° | 4.76° | 12.16° (max 12.60°) | 8.7 % | 0.84 % | 1.9 % |

## Prédiction en boucle ouverte du bras (φ et gaz mesurés imposés ; départs où le bras bouge de plus de 2° pendant l'horizon)

| journal | départs retenus | horizon | excursion médiane | erreur médiane modèle | p90 | naïf (vitesse constante) médiane | modèle meilleur |
|---|---|---|---|---|---|---|---|
| politique RL au banc, 14/11 soir | 56 | 0.25 s | 32.0° | 0.59° | 1.26° | 20.08° | 96 % |
| politique RL au banc, 14/11 soir | 61 | 0.50 s | 74.4° | 1.51° | 4.86° | 68.22° | 100 % |
| politique RL au banc, 14/11 soir | 71 | 1.00 s | 129.8° | 2.70° | 29.83° | 158.23° | 99 % |
| NMPC au banc, 15/11 | 558 | 0.25 s | 23.8° | 0.71° | 2.88° | 9.80° | 93 % |
| NMPC au banc, 15/11 | 581 | 0.50 s | 45.8° | 2.00° | 10.50° | 33.47° | 93 % |
| NMPC au banc, 15/11 | 601 | 1.00 s | 81.6° | 7.67° | 91.53° | 96.92° | 85 % |
| poussée en place, 14/11 (essai d'identification de la poussée) | 245 | 0.25 s | 6.0° | 0.28° | 0.71° | 3.30° | 92 % |
| poussée en place, 14/11 (essai d'identification de la poussée) | 357 | 0.50 s | 6.9° | 0.33° | 0.79° | 6.09° | 97 % |
| poussée en place, 14/11 (essai d'identification de la poussée) | 472 | 1.00 s | 5.4° | 0.41° | 1.02° | 9.19° | 98 % |
