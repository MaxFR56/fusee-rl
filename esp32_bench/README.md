# Banc ESP32-S3 : temps d'inférence de la politique et débit réel en FLOP/s

Mesure sur la carte réelle ce que D, E et G ont **estimé** à 50 MFLOP/s : l'inférence de la politique amortie
48×48 (`resultats/politique_amortie48.c`, float32) et le débit d'un calcul de la taille d'une itération iLQR.

Ce que fait le programme (`src/main.cpp`) : chaque appel est chronométré séparément (`esp_timer_get_time`, µs, et
compteur de cycles CPU) ; il rapporte la médiane et le 99ᵉ centile.

| mesure | appels | contenu |
|---|---|---|
| `politique_amortie48` | 10 000 | MLP 28-48-48-3 tanh, 9 659 FLOP, sur 64 entrées tirées autour de la normalisation |
| `gemv64`, `gemv128` | 10 000, 2 000 | produit matrice-vecteur dense 64×64 et 128×128 (débit brut) |
| `matmul16` | 10 000 | produit de matrices 16×16 (brique de Riccati, état réduit du MPC à 16 états) |
| `riccati_nx16_nu4_N20` | 1 000 | passe arrière d'iLQR complète, n_x = 16, n_u = 4, N = 20 (taille du MPC de D) |
| `verif` | — | sorties de la politique sur 2 entrées fixes, comparées à numpy par `lire_mesure.py` |

Une ligne JSON sort sur le port série (115 200 bauds), puis le programme recommence toutes les ≈ 30 s.

## Les 3 commandes

Depuis la racine du dépôt, avec PlatformIO installé (`pip install platformio`, qui installe aussi pyserial) :

```bash
# 1. brancher la carte en USB (port « UART »/« COM » de la DevKitC ; port USB unique de la Freenove), puis vérifier :
pio device list
# 2. compiler et flasher (Freenove ESP32-S3-WROOM : remplacer esp32s3_devkit par freenove_s3)
pio run -d esp32_bench -e esp32s3_devkit -t upload
# 3. lire la mesure et l'enregistrer dans experiences/resultats_i/esp32_mesure.json
python esp32_bench/lire_mesure.py
```

Si le flashage ne démarre pas : maintenir BOOT, appuyer sur RST, relâcher BOOT, relancer la commande 2. Si rien ne
sort à l'étape 3 : appuyer sur RST, ou passer le port explicitement (`--port /dev/ttyUSB0`). Si la carte n'a pas de
convertisseur USB-série (port USB natif seulement), ajouter `-DARDUINO_USB_CDC_ON_BOOT=1` dans `platformio.ini`.

## Ce que donne `lire_mesure.py`

- vérification de la politique contre numpy (écart attendu < 10⁻⁶) ;
- débits mesurés (MFLOP/s) par noyau ;
- temps du MPC de D (N = 20, 6 itérations) et des variantes de G, recalculés au débit **mesuré** de la passe de
  Riccati au lieu de l'hypothèse de 50 MFLOP/s (FLOP comptés par XLA, `experiences/resultats_g/budget_calcul.json`).

## Compilation vérifiée (22/11/2026, sans carte)

`pio run` : les deux environnements compilent (PlatformIO 6.2, espressif32 6.9.0, Arduino-ESP32 2.x / ESP-IDF 4.4,
-O2). Mémoire : RAM statique 141 984 octets (43,3 %), flash 293 877 octets (8,8 % de la partition de 3,3 Mo).
Aucune mesure sur carte : les temps embarqués cités ailleurs restent des estimations.

## Limites

- FLOP comptés à la main (multiplication + addition = 2 FLOP ; tanh comptée 20 FLOP, comme `politique.py`).
- La passe de Riccati est un noyau représentatif, pas le code du MPC : la linéarisation (≈ 1,5 MFLOP par itération,
  dérivées automatiques en JAX) n'existe pas en C ; on l'extrapole au même débit.
- Le temps réel de l'estimateur (filtre de Kalman, 8 285 FLOP) n'est pas mesuré ici.
