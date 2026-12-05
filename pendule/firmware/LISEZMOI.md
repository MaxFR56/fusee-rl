# Firmware ESP32-S3 du banc

Carte Freenove ESP32-S3-WROOM, FQBN `esp32:esp32:esp32s3:CDCOnBoot=cdc` (arduino-cli), série USB 115200 bauds, une commande par ligne. Brochage commun : DShot GPIO21, télémétrie ESC GPIO38, codeur A/B GPIO39/40 (4,7 kΩ vers 3V3), servo TX/RX GPIO42/41, tension du bus (FZ0430) GPIO3, TRIG du hacheur GPIO47, jauge NAU7802 SDA GPIO1 / SCL GPIO14 (banc de poussée seulement). Toujours couper le 12 V avant de flasher.

| Croquis | Rôle |
|---|---|
| `moteur_pendule/` | **Boucle du pendule** (v5, 14/11/2026) : DShot300 + télémétrie, codeur en quadrature (PCNT, `#C` à 500 Hz), servo ST3025 (`#S` à 100 Hz, télémétrie), hacheur de freinage, plafond de gaz 90 %, rampes, chien de garde 500 ms (gaz 0 si le Pi se tait). C'est le firmware de tous les essais réels : le Pi lui envoie gaz et consigne de tête par l'USB et lit les journaux. |
| `banc_moteur/` | **Banc de poussée**, version de production v1 (02/11/2026) : même base + jauge NAU7802 (10 à 320 éch./s), étalonnage de la tension, enregistreur rapide du bus (8 kHz). Protections décrites en tête du fichier. |
| `test_dshot_tlm/` | Premier test DShot300 + télémétrie KISS (gaz plafonné à 30 %). |
| `lien_am32/` + `lire_eeprom_am32.py` | Lecture seule de l'EEPROM de l'ESC AM32 par son chargeur d'amorçage (un fil, 19 200 bauds). |
| `veille_pendule/` | Mise sous tension d'essai : hacheur ouvert, aucun signal à l'ESC, affiche codeur et tension du bus à 10 Hz. |
| `diag_pendule/` | Diagnostic du câblage broche par broche, 12 V coupé. |
| `test_codeur_pendule/` | Test du codeur 600 ppr en quadrature x4 (2 400 pas/tour) : pas, angle, vitesse. |
| `lecture_servo/` | Lecture seule du ST3025 (recherche brochage / vitesse / ID), aucune commande de mouvement. |
| `outil_servo/`, `outil_servo_pendule/`, `essai_servo_pendule/` | Outil de commande par lignes de texte : registres, EEPROM, `GOTO`, `ETAT`. Les versions « pendule » tiennent en plus le hacheur et le DShot à 0. |
| `course_servo/`, `butees_roue/` | Mesure de la course libre et des butées (couple limité), puis limites d'angle en EEPROM. |
| `bench_servo/` | Échelons ±5°, ±20°, ±45°, ±90° avec enregistrement CSV (position, vitesse, charge, tension, courant). |
| `campagne_servo/` | Campagne d'identification du servo : `STEP`, `SINE`, `CHIRP`, `RAND`, `REV`, `STEPAT`. Pilotée par `identification/servo/run_*.py`. |

Bibliothèques : Adafruit NAU7802 (banc de poussée) ; le reste n'utilise que le noyau ESP32 (RMT, PCNT, UART).
