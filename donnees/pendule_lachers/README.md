# Lâchers libres du bras du pendule (14/11/2026) et paramètres identifiés du pendule

**English summary.** Free-swing release tests of the inverted-pendulum arm (motor off, head held in line), recorded on
14 Nov 2026 (encoder 2400 counts/rev at 500 Hz), plus the pendulum model parameters identified on that day. Used by
`experiences/m_validation.py` to compare measured and simulated motion (cross-validated: fit on two series, predict the third).

Provenance : projet « pendule inversé à poussée vectorielle » de l'auteur (dossier `pendule_RL`, dont le code est publié
dans `../../pendule/`), extrait le 26/11/2026 par `python experiences/m_validation.py --preparer` (transformation exacte
dans `preparer()`). Chemins d'origine ramenés à `pendule_RL/…` ; aucune autre modification.

| Fichier | Contenu |
|---|---|
| `20261114_115938_lacher_petit.csv.gz` | petit lâcher (≈ 11-32°), 360 s ; colonnes `t_s` (horloge µs de l'ESP32, déroulée, 0 au début), `pas` (codeur du bras, 2 400 pas/tour, 0 = position de mise sous tension, bras pendant) |
| `20261114_121035_lacher_moyen.csv.gz` | moyen lâcher (≈ 74-108°), mêmes colonnes |
| `20261114_122105_lacher_grand.csv.gz` | grand lâcher (≈ 140°), mêmes colonnes ; un train arrêté à la main (t = 318-334 s) est exclu |
| `lachers_20261114.json` | paramètres du bras ajustés sur les trois lâchers (`ident_lachers_origine.py.txt`) : ω0² (`w02`), b/J, C/J, c_a/J, α_eq, k_s, erreurs rms par train |
| `tete_20261114.json` | couplage tête-bras (η, κ, zéro du servo), essais C + D du 14/11 |
| `poussee_20261114.json` | poussée en place T/mgr(gaz·V), τ_m, retard, pas effectif k_p (essais E, G et pompages du 14/11) |
| `servo_pendule_20261114.json` | servo du pendule réajusté sur l'essai aléatoire G du 14/11 |
| `ident_lachers_origine.py.txt`, `pendule_origine.py.txt` | scripts d'origine (identification des lâchers, modèle du pendule), copiés tels quels pour référence ; l'extension `.txt` signale qu'ils ne sont pas destinés à être exécutés depuis ce dossier (le calcul refait est dans `experiences/m_validation.py`) |

Angle : α = pas · 2π/2400, ramené dans [−π, π[ (0 = pendant). Les journaux du pendule en boucle fermée utilisés pour la
prédiction sont dans `../pendule/` (voir `../README.md`).

Recalcul : `python experiences/m_validation.py` (CPU, ≈ 8 min) → `experiences/resultats_m/validation.json` et `experiences/resultats_m/resume.md`.
