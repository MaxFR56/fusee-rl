# Modèle du pendule

## `sim_base/` — simulateur de base et identifications (14-15/11/2026)
`pendule.py` (modèle : bras, tête, servo identifié, moteur à premier ordre retardé, bus), `commande.py` (pompage à énergie régulée + LQR, consignes), `ident_lachers.py` (frottements du bras sur les lâchers libres, validation croisée), `ident_poussee.py` (poussée en place, pas effectif), `ident_tete.py` (levier de la tête), `servo_pendule.py` (servo sur l'essai aléatoire), `fit_avance*.py`, `rejeu.py` et `prediction.py` (rejeu des journaux réels), `robustesse.py`, `suivi_analyse.py`, `fig_*.py` ; `params/` : paramètres identifiés datés (`lachers_20261114.json`, `poussee_20261114.json`, `servo_pendule_20261114.json`, `tete_20261114.json`), table de consignes ; le gain LQR K_lqr_G55 est recopié en clair dans les scripts qui l'utilisent.

## Simulateur fidèle (15/11/2026, JAX ; fichiers à la racine de `modele/`)
`env_base.py` → `env_fidele.py` (ajoute ce que les essais réels ont montré : retard de la décision à la tête, coupures de tête, bruit de poussée, bus), `bras_id.py` / `bras_id2.py` / `fenetres_id.py` / `servo_id.py` / `bruit_id.py` (identification sur les journaux), `journaux.py` et `rejeu_lib.py` (lecture et rejeu des journaux), `abc_calib.py` / `abc_post2.py` (calibration bayésienne approchée), `validation.py` / `tableau_validation.py` / `evalue.py` (prédictions à horizon fixe contre les journaux), `chaine_fidele.py` / `chaine2.py` / `pipeline.py` (chaîne complète), `nmpc_fidele.py`, `controleur_*.py`, `tete.py`, `comparer_politiques.py`, `politique_stats.py`, `coupures.py`, `ablation*.py`, figures. `params_fideles.json` = paramètres retenus ; `params_fideles_v0.json`, `params_calib.json`, `params_garage*.json` = variantes.

`PARAMS_DIR` pointe vers `sim/params` du dossier de travail = `sim_base/params` ici.

Les scripts gardent l'arborescence du projet d'origine : `sim/` = `sim_base/` et `sim_fidele/` = ce dossier ; la racine se règle par la variable d'environnement `PENDULE_RL`.
