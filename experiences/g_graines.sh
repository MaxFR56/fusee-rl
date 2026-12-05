#!/usr/bin/env bash
# Trois graines d'entraînement indépendantes de la politique amortie 48×48 (procédure DAgger standard du volet E, sans reprise
# de données : chaque graine collecte ses propres démonstrations), puis évaluation finale sur les batteries de test de D.
# 5 itérations DAgger (et non 8 comme la 64×64) : au-delà, le jeu de données dépasse une limite mémoire de 8 Go ; la courbe de validation de E est plate après l'itération 2.
# Durée : ≈ 17 min d'entraînement + ≈ 6 min d évaluation par graine (RTX 5090).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
GRAINES=${GRAINES:-"10 11 12"}
POLS=""
for g in $GRAINES; do
  nom=amortie48_g$g
  if [ ! -f experiences/resultats_e/$nom/politique.npz ]; then
    $PY experiences/e_amortie.py --nom $nom --cache 48,48 --n_ep 2048 --iters 5 --epochs0 40 --epochs 15 --graine $g \
      > experiences/resultats_e/log_$nom.txt 2>&1
  fi
  POLS="$POLS${POLS:+,}$nom=experiences/resultats_e/$nom/politique.npz"
done
$PY experiences/e_evaluation.py --pol "$POLS" --sortie evaluation_graines.json > experiences/resultats_e/log_evaluation_graines.txt 2>&1
echo terminé
