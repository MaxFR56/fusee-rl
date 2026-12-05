#!/usr/bin/env bash
# Volet information — entraînement des 6 politiques (2 variantes × 3 graines), 3 à la fois sur le GPU, puis évaluation.
#   enrichie_g{10,11,12} : observation enrichie (32 entrées) + télémètre MTF-01 réaliste
#   robuste_g{10,11,12}  : observation de E (28 entrées) + randomisation de domaine calibrée sur le banc
# Durée : ≈ 40 min par politique, 3 en parallèle (≈ 3 h) ; évaluation ≈ 1 h.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.22
R=experiences/resultats_i
mkdir -p $R
lancer() {  # nom options...
  local nom=$1; shift
  [ -f $R/$nom/politique.npz ] && return 0
  $PY experiences/i_amortie.py --nom $nom "$@" > $R/log_$nom.txt 2>&1
}
# 3 entraînements à la fois (file d'attente)
printf '%s\n' "enrichie_g10 --enrichi --mtf01 --graine 10" "robuste_g10 --dr --graine 10" \
  "enrichie_g11 --enrichi --mtf01 --graine 11" "robuste_g11 --dr --graine 11" \
  "enrichie_g12 --enrichi --mtf01 --graine 12" "robuste_g12 --dr --graine 12" > $R/.file_attente.txt
export -f lancer; export PY R
xargs -P ${PARALLELE:-3} -L 1 bash -c 'lancer "$@"' _ < $R/.file_attente.txt
echo "entraînements terminés"
if [ "${EVAL:-1}" = 1 ]; then
  $PY experiences/i_evaluation.py > $R/log_evaluation.txt 2>&1
  echo "évaluation terminée"
fi
