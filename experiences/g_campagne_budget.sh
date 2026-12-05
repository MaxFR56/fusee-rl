#!/usr/bin/env bash
# Campagne « budget de calcul égal » (≈ 50 min sur RTX 5090) : variantes réalistes sur les 7 batteries, puis balayage
# de la latence sur V et U-modele (avec et sans compensation).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
$PY experiences/g_budget_calcul.py --flop
$PY experiences/g_budget_calcul.py --variantes mpc_lat320_c,mpc_it2_lat120_c,mpc_reduit_lat40_c
$PY experiences/g_budget_calcul.py --batteries V,U-modele \
    --variantes mpc_lat40_c,mpc_lat80_c,mpc_lat160_c,mpc_lat40,mpc_lat80,mpc_lat160,mpc_lat320
$PY experiences/g_budget_calcul.py --batteries V,U-modele --variantes mpc_N7_it1_lat40_c
echo terminé
