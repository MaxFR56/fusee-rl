#!/usr/bin/env bash
# Recalcule TOUT depuis zéro (GPU requis ; ≈ 6 à 8 h sur une RTX 5090, estimé d'après les journaux des étapes B à G).
# Chaque étape écrit son journal dans experiences/resultats_*/ ; les figures et tableaux sont refaits à la fin (make figures).
# Les résultats changent de ±1-2 points d'une relance à l'autre (réductions GPU non déterministes, voir README).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
export XLA_PYTHON_CLIENT_PREALLOCATE=false
E=experiences/resultats_e
etape() { echo "=== $(date +%H:%M) $*"; }

etape "B : validation du simulateur et stabilité (figures b_*)"
$PY experiences/b_figures_validation.py > experiences/resultats_b/log_validation.txt 2>&1
$PY experiences/b_stabilite.py > experiences/resultats_b/log_stabilite.txt 2>&1

etape "D : baselines et MPC sur les 7 batteries, oracle, ablations ; mode drone ; temps de calcul"
$PY experiences/d_campagne.py --n 1000 --oracle --abl mpc_N10,mpc_N30,mpc_N40,mpc_N60,mpc_it2,mpc_sans_retour,mpc_sans_perturbation \
    > experiences/resultats_d/log_campagne.txt 2>&1
$PY experiences/d_mode_drone.py 200 > experiences/resultats_d/log_mode_drone.txt 2>&1
$PY experiences/d_temps_calcul.py > experiences/resultats_d/log_temps_calcul.txt 2>&1

etape "E : politiques amorties (DAgger), PPO, évaluation, coût d'inférence, traces, étage"
$PY experiences/e_amortie.py --nom amortie64 --n_ep 2048 --iters 8 > $E/log_amortie64.txt 2>&1
$PY experiences/e_amortie.py --nom amortie64_dart --n_ep 2048 --iters 8 --bruit 0.12 --bruit_dagger 0.08 --graine 1 > $E/log_amortie64_dart.txt 2>&1
$PY experiences/e_amortie.py --nom amortie48 --cache 48,48 --donnees $E/amortie64/donnees.npz --sous_ech 2 --iters 3 \
    --epochs0 30 --epochs 12 --graine 2 > $E/log_amortie48.txt 2>&1
$PY experiences/e_mpc_validation.py > $E/log_mpc_validation.txt 2>&1
$PY experiences/e_ppo.py --nom ppo_affine --depart $E/amortie64/politique.npz --pas 2e9 --kl 1.0 --gel 20 --chunk 20 \
    --eval_tous 200 > $E/log_ppo_affine.txt 2>&1
$PY experiences/e_ppo.py --nom ppo_zero --normalisation $E/amortie64/politique.npz --pas 3e9 --kl 0 --gel 0 --lr 3e-4 \
    --log_std -0.7 --chunk 20 --eval_tous 400 > $E/log_ppo_zero.txt 2>&1
POLS=amortie=$E/amortie64/politique.npz,amortie_dart=$E/amortie64_dart/politique.npz,amortie48=$E/amortie48/politique.npz,ppo=$E/ppo_affine/politique_dernier.npz,ppo_zero=$E/ppo_zero/politique.npz
$PY experiences/e_evaluation.py --pol $POLS > $E/log_evaluation.txt 2>&1
$PY experiences/e_temps_inference.py amortie=$E/amortie64/politique.npz,amortie48=$E/amortie48/politique.npz,ppo=$E/ppo_affine/politique_dernier.npz \
    > $E/log_temps_inference.txt 2>&1
$PY experiences/e_traces.py --pol amortie=$E/amortie64/politique.npz,amortie48=$E/amortie48/politique.npz,ppo=$E/ppo_affine/politique_dernier.npz,ppo_zero=$E/ppo_zero/politique.npz \
    > $E/log_traces.txt 2>&1
$PY experiences/e_etage.py --etapes expert,dagger,test,expert_v2,traces,temps > $E/log_etage.txt 2>&1

etape "G : trois graines de la politique 48×48 ; comparaison à budget de calcul égal"
PY=$PY experiences/g_graines.sh
PY=$PY experiences/g_campagne_budget.sh > experiences/resultats_g/log_campagne.txt 2>&1

etape "Site : traces 3D rejouées (mêmes contrôleurs, mêmes épisodes)"
mkdir -p experiences/resultats_site
$PY experiences/site_traces.py > experiences/resultats_site/log_site_traces.txt 2>&1

etape "figures et tableaux"
make figures PY=$PY
etape "fini"
