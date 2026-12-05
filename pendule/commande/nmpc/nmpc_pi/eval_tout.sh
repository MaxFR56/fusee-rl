#!/bin/bash
cd "$(dirname "$0")"
export PI_BUILD=build/c25 SPLIT=0 PROC=6
QUI=nmpc,rl,main python3 eval_pi.py 10 montee tenue couples poussees retard50 retard100 gaz35 tete30 > logs/eval_tout.txt 2>&1
for M in pi vpn; do
  MODE=$M CALC_MED=0.017 CALC_P99=0.075 DEP_BUILD=build/c25 python3 deporte.py 10 montee couples poussees > logs/dep_$M.txt 2>&1
done
echo FIN > logs/eval_tout.fini
