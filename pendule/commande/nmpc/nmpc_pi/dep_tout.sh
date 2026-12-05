#!/bin/bash
cd "$(dirname "$0")"
for M in pi vpn; do
  MODE=$M CALC_MED=0.0095 CALC_P99=0.0128 DEP_BUILD=build/s10 PROC=6 python3 deporte.py 10 montee couples poussees > logs/dep_$M.txt 2>&1
done
echo FIN > logs/dep.fini
