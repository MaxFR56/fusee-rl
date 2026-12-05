#!/bin/bash
# choix de la grille légère : montée + couples, 10 tirages, NMPC C (RTI découpé)
cd "$(dirname "$0")"
for b in c25 c20 c25h r40; do
  PI_BUILD=build/$b SUFFIXE=_$b QUI=nmpc PROC=8 python3 eval_pi.py 10 montee couples 2>&1 | grep "^\[" > logs/balayage_$b.txt
done
echo fini > logs/balayage.fini
