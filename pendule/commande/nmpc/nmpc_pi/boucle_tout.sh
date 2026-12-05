#!/bin/bash
# boucle fermée simulée sur le Pi : c25 / s10, RTI découpé / complet, montée / couples, tirages 0 et 1
cd "$(dirname "$0")"
for b in c25 s10; do for sp in 1 0; do for sc in montee couples; do
  SPLIT=$sp timeout 1500 python3 boucle_pi.py build/$b $sc 0 1 >> boucle_tout.log 2>&1 || echo "$b $sp $sc code $?" >> boucle_tout.log
done; done; done
echo FIN >> boucle_tout.log
