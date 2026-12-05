#!/bin/bash
# rendre.sh <glb> <cle_manifeste> <eclate|braque> <sortie.png> [options URL]
# Aperçu de contrôle 4 vues (three.js 0.187 + Chromium sans écran, SwiftShader).
# Préparation (une fois) : dans un dossier de travail contenant apercu.html, les GLB et modeles.json :
#   ln -sfn <paquet npm three 0.187> three        # build/ + examples/jsm/
#   python3 -m http.server 8799 --bind 127.0.0.1 --directory <dossier de travail> &
# Exemples :
#   ./rendre.sh fusee.glb fusee eclate apercu_fusee.png
#   ./rendre.sh fusee.glb fusee braque apercu_fusee_cardan.png "&sans_coque=2"     (cardan seul, braqué 15°/15°)
#   ./rendre.sh pendule.glb pendule braque apercu_pendule_tete.png "&cible=tete"
# Le titre renvoyé donne triangles, nombre de maillages, taille (m) et les nœuds du manifeste absents du GLB.
U="http://127.0.0.1:8799/apercu.html?m=$1&cle=$2&v4=$3$5"
O="--headless=new --no-sandbox --use-angle=swiftshader --enable-unsafe-swiftshader --virtual-time-budget=90000"
timeout 180 chromium $O --window-size=1600,1200 --hide-scrollbars --screenshot=$4 "$U" 2>/dev/null
timeout 180 chromium $O --dump-dom "$U" 2>/dev/null | grep -o "<title>[^<]*"
