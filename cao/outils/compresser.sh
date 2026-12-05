#!/bin/bash
# compresser.sh — compression meshopt des GLB bruts (node + npm requis).
# gltfpack (npm, version wasm) n'écrit que dans le répertoire courant : chemins RELATIFS obligatoires.
#   npm install gltfpack     (une fois, dans le dossier de travail)
#   copier fusee_brut.glb, fusee_hero_brut.glb, pendule_brut.glb (dossier $CAO_TRAVAIL) à côté de ce script,
#   ./compresser.sh, puis copier fusee.glb, fusee_hero.glb, pendule.glb dans cao/glb/
# -cc : meshopt (EXT_meshopt_compression) + quantification (KHR_mesh_quantization) ; -kn : garde les nœuds nommés
# -vn 10 : normales sur 10 bits (8 par défaut : reflets en escalier sur les grands cylindres)
# hero et pendule : simplification bornée (-si 0.5, erreur ≤ 0,03 % de la taille de chaque maillage) pour les fils
set -e
cd "$(dirname "$0")"
rm -f fusee.glb fusee_hero.glb pendule.glb
npx gltfpack -i fusee_brut.glb      -o fusee.glb      -cc -ce ext -kn -vn 10
npx gltfpack -i fusee_hero_brut.glb -o fusee_hero.glb -cc -ce ext -kn -vn 10 -si 0.5 -se 0.0005
npx gltfpack -i pendule_brut.glb    -o pendule.glb    -cc -ce ext -kn -vn 10 -si 0.5 -se 0.0003
ls -la fusee.glb fusee_hero.glb pendule.glb
