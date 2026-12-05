# Masses du banc

Bilan de masses et d'inertie du pendule, calculé pièce par pièce sur la CAO puis recalé par les pesées du 22/10/2026
(hélice 4 g, servo + câble + 2 équerres 112 g, bras 569 g, jonction 7 g ; impressions au PLA 1,24 ; visserie au volume).
Valeurs de référence : `bilan.json` et `masses.csv`. L'état antérieur aux pesées (27/09) est gardé dans
`masses_avant_pesees.csv` et `bilan_avant_pesees.json`.

Aucune matière n'est affectée dans le CAD ; les masses sont calculées à côté, pièce par pièce, sur les 370 pièces
visibles d'`AssFinale` (objets masqués exclus : KP08, `Base` en double).

| fichier | rôle |
|---|---|
| `extract_tree.py` | `freecadcmd` : parcourt AssFinale et relève, pour chaque pièce visible, volume, CdG et tenseur d'inertie dans le repère global → `tree.json` (doublons de groupes retirés → `tree_unique.json` ; fichiers intermédiaires non versionnés) |
| `attribuer_masses.py` | règles matière + masses constructeur (`DS`) → `masses.csv`, `bilan.json` |
| `masses.csv` | **une ligne par pièce** : ensemble (mobile / fixe), matière, méthode, V, `rho_eq`, masse, CdG, inertie au CdG (g·mm², repère global), source |
| `poutre_bras.py` | estimation des modes du bras (poutre, sections lues dans `Bras.FCStd`) |

Deux méthodes :
- **densité** × volume CAD, pour les pièces à géométrie réelle ;
- **fiche** constructeur, répartie sur les solides du composant au prorata du volume, pour les maquettes (moteur creux, servo simplifié, alimentations en bloc).

`rho_eq = m / V` est la masse volumique à donner à un modèle Nastran ou Ansys maillé sur la géométrie CAD. Sinon, on met un CONM2 au CdG avec l'inertie de la ligne.

## Résultat (après pesées, `bilan.json`)

| | masse | CdG | J autour du pivot |
|---|---|---|---|
| **Ensemble mobile** | **981 g** | r_cg = **286 mm** (x : +2 mm hors plan) | **0,120 kg·m²** ; rayon de giration 350 mm |
| Bâti et plateau | 42,3 kg | | |
| **Total** | **43,3 kg** | | |

Pôle instable `p = √(m g r_cg / J)` = **4,79 rad/s** (τ = 209 ms). Pendule en bas : **0,76 Hz**.
Avant les pesées (27/09) : 1 138 g, r_cg 287 mm, J 0,139 kg·m², même pôle instable ; estimation à densité uniforme : r_cg 310 mm, J 0,116 kg·m².

Couple de gravité maximal : `m g r_cg` = **2,75 N·m**. Poussée qu'il faut pour tenir le bras à l'horizontale :
2,75 / 0,543 = **5,1 N**, au-dessus du plafond d'environ 5 N de l'alimentation LRS-100-12 : le pompage est
donc obligatoire à ce plafond. La montée directe demande une alimentation plus forte, par exemple la LRS-350.

### Mobile : part de J par famille de pièces (`bilan.json`)

| famille | g | % J |
|---|---|---|
| bras usiné | 569,0 | 31,5 |
| servo ST3025 | 85,9 | 20,5 |
| peson (bloc alu) | 105,7 | 20,4 |
| moteur 2207 | 33,5 | 9,7 |
| visserie | 24,5 | 5,1 |
| équerre haute ST3025 | 10,7 | 2,8 |
| fil de puissance silicone | 22,0 | 2,1 |
| équerre basse ST3025 | 8,8 | 2,0 |
| jonction servo-moteur | 7,0 | 1,9 |
| hélice 51466 | 4,0 | 1,2 |
| ESC F45A (enveloppe) | 10,0 | 0,7 |
| clip / support imprimé | 4,4 | 0,6 |
| berceau ESC imprimé | 7,4 | 0,5 |

Familles restantes (< 0,5 % de J chacune) : voir `bilan.json`.

### Fixe (principaux)

Fonte 18,1 kg · tubes acier 16,0 kg · plateau bouleau 4,85 kg · barres d'haltère 0,97 kg ·
boîtier secteur complet ≈ 1,3 kg · bouchons imprimés 0,17 kg · 2 KP000 0,12 kg.

## Matières (densité × V CAD)

| matière | g/cm³ | pièces |
|---|---|---|
| acier | 7,85 | tubes, axe, entretoises, barre d'haltère |
| inox A2 | 7,93 | visserie |
| 6061 | 2,70 | bras, pesons, jonction, plaque et entretoise du codeur, équerres ST3025 |
| PLA imprimé | 1,24 | toutes les pièces imprimées, volume CAD plein (avant les pesées : PETG 1,10 / 0,80 / 0,60 selon la taille) |
| bouleau 3/4" | 0,68 | plateau |
| fils silicone / 26 AWG PTFE / 4 × 24 blindé | 2,5 / 3,7 / 1,8 | ramené à la section pleine du modèle |

## Masses non pesées (valeur constructeur ou nominale)

| pièce | valeur prise | poids dans le résultat |
|---|---|---|
| disques 5 lb (et leur Ø / épaisseur réels) | 2 268 g nominal | **tout le bilan du bâti** |
| bague H1235 | 50 g | bâti, négligeable |
| codeur LPD3806 sans câble | 80 g | bâti, négligeable |
| Freenove ESP32-S3 | 11 g | négligeable |
| partage fond / couvercle Hammond | 465 / 135 g | négligeable |

Le rotor de la bague et l'arbre du codeur sont comptés dans le fixe : sur l'axe, ils ne changent pas J.
