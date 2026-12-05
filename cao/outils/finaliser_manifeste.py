# -*- coding: utf-8 -*-
"""finaliser_manifeste.py — après compression : poids, triangles (lus dans les GLB) et contrôles dans modeles.json.
   python3 cao/outils/finaliser_manifeste.py"""
import json, struct, os
SITE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'glb')
TRAVAIL = os.environ.get('CAO_TRAVAIL', 'travail')           # dossier de travail (GLB bruts)


def lire_glb(chemin):
    b = open(chemin, 'rb').read()
    n = struct.unpack('<I', b[12:16])[0]
    return json.loads(b[20:20 + n])


def triangles(g):
    par_mesh = [sum(g['accessors'][p['indices']]['count'] // 3 for p in m['primitives']) for m in g['meshes']]
    aff = sum(par_mesh[n['mesh']] for n in g['nodes'] if 'mesh' in n)
    return sum(par_mesh), aff


man = json.load(open(os.path.join(SITE, 'modeles.json')))
total = 0
for cle in ('fusee', 'fusee_hero', 'pendule'):
    f = os.path.join(SITE, cle + '.glb')
    g = lire_glb(f)
    u, a = triangles(g)
    taille = os.path.getsize(f)
    total += taille
    e = man[cle]
    e['triangles'] = dict(uniques=u, affiches=a)
    e['poids_octets'] = taille
    e['extensions'] = g.get('extensionsRequired', [])
    src = 'pendule' if cle == 'pendule' else 'fusee'
    d = json.load(open(os.path.join(TRAVAIL, src + '.json')))
    dbl = sum(1 for s in d['sautes'] if s[0] == 'doublon_meme_place')
    e['controle'] = dict(
        pieces_visibles_freecad=len(d['instances']) + dbl,
        doublons_meme_place=dbl,
        instances_extraites=len(d['instances']),
        note="pieces_visibles_freecad = feuilles visibles comptées par FreeCAD (getSubObjects + isElementVisible, "
             "compter_visibles.py), y compris les objets listés deux fois (dans un groupe ET dans le Part) ; "
             "les doublons au même endroit ne sont exportés qu'une fois")
    print(cle, taille, u, a, e['extensions'])
man['_decodeur'] = dict(compression='meshopt (gltfpack 1.3, -cc -ce ext)',
                        extensions=['EXT_meshopt_compression', 'KHR_mesh_quantization'],
                        decodeur="three/examples/jsm/libs/meshopt_decoder.module.js (MeshoptDecoder, pas de wasm séparé : "
                                 "le module JS embarque le wasm en base64, compatible file://)",
                        poids_total_octets=total)
json.dump(man, open(os.path.join(SITE, 'modeles.json'), 'w'), ensure_ascii=False, indent=1)
