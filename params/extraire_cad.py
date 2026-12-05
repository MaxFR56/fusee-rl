# -*- coding: utf-8 -*-
"""Extraction géométrique de la CAO de la fusée (lecture seule du projet CAO, variable FUSEE_TVC_CAO) — à lancer dans freecadcmd :
    FUSEE_TVC_CAO=<chemin vers le projet CAO> freecadcmd params/extraire_cad.py
Parcourt l'assemblage « Fusée » (sous-assemblages TVC, Bloc moteur, Batterie) comme le script de masse du projet CAO
et écrit, pour chaque solide : chemin, fichier source, volume (mm³), aire (mm²), CdG (mm), matrice d'inertie
à densité 1 au CdG du solide (mm⁵), boîte englobante. Aucune masse ici : les matériaux sont dans masses_cad.py
(rejouable sans FreeCAD). Repère = repère fusée/TVC : Z = axe (vers le nez), origine = centre du cardan."""
import json, os, datetime
import FreeCAD as App
import Part

# Chemin vers le projet CAO de la fusée (dépôt FreeCAD séparé, non publié) : variable FUSEE_TVC_CAO.
RACINE = os.environ.get('FUSEE_TVC_CAO', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'fusee-tvc'))
ASM = os.path.join(RACINE, 'cad', 'assemblages')
SORTIE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cad_extrait.json')


def parcourir(asm, pl, chemin, out):
    for lk in [o for o in asm.Group if o.TypeId == 'App::Link']:
        cible = lk.LinkedObject
        plk = pl.multiply(lk.Placement)
        if getattr(cible, 'Type', '') == 'Assembly':
            parcourir(cible, plk, chemin + [lk.Label], out)
            continue
        try:
            sh = Part.getShape(cible, '', needSubElement=False, transform=False)
        except Exception:
            continue
        if sh.isNull():
            continue
        solides = [s for s in sh.Solids if s.Volume > 1e-6]
        if not solides:
            continue
        sh = Part.makeCompound(solides)
        sh.Placement = plk.multiply(sh.Placement)
        out.append((chemin + [lk.Label], cible.Document.FileName, sh))


doc = App.openDocument(os.path.join(ASM, 'Fusée.FCStd'), True)   # caché, jamais enregistré
asm = doc.getObject('Assembly')
lst = []
parcourir(asm, asm.Placement, [], lst)
pieces = []
for chemin, fic, sh in lst:
    sol = []
    for s in sh.Solids:
        M = s.MatrixOfInertia
        c = s.CenterOfMass
        bb = s.BoundBox
        sol.append({'V': s.Volume, 'A': s.Area, 'c': [c.x, c.y, c.z],
                    'I1': [[M.A11, M.A12, M.A13], [M.A21, M.A22, M.A23], [M.A31, M.A32, M.A33]],
                    'bb': [bb.XMin, bb.YMin, bb.ZMin, bb.XMax, bb.YMax, bb.ZMax]})
    pieces.append({'chemin': chemin, 'fichier': os.path.relpath(fic, RACINE), 'solides': sol})
commit = os.popen('git -C %s log -1 --format=%%h' % RACINE).read().strip()
json.dump({'source': 'fusee-tvc cad/assemblages/Fusée.FCStd', 'commit_fusee_tvc': commit,
           'date': datetime.datetime.now().isoformat(timespec='seconds'),
           'unites': {'V': 'mm3', 'A': 'mm2', 'c': 'mm', 'I1': 'mm5 (densité 1, au CdG du solide)'},
           'pieces': pieces}, open(SORTIE, 'w'), indent=0, ensure_ascii=False)
App.closeDocument(doc.Name)
print('EXTRAIT', len(pieces), 'pièces ->', SORTIE)
