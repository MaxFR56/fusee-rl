# compter_visibles.py — contrôle indépendant : nombre de pièces visibles selon FreeCAD lui-même
# (getSubObjects + isElementVisible), à comparer aux instances exportées. freecadcmd, lecture seule.
import os, sys, FreeCAD as App
doc = App.openDocument(os.environ['FC_DOC'])
SAUTE = ('Sketcher::', 'PartDesign::CoordinateSystem', 'PartDesign::Plane', 'PartDesign::Line', 'PartDesign::Point',
         'App::Origin', 'App::Line', 'App::Plane', 'App::Point', 'Spreadsheet::', 'Part::Datum', 'Part::Part2DObject',
         'App::VarSet', 'App::FeaturePython', 'App::TextDocument', 'App::MaterialObject')
CONT = ('App::Part', 'App::DocumentObjectGroup', 'App::Link', 'Assembly::AssemblyObject', 'App::LinkGroup')
n, vus = 0, set()
def rec(obj, chemin, profondeur=0):
    global n
    if profondeur > 30: return
    for sub in obj.getSubObjects():
        s = obj.getSubObject(sub, retType=1)
        if s is None: continue
        v = obj.isElementVisible(sub)
        if v == 0 or (v < 0 and not getattr(s, 'Visibility', True)): continue
        lk = s.getLinkedObject(True)
        if any(lk.TypeId.startswith(t) for t in SAUTE): continue
        if lk.TypeId in CONT or s.TypeId in CONT and lk.TypeId in CONT:
            rec(s, chemin + sub, profondeur + 1)
            continue
        if lk.TypeId.startswith('App::') : continue
        if not hasattr(lk, 'Shape') or lk.Shape.isNull() or not lk.Shape.Faces: continue
        cle = chemin + sub
        if cle in vus: continue
        vus.add(cle); n += 1
for r in [o for o in doc.Objects if not o.InList]:
    if r.TypeId in ('App::Part',) or (r.TypeId.startswith('App::DocumentObjectGroup') and r.Visibility):
        rec(r, r.Name + '.')
    elif hasattr(r, 'Shape') and r.Visibility and not any(r.TypeId.startswith(t) for t in SAUTE) and r.TypeId not in CONT:
        n += 1
print("PIECES_VISIBLES_FREECAD", n)
import json; json.dump(sorted(vus), open("/tmp/cao_vus.json","w"), ensure_ascii=False)
