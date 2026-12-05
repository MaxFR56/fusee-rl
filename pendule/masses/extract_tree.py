# Parcours d'AssFinale : chaque feuille visible avec volume, CdG, inertie (repère global)
import FreeCAD as App, Part, json, sys
import os
PENDULE_RL = os.environ.get("PENDULE_RL", "pendule_RL")   # racine du projet d'origine du banc (journaux bruts, paramètres)
DOC = PENDULE_RL + "/CAD/AssFinale.FCStd"
doc = App.openDocument(DOC)
doc.recompute() if False else None
CONTAINERS = ("App::Part", "App::DocumentObjectGroup", "App::Link", "App::LinkGroup",
              "Assembly::AssemblyObject", "App::LinkElement")
out = []
def is_container(o):
    lo = o.getLinkedObject(True)
    return o.TypeId in CONTAINERS and (lo.TypeId in CONTAINERS or lo.TypeId.startswith("App::Part"))
def walk(top, path, depth, chain):
    o = top.getSubObject(path, retType=1) if path else top
    if isinstance(o, tuple): o = o[0]
    if o is None: return
    lo = o.getLinkedObject(True)
    subs = o.getSubObjects() if (o.TypeId in CONTAINERS) else []
    if subs and lo.TypeId not in ("PartDesign::Body",) and not lo.TypeId.startswith("Part::") :
        for s in subs:
            nm = s[:-1] if s.endswith('.') else s
            try:
                v = o.isElementVisible(nm)
            except Exception:
                v = -1
            if v == 0: continue
            child = o.getSubObject(s, retType=1)
            if child is None: continue
            cobj = child[0] if isinstance(child, tuple) else child
            if v == -1 and hasattr(cobj, "Visibility") and not cobj.Visibility: continue
            walk(top, path + s, depth+1, chain + [cobj.Label])
        return
    # feuille
    try:
        leaf(top, path, o, lo, chain)
    except Exception as e:
        print("@@@ERRLEAF", path, o.Label, e)
def leaf(top, path, o, lo, chain):
    try:
        sh = Part.getShape(top, path, needSubElement=False, transform=True)
    except Exception as e:
        print("@@@ERR", path, e); return
    sols = sh.Solids
    V = sum(s.Volume for s in sols)
    rec = dict(path=top.Name+"."+path, label=o.Label, linked=lo.Label, type=lo.TypeId,
               doc=lo.Document.Name, chain=chain, nsol=len(sols), V=V,
               bbox=[sh.BoundBox.XMin, sh.BoundBox.XMax, sh.BoundBox.YMin, sh.BoundBox.YMax, sh.BoundBox.ZMin, sh.BoundBox.ZMax],
               area=sh.Area)
    if sols and V > 0:
        cx = sum(s.Volume*s.CenterOfMass.x for s in sols)/V
        cy = sum(s.Volume*s.CenterOfMass.y for s in sols)/V
        cz = sum(s.Volume*s.CenterOfMass.z for s in sols)/V
        rec["com"] = [cx, cy, cz]
        # inertie (densité 1) autour du CdG global, repère global
        import numpy as np
        I = np.zeros((3,3))
        for s in sols:
            M = s.MatrixOfInertia  # autour du CdG du solide, densité 1 (mm^5)
            Ii = np.array([[M.A11,M.A12,M.A13],[M.A21,M.A22,M.A23],[M.A31,M.A32,M.A33]])
            d = np.array([s.CenterOfMass.x-cx, s.CenterOfMass.y-cy, s.CenterOfMass.z-cz])
            I += Ii + s.Volume*(np.dot(d,d)*np.eye(3) - np.outer(d,d))
        rec["I_V"] = I.tolist()
    mat = getattr(lo, "ShapeMaterial", None)
    rec["mat"] = getattr(mat, "Name", None) if mat else None
    out.append(rec)
roots = [o for o in doc.Objects if not o.InList and getattr(o, "Visibility", True)]
for r in roots:
    if r.TypeId in CONTAINERS:
        walk(r, "", 0, [r.Label])
    elif hasattr(r, "Shape"):
        walk(r, "", 0, [r.Label])
json.dump(out, open(PENDULE_RL + "/masses/tree.json","w"), indent=1)
print("@@@N", len(out), "roots", [r.Label for r in roots])
