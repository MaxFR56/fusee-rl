# -*- coding: utf-8 -*-
"""Profil extérieur r(z) de la fusée et surface des ailerons (pour l'aéro) — freecadcmd, lecture seule du projet CAO.
    FUSEE_TVC_CAO=<chemin vers le projet CAO> freecadcmd params/extraire_profil.py
r_max(z) : rayon maxi des coques (sans ailerons) ; plein(z) : fraction de la circonférence extérieure occupée par de la
matière (coques ajourées en losanges), par la longueur des arcs extérieurs de la section ; ailerons : envergure radiale par tranche."""
import json, math, os
import FreeCAD as App, Part
# Chemin vers le projet CAO de la fusée (dépôt FreeCAD séparé, non publié) : variable FUSEE_TVC_CAO.
RACINE = os.environ.get('FUSEE_TVC_CAO', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'fusee-tvc'))
PIE = os.path.join(RACINE, 'cad', 'pieces')
COQUES = ['Jupe basse', "Cage d'admission", "Cône d'entrée", 'Tube batterie', 'Tube électronique', 'Nez']
doc = App.openDocument(os.path.join(RACINE, 'cad', 'assemblages', 'Fusée.FCStd'), True)
asm = doc.getObject('Assembly')
formes = {}
def parcourir(a, pl):
    for lk in [o for o in a.Group if o.TypeId == 'App::Link']:
        c = lk.LinkedObject; plk = pl.multiply(lk.Placement)
        if getattr(c, 'Type', '') == 'Assembly':
            parcourir(c, plk); continue
        try:
            sh = Part.getShape(c, '', needSubElement=False, transform=False)
        except Exception:
            continue
        if sh.isNull(): continue
        sh = sh.copy(); sh.Placement = plk.multiply(sh.Placement)
        formes[lk.Label] = sh
parcourir(asm, asm.Placement)
coques = [formes[k] for k in COQUES if k in formes]
ail = formes.get('Aileron 80')
zmin = min(s.BoundBox.ZMin for s in coques + [ail]); zmax = max(s.BoundBox.ZMax for s in formes.values())
points_profil = []
z = math.floor(zmin) + 0.5
while z < zmax:
    rmax, plein, rail = 0.0, 0.0, 0.0
    for s in coques:
        if not (s.BoundBox.ZMin < z < s.BoundBox.ZMax): continue
        for w in s.slice(App.Vector(0, 0, 1), z):
            for p in w.discretize(Distance=0.5):
                rmax = max(rmax, math.hypot(p.x, p.y))
    if rmax > 0:   # fraction pleine de la peau : longueur des arcs de section à r > r_max − 0,8 mm / (2π r_max)
        lon = 0.0
        for s in coques:
            if not (s.BoundBox.ZMin < z < s.BoundBox.ZMax): continue
            for w in s.slice(App.Vector(0, 0, 1), z):
                for e in w.Edges:
                    pts = e.discretize(Distance=0.3)
                    for p0, p1 in zip(pts[:-1], pts[1:]):
                        if math.hypot((p0.x + p1.x) / 2, (p0.y + p1.y) / 2) > rmax - 0.8:
                            lon += (p1 - p0).Length
        plein = min(1.0, lon / (2 * math.pi * rmax))
    if ail and ail.BoundBox.ZMin < z < ail.BoundBox.ZMax:
        for w in ail.slice(App.Vector(0, 0, 1), z):
            for p in w.discretize(Distance=0.5):
                rail = max(rail, math.hypot(p.x, p.y))
    points_profil.append([round(z, 1), round(rmax, 2), round(plein, 3), round(rail, 2)])
    z += 4.0 if z < 520 else 2.0
json.dump({'colonnes': ['z_mm', 'r_max_mm', 'fraction_pleine', 'r_aileron_mm'], 'profil': points_profil,
           'z_min': zmin, 'z_max': zmax}, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'profil_ext.json'), 'w'), indent=0)
print('PROFIL', len(points_profil), zmin, zmax)
