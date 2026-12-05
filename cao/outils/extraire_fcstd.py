# -*- coding: utf-8 -*-
"""
extraire_fcstd.py — extrait d'un assemblage FreeCAD (App::Part / App::Link / Assembly4)
toutes les pièces VISIBLES, maillées, avec leur placement global et leurs couleurs réelles.

Sortie : <SORTIE>.json (instances, matériaux, contrôle) + <SORTIE>.npz (maillages uniques).
Le GLB est construit ensuite par export_fusee.py ou export_pendule.py (python3 + numpy, sans FreeCAD).

À lancer avec la GUI FreeCAD (les couleurs des ViewObject n'existent qu'avec elle), plate-forme
Qt « vnc » : la plate-forme « offscreen » se bloque à l'ouverture des gros documents, « vnc » fonctionne.

  FC_DOC=/chemin/Assemblage.FCStd FC_SORTIE=/tmp/x FC_COULEURS=/chemin/couleurs.json(optionnel) \
  QT_QPA_PLATFORM=vnc:size=640x480:port=5977 \
  "$FC_BIN" extraire_fcstd.py          (FC_BIN : exécutable FreeCAD 1.1 avec interface graphique)

Ne sauvegarde JAMAIS rien (lecture seule).
"""
import os, sys, json, time, math, traceback, re

LOG = open(os.environ.get('FC_SORTIE', '/tmp/extraction') + '.log', 'w')


def P(*a):
    print(*a, file=LOG)
    LOG.flush()


try:
    import numpy as np
    import FreeCAD as App
    import FreeCADGui as Gui
    import Part
    import MeshPart

    DOC = os.environ['FC_DOC']
    SORTIE = os.environ['FC_SORTIE']
    COUL_JSON = os.environ.get('FC_COULEURS')
    TOL_FIN_MAX = float(os.environ.get('FC_TOL_MAX', '0.10'))    # mm
    TOL_FIN_MIN = float(os.environ.get('FC_TOL_MIN', '0.02'))
    TOL_REL = float(os.environ.get('FC_TOL_REL', '0.0015'))      # x diagonale de la pièce
    ANG = float(os.environ.get('FC_ANG', '0.30'))                 # rad
    TOL_GROSSIER = float(os.environ.get('FC_TOL_GROSSIER', '0'))  # 0 = pas de version grossière
    FIL_ANG = float(os.environ.get('FC_FIL_ANG', '0.7'))          # rad, fils et gaines
    couleurs_fichier = json.load(open(COUL_JSON)) if COUL_JSON and os.path.exists(COUL_JSON) else {}

    # types sans géométrie utile (construction, contraintes, repères)
    SAUTE = ('Sketcher::', 'PartDesign::CoordinateSystem', 'PartDesign::Plane', 'PartDesign::Line',
             'PartDesign::Point', 'App::Origin', 'App::Line', 'App::Plane', 'App::Point',
             'Spreadsheet::', 'App::VarSet', 'App::TextDocument', 'App::FeaturePython',
             'App::MaterialObject', 'Part::Datum', 'Part::Part2DObject')

    t0 = time.time()
    doc = App.openDocument(DOC)
    P('document', doc.Name, 'objets', len(doc.Objects), 'ouvert en %.1f s' % (time.time() - t0))
    P('documents chargés', len(App.listDocuments()))

    # Visibilité ENREGISTRÉE (Document.xml) : les documents enregistrés sans GUI (freecadcmd) n'ont pas
    # de GuiDocument.xml, et la GUI les rouvre alors avec des vues masquées. On lit donc le fichier.
    import zipfile
    _vis_cache = {}

    def vis_fichier(d):
        if d.Name in _vis_cache:
            return _vis_cache[d.Name]
        res = {}
        try:
            x = zipfile.ZipFile(d.FileName).read('Document.xml').decode('utf-8', 'replace')
            i = x.find('<ObjectData')
            for bloc in x[i:].split('<Object name="')[1:]:
                nom = bloc[:bloc.find('"')]
                m = re.search(r'<Property name="Visibility"[^>]*>\s*<Bool value="(\w+)"', bloc)
                if m:
                    res[nom] = (m.group(1) == 'true')
        except Exception as e:
            P('visibilité illisible', d.Name, e)
        _vis_cache[d.Name] = res
        return res

    def visible(o):
        v = vis_fichier(o.Document).get(o.Name)
        if v is not None:
            return v
        try:
            return bool(o.Visibility)
        except Exception:
            return True

    def mat_of(pl):
        return pl.toMatrix() if hasattr(pl, 'toMatrix') else pl

    def vo_couleurs(o, nfaces):
        """(liste de (r,g,b,a) par face ou 1 élément, source)"""
        vo = getattr(o, 'ViewObject', None)
        if vo is None:
            return None, 'aucune_vue'
        try:
            sa = vo.ShapeAppearance
            cols = [(m.DiffuseColor[0], m.DiffuseColor[1], m.DiffuseColor[2], 1.0 - float(m.Transparency))
                    for m in sa]
            if len(cols) == nfaces and nfaces > 1 and len(set(cols)) > 1:
                return cols, 'par_face'
            return [cols[0]], 'objet'
        except Exception:
            pass
        try:
            c = vo.ShapeColor
            return [(c[0], c[1], c[2], 1.0 - vo.Transparency / 100.0)], 'ShapeColor'
        except Exception:
            return None, 'erreur'

    def couleurs_liens(pile, nfaces):
        """surcharges de couleur posées sur les liens parents (setElementColors / OverrideMaterial).
        pile = [(vue_du_lien, chemin_relatif_depuis_ce_lien)], du plus extérieur au plus intérieur."""
        par_face = [None] * nfaces
        for vo, rel in reversed(pile):          # l'extérieur gagne : on l'applique en dernier
            try:
                if getattr(vo, 'OverrideMaterial', False):
                    m = vo.ShapeMaterial
                    c = (m.DiffuseColor[0], m.DiffuseColor[1], m.DiffuseColor[2], 1 - float(m.Transparency))
                    par_face = [c] * nfaces
            except Exception:
                pass
            try:
                ec = vo.getElementColors()
            except Exception:
                ec = {}
            if not ec:
                continue
            # clés possibles : 'A.B.' (objet entier), 'A.B.Face3', 'Face3' (si rel vide)
            for k, c in ec.items():
                c = tuple(c) if len(c) == 4 else tuple(c) + (1.0,)
                if c[3] == 0.0 and len(c) == 4:   # alpha 0 = transparent dans setElementColors ? on garde opaque
                    pass
                kk = k.split(';')[0]
                if kk in ('Face', 'Edge', 'Vertex', 'Edge*', 'Face*'):
                    continue
                m = re.match(r'^(.*?)(Face(\d+))?$', kk)
                pref, fn = m.group(1), m.group(3)
                if pref.endswith('Face'):
                    pref = pref[:-4]
                if not rel.startswith(pref):
                    continue
                if fn is None:
                    if pref == '' or rel.startswith(pref):
                        par_face = [c] * nfaces
                elif pref == rel:
                    i = int(fn) - 1
                    if 0 <= i < nfaces:
                        par_face[i] = c
        return par_face

    def maille(forme, tol, ang):
        """maillage par face : positions (mm, repère local), normales exactes, triangles, n° de face"""
        forme = forme.copy()
        forme.Placement = App.Placement()
        try:
            MeshPart.meshFromShape(Shape=forme, LinearDeflection=tol, AngularDeflection=ang, Relative=False)
        except Exception as e:
            P('   meshFromShape a échoué', e)
        P_, N_, T_, F_ = [], [], [], []
        base = 0
        for fi, f in enumerate(forme.Faces):
            try:
                pts, tris = f.tessellate(tol)
            except Exception as e:
                P('   face %d non maillée : %s' % (fi, e))
                continue
            if not tris:
                continue
            pts_np = np.array([(p.x, p.y, p.z) for p in pts], dtype=np.float64)
            tri_np = np.array(tris, dtype=np.int64)
            nrm = None
            try:
                uv = f.getUVNodes()
                if len(uv) == len(pts):
                    nrm = np.array([tuple(f.normalAt(u, v)) for (u, v) in uv], dtype=np.float64)
            except Exception:
                nrm = None
            if nrm is None and f.Surface.__class__.__name__ == 'Plane':
                try:
                    u0, u1, v0, v1 = f.ParameterRange
                    n0 = f.normalAt((u0 + u1) / 2, (v0 + v1) / 2)
                    nrm = np.tile(np.array(tuple(n0)), (len(pts), 1))
                except Exception:
                    nrm = None
            # sinon (UV indisponibles) : moyenne pondérée des normales des triangles de la face
            # (lisse dans la face, vive au bord) — la projection point par point est trop lente
            # normale géométrique des triangles (sert à orienter et de secours)
            a, b, c = pts_np[tri_np[:, 0]], pts_np[tri_np[:, 1]], pts_np[tri_np[:, 2]]
            fn_ = np.cross(b - a, c - a)
            if nrm is None or not np.all(np.isfinite(nrm)):
                vn = np.zeros_like(pts_np)
                for k in range(3):
                    np.add.at(vn, tri_np[:, k], fn_)
                nrm = vn
            ln = np.linalg.norm(nrm, axis=1, keepdims=True)
            ln[ln == 0] = 1
            nrm = nrm / ln
            # cohérence enroulement / normales : si la majorité des triangles s'opposent, on inverse
            moy = (nrm[tri_np[:, 0]] + nrm[tri_np[:, 1]] + nrm[tri_np[:, 2]])
            s = np.einsum('ij,ij->i', fn_, moy)
            if np.sum(s < 0) > np.sum(s > 0):
                tri_np = tri_np[:, [0, 2, 1]]
            P_.append(pts_np); N_.append(nrm); T_.append(tri_np + base); F_.append(np.full(len(tri_np), fi))
            base += len(pts_np)
        if not P_:
            return None
        return (np.vstack(P_).astype(np.float32), np.vstack(N_).astype(np.float32),
                np.vstack(T_).astype(np.uint32), np.concatenate(F_).astype(np.uint32))

    # ------------------------------------------------------------------ parcours de l'arbre
    instances = []          # une par pièce placée
    maillages = {}          # clé feuille -> données
    infos_feuilles = {}
    sautes = []
    deja_vus = set()

    def feuille(o, M, chemin, pile, propre=True):
        forme = o.Shape
        if forme.isNull() or not forme.Faces:
            return
        if '_avant' in o.Label or o.Label.endswith('avant'):
            sautes.append(('doublon_avant', '/'.join(chemin)))
            return
        nf = len(forme.Faces)
        cols, src = vo_couleurs(o, nf)
        fich = o.Document.FileName
        if (cols is None or src == 'aucune_vue') and fich in couleurs_fichier:
            c = couleurs_fichier[fich]
            cols, src = [(c[0], c[1], c[2], 1.0)], 'couleurs.json'
        if cols is None:
            cols, src = [(0.7, 0.7, 0.7, 1.0)], 'defaut'
        surch = couleurs_liens(pile, nf)
        if any(s is not None for s in surch):
            base = cols if len(cols) == nf else cols * nf
            cols = [s if s is not None else base[i] for i, s in enumerate(surch)]
            src += '+lien'
            if len(set(cols)) == 1:
                cols = [cols[0]]
        Mloc = M.multiply(forme.Placement.toMatrix()) if propre else M
        cle_dbl = ('%s#%s' % (o.Document.Name, o.Name),) + tuple(round(Mloc.A[i], 3) for i in range(16))
        if cle_dbl in deja_vus:
            sautes.append(('doublon_meme_place', '/'.join(chemin + [o.Label])))
            return
        deja_vus.add(cle_dbl)
        cle = '%s#%s' % (o.Document.Name, o.Name)
        sig = cle + '|' + ('%d' % hash(tuple(cols)))
        if sig not in infos_feuilles:
            infos_feuilles[sig] = dict(cle=cle, label=o.Label, doc=o.Document.Name, fichier=fich,
                                       couleurs=[list(map(float, c)) for c in cols], source_couleur=src,
                                       nfaces=nf, type=o.TypeId)
        bb = forme.BoundBox
        instances.append(dict(chemin=chemin, feuille=sig, cle_geo=cle,
                              matrice=[Mloc.A[i] for i in range(16)],
                              diag_mm=bb.DiagonalLength))

    def parcourt(o, M, chemin, pile, profondeur=0):
        if profondeur > 30:
            return
        t = o.TypeId
        if any(t.startswith(s) for s in SAUTE):
            return
        if t == 'App::Link' or (hasattr(o, 'LinkedObject') and t.startswith('App::Link')):
            cible = o.LinkedObject
            if cible is None:
                return
            ec = getattr(o, 'ElementCount', 0) or 0
            vo = getattr(o, 'ViewObject', None)
            if ec:
                vis = list(getattr(o, 'VisibilityList', []) or [])
                for i, el in enumerate(o.ElementList):
                    if vis and i < len(vis) and not vis[i]:
                        continue
                    parcourt(el, M, chemin + [o.Label], pile + ([(vo, el.Name + '.')] if vo else []), profondeur + 1)
                return
            Ml = M.multiply(o.Placement.toMatrix())
            if getattr(o, 'LinkTransform', False):
                Ml = Ml.multiply(cible.Placement.toMatrix())
            pile2 = [(v, r + (cible.Name + '.' if False else '')) for v, r in pile]
            pile2 = [(v, r) for v, r in pile]  # le chemin relatif traverse le lien sans ajouter de nom
            pile2.append((vo, '')) if vo is not None else None
            parcourt_contenu(cible, Ml, chemin + [o.Label], pile2, profondeur + 1, lien=True)
            return
        parcourt_contenu(o, M, chemin, pile, profondeur, lien=False)

    def parcourt_contenu(o, M, chemin, pile, profondeur, lien):
        t = o.TypeId
        if any(t.startswith(s) for s in SAUTE):
            return
        if t == 'App::Link':
            return parcourt(o, M, chemin, pile, profondeur)
        if t in ('App::Part', 'Assembly::AssemblyObject') or (t == 'App::DocumentObjectGroup') or \
                t.startswith('App::DocumentObjectGroup'):
            Mi = M if (lien or t.startswith('App::DocumentObjectGroup')) else M.multiply(o.Placement.toMatrix())
            for k in o.Group:
                if not visible(k):
                    continue
                pile_k = [(v, r + k.Name + '.') for v, r in pile]
                parcourt(k, Mi, chemin + ([o.Label] if not lien else []), pile_k, profondeur + 1)
            return
        if hasattr(o, 'Shape'):
            # lien direct vers une pièce : le placement du lien REMPLACE celui de la pièce (LinkTransform faux)
            feuille(o, M, chemin + [o.Label], pile, propre=not lien)

    racines = [o for o in doc.Objects if not o.InList and not any(o.TypeId.startswith(s) for s in SAUTE)]
    P('racines', [(r.Label, r.TypeId) for r in racines])
    # la racine Assembly4 est l'App::Part sans parent ; on ignore sa propre visibilité (fichiers
    # enregistrés sans GUI : visibilité par défaut fausse sur la racine)
    for r in racines:
        if r.TypeId == 'App::Part' or r.TypeId == 'App::Link':
            parcourt(r, App.Matrix(), [], [], 0)
        elif visible(r) and (r.TypeId.startswith('App::DocumentObjectGroup') or hasattr(r, 'Shape')):
            parcourt(r, App.Matrix(), [], [], 0)       # groupes / pièces visibles posés à la racine
    P('instances', len(instances), 'feuilles uniques', len(infos_feuilles), 'en %.1f s' % (time.time() - t0))

    # ------------------------------------------------------------------ maillage des feuilles uniques
    obj_par_cle = {}
    for d in App.listDocuments().values():
        for o in d.Objects:
            obj_par_cle['%s#%s' % (d.Name, o.Name)] = o
    tableaux = {}
    stats = {}
    geo_faits = {}
    fil_par_cle = {}
    for sig, inf in infos_feuilles.items():
        cle = inf['cle']
        o = obj_par_cle[cle]
        if cle not in geo_faits:
            forme = o.Shape
            diag = forme.BoundBox.DiagonalLength
            tol = min(TOL_FIN_MAX, max(TOL_FIN_MIN, diag * TOL_REL))
            ang = ANG
            # fil / gaine (long et fin) : rayon équivalent r = 2 V / A ; la tolérance suit le rayon,
            # sinon un fil de 1 mm balayé sur 500 mm donne 80 000 triangles
            fil = False
            try:
                if forme.Solids and diag > 30:
                    r_eq = 2.0 * forme.Volume / max(forme.Area, 1e-9)
                    # allongement : longueur équivalente A / (2 pi r) rapportée à la diagonale ; ~1-3 pour un
                    # fil, >> 6 pour une coque mince (qui doit garder la tessellation fine)
                    allong = forme.Area / (2 * math.pi * r_eq * diag)
                    if r_eq < 2.5 and allong < 6:
                        fil = True
                        tol = min(0.3, max(0.06, 0.3 * r_eq))
                        ang = FIL_ANG
            except Exception:
                pass
            inf['fil'] = fil
            t1 = time.time()
            m = maille(forme, tol, ang)
            mg = None
            if TOL_GROSSIER > 0:
                tolg = max(TOL_GROSSIER, diag * 0.006)
                mg = maille(forme, tolg, 0.6)
            geo_faits[cle] = (m, mg, tol)
            fil_par_cle[cle] = fil
            P('  maillé %-45s %7d tri  tol %.3f %s %.1f s' % (inf['label'][:45], 0 if m is None else len(m[2]), tol,
                                                               'fil' if fil else '   ', time.time() - t1))
        m, mg, tol = geo_faits[cle]
        inf['tol_mm'] = tol
        inf['fil'] = fil_par_cle.get(cle, False) if 'fil' not in inf else inf['fil']
        if m is None:
            inf['vide'] = True
            continue
        idx = len(tableaux) // 8
        k = 'g%d' % idx
        inf['tableau'] = k
        tableaux[k + '_P'], tableaux[k + '_N'], tableaux[k + '_T'], tableaux[k + '_F'] = m
        if mg is not None:
            tableaux[k + '_Pg'], tableaux[k + '_Ng'], tableaux[k + '_Tg'], tableaux[k + '_Fg'] = mg
        else:
            tableaux[k + '_Pg'] = tableaux[k + '_Ng'] = tableaux[k + '_Tg'] = tableaux[k + '_Fg'] = np.zeros(0)

    np.savez_compressed(SORTIE + '.npz', **tableaux)

    # ------------------------------------------------------------------ contrôle : boîte globale par FreeCAD
    bb_ref = None
    try:
        for r in racines:
            if r.TypeId in ('App::Part', 'App::Link'):
                s = Part.getShape(r, '', needSubElement=False)
                bb_ref = s.BoundBox
                break
    except Exception as e:
        P('contrôle boîte', e)
    res = dict(document=DOC, instances=instances, feuilles=infos_feuilles, sautes=sautes,
               boite_freecad_mm=None if bb_ref is None else [bb_ref.XMin, bb_ref.YMin, bb_ref.ZMin,
                                                              bb_ref.XMax, bb_ref.YMax, bb_ref.ZMax],
               parametres=dict(tol_max=TOL_FIN_MAX, tol_min=TOL_FIN_MIN, tol_rel=TOL_REL, ang=ANG,
                               tol_grossier=TOL_GROSSIER))
    json.dump(res, open(SORTIE + '.json', 'w'), ensure_ascii=False, indent=1)
    P('terminé en %.1f s' % (time.time() - t0))
except Exception:
    P('ERREUR\n' + traceback.format_exc())
LOG.close()
os._exit(0)
