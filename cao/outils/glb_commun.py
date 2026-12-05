# -*- coding: utf-8 -*-
"""
glb_commun.py — construction d'un GLB (glTF 2.0 binaire) à partir de l'extraction FreeCAD
(extraire_fcstd.py : <nom>.json + <nom>.npz). Python 3 + numpy, sans FreeCAD.

- unités : MÈTRES ; repère glTF : +Y en haut. FreeCAD (Z en haut) -> glTF : (x, y, z) -> (x, z, -y).
- une géométrie FreeCAD unique = un mesh glTF partagé par toutes ses instances (nœuds).
- un primitive par couleur ; normales exactes de la CAO (lisses dans une face, vives entre faces).
- couleurs FreeCAD (sRGB) converties en linéaire pour baseColorFactor.
Le script de chaque modèle (export_fusee.py, export_pendule.py) fournit les règles : quelles pièces,
quel nom lisible, quel groupe, quelle hiérarchie animable, quel éclaté.
"""
import json, re, struct, unicodedata, math
import numpy as np

A3 = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float64)   # FreeCAD -> glTF


def nom_noeud(s):
    """nom sûr pour three.js (PropertyBinding.sanitizeNodeName) : ASCII, sans espace ni [ ] . : /"""
    s = unicodedata.normalize('NFKD', s).encode('ascii', 'ignore').decode()
    s = re.sub(r'[\s\-–]+', '_', s.strip())
    s = re.sub(r'[^A-Za-z0-9_]', '', s)
    s = re.sub(r'_+', '_', s).strip('_')
    return s or 'piece'


def srgb_vers_lineaire(c):
    c = float(c)
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def charger(prefixe):
    d = json.load(open(prefixe + '.json'))
    z = np.load(prefixe + '.npz')
    return d, z


def matrice_fc(inst):
    return np.array(inst['matrice'], dtype=np.float64).reshape(4, 4)   # FreeCAD Matrix.A : par lignes


# banc pendule : bâti modélisé tête en bas (gravité = +Z FreeCAD) -> haut glTF = -Z FreeCAD : (x, y, z) -> (x, -z, y)
A3_PENDULE = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)


def global_gltf(Mfc, pivot_mm, A=A3):
    """matrice 4x4 glTF (mètres) d'une instance ; maillage stocké en mètres dans le repère local FreeCAD"""
    G = np.eye(4)
    G[:3, :3] = A @ Mfc[:3, :3]
    G[:3, 3] = A @ (Mfc[:3, 3] - np.asarray(pivot_mm)) * 0.001
    return G


def point_gltf(p_mm, pivot_mm, A=A3):
    return (A @ (np.asarray(p_mm, dtype=np.float64) - np.asarray(pivot_mm))) * 0.001


def direction_gltf(v, A=A3):
    return A @ np.asarray(v, dtype=np.float64)


class Constructeur:
    """accumule matériaux, meshes, nœuds puis écrit le GLB"""

    def __init__(self):
        self.bin = bytearray()
        self.vues, self.accesseurs, self.meshes, self.materiaux, self.noeuds = [], [], [], [], []
        self.cle_mat, self.cle_mesh = {}, {}
        self.triangles_uniques = 0

    # ---------------------------------------------------------------- binaire
    def _vue(self, data, cible):
        while len(self.bin) % 4:
            self.bin.append(0)
        off = len(self.bin)
        self.bin += data
        v = dict(buffer=0, byteOffset=off, byteLength=len(data))
        if cible:
            v['target'] = cible
        self.vues.append(v)
        return len(self.vues) - 1

    def _acc(self, arr, type_, comp, cible, minmax=False):
        vue = self._vue(arr.tobytes(), cible)
        a = dict(bufferView=vue, componentType=comp, count=int(arr.shape[0]), type=type_)
        if minmax:
            a['min'] = [float(x) for x in arr.min(axis=0)]
            a['max'] = [float(x) for x in arr.max(axis=0)]
        self.accesseurs.append(a)
        return len(self.accesseurs) - 1

    # ---------------------------------------------------------------- matériaux
    def materiau(self, rgba, metal, rugosite, nom):
        cle = (tuple(round(float(c), 3) for c in rgba), round(metal, 2), round(rugosite, 2))
        if cle in self.cle_mat:
            return self.cle_mat[cle]
        bc = [srgb_vers_lineaire(rgba[0]), srgb_vers_lineaire(rgba[1]), srgb_vers_lineaire(rgba[2]), float(rgba[3])]
        m = dict(name=nom, pbrMetallicRoughness=dict(baseColorFactor=bc, metallicFactor=float(metal),
                                                     roughnessFactor=float(rugosite)))
        if rgba[3] < 0.999:
            m['alphaMode'] = 'BLEND'
            m['doubleSided'] = True
        self.materiaux.append(m)
        self.cle_mat[cle] = len(self.materiaux) - 1
        return self.cle_mat[cle]

    # ---------------------------------------------------------------- meshes
    def mesh(self, cle, nom, P_mm, N, T, F, couleurs, style):
        """P_mm (n,3) local mm ; N normales ; T (m,3) triangles ; F n° de face par triangle ;
        couleurs : 1 couleur ou une par face ; style(rgba) -> (metal, rugosite, nom_materiau)"""
        if cle in self.cle_mesh:
            return self.cle_mesh[cle]
        P = (np.asarray(P_mm, dtype=np.float64) * 0.001).astype(np.float32)
        N = np.asarray(N, dtype=np.float32)
        T = np.asarray(T, dtype=np.int64)
        F = np.asarray(F, dtype=np.int64)
        if len(couleurs) == 1:
            mat_tri = np.zeros(len(T), dtype=np.int64)
            pal = [tuple(couleurs[0])]
        else:
            pal = sorted(set(tuple(c) for c in couleurs))
            idx = {c: i for i, c in enumerate(pal)}
            fc = np.array([idx[tuple(couleurs[f])] if f < len(couleurs) else 0 for f in range(int(F.max()) + 1)])
            mat_tri = fc[F]
        prims = []
        for mi, rgba in enumerate(pal):
            sel = T[mat_tri == mi]
            if not len(sel):
                continue
            uniq, inv = np.unique(sel.ravel(), return_inverse=True)
            tri = inv.reshape(-1, 3)
            p, n = P[uniq], N[uniq]
            ip = self._acc(p, 'VEC3', 5126, 34962, minmax=True)
            inn = self._acc(n, 'VEC3', 5126, 34962)
            if len(uniq) < 65536:
                ii = self._acc(tri.astype(np.uint16).ravel(), 'SCALAR', 5123, 34963)
            else:
                ii = self._acc(tri.astype(np.uint32).ravel(), 'SCALAR', 5125, 34963)
            metal, rug, nm = style(rgba)
            prims.append(dict(attributes=dict(POSITION=ip, NORMAL=inn), indices=ii,
                              material=self.materiau(rgba, metal, rug, nm)))
            self.triangles_uniques += len(tri)
        self.meshes.append(dict(name=nom, primitives=prims))
        self.cle_mesh[cle] = len(self.meshes) - 1
        return self.cle_mesh[cle]

    # ---------------------------------------------------------------- nœuds
    def noeud(self, nom, local=None, mesh=None, enfants=None, extras=None):
        n = dict(name=nom)
        if local is not None and not np.allclose(local, np.eye(4), atol=1e-9):
            n['matrix'] = [float(x) for x in np.asarray(local).T.ravel()]   # glTF : par colonnes
        if mesh is not None:
            n['mesh'] = mesh
        if enfants:
            n['children'] = list(enfants)
        if extras:
            n['extras'] = extras
        self.noeuds.append(n)
        return len(self.noeuds) - 1

    def ecrire(self, chemin, racines, generateur='extraire_fcstd.py + glb_commun.py'):
        gltf = dict(asset=dict(version='2.0', generator=generateur), scene=0,
                    scenes=[dict(nodes=list(racines))], nodes=self.noeuds, meshes=self.meshes,
                    materials=self.materiaux, accessors=self.accesseurs, bufferViews=self.vues,
                    buffers=[dict(byteLength=len(self.bin))])
        js = json.dumps(gltf, separators=(',', ':'), ensure_ascii=False).encode('utf-8')
        while len(js) % 4:
            js += b' '
        while len(self.bin) % 4:
            self.bin.append(0)
        total = 12 + 8 + len(js) + 8 + len(self.bin)
        with open(chemin, 'wb') as f:
            f.write(struct.pack('<III', 0x46546C67, 2, total))
            f.write(struct.pack('<II', len(js), 0x4E4F534A)); f.write(js)
            f.write(struct.pack('<II', len(self.bin), 0x004E4942)); f.write(bytes(self.bin))


def boite_points(points):
    p = np.asarray(points)
    return [float(x) for x in p.min(axis=0)], [float(x) for x in p.max(axis=0)]


def sommets_monde(G, P_mm):
    P = np.asarray(P_mm, dtype=np.float64) * 0.001
    return (G[:3, :3] @ P.T).T + G[:3, 3]


def maj_manifeste(cle, entree, site=None):
    import os
    site = site or os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'glb')
    chemin = os.path.join(site, 'modeles.json')
    tout = json.load(open(chemin)) if os.path.exists(chemin) else {}
    tout.setdefault('_lisez_moi', "Manifeste des modèles 3D du site (générés par cao/outils/). Unités : mètres, "
                    "axe haut +Y. Compression meshopt (EXT_meshopt_compression + KHR_mesh_quantization) : "
                    "charger avec GLTFLoader.setMeshoptDecoder(MeshoptDecoder) "
                    "(three/examples/jsm/libs/meshopt_decoder.module.js). Les nœuds listés dans « pieces » "
                    "sont des ancêtres des maillages : remonter du maillage cliqué au premier nœud listé.")
    tout[cle] = entree
    json.dump(tout, open(chemin, 'w'), ensure_ascii=False, indent=1)
