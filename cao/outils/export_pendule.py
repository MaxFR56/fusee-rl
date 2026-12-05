# -*- coding: utf-8 -*-
"""
export_pendule.py — banc pendule inversé à poussée vectorielle : pendule.glb (viewer CAO détaillé).

CHAÎNE COMPLÈTE. Variables d'environnement : PENDULE_CAD (copie de travail du projet CAO du banc, non publié :
ASS0.FCStd et CAD/, AssFinale.FCStd liant ../ASS0.FCStd, d'où cette arborescence qui garde les chemins relatifs),
CAO_TRAVAIL (dossier de travail), FC_BIN (exécutable FreeCAD 1.1 avec interface graphique).

 1. Copie de travail des sources (le projet CAO n'est jamais modifié) :
      rsync -a <projet CAO du banc>/ASS0.FCStd <projet CAO du banc>/CAD "$PENDULE_CAD/"
 2. Extraction FreeCAD (~1 min) :
      cd "$CAO_TRAVAIL" && \
      FC_DOC="$PENDULE_CAD/CAD/AssFinale.FCStd" \
      FC_SORTIE="$CAO_TRAVAIL/pendule" FC_TOL_MIN=0.04 FC_TOL_REL=0.002 \
      QT_QPA_PLATFORM=vnc:size=640x480:port=5978 \
      "$FC_BIN" cao/outils/extraire_fcstd.py
 3. GLB brut + manifeste :  python3 cao/outils/export_pendule.py
 4. Compression meshopt + simplification bornée : voir compresser.sh
 5. Aperçu : rendre.sh / apercu.html (three.js + Chromium sans écran).

Repère GLB : mètres, +Y vers le haut (le bâti est modélisé tête en bas dans FreeCAD : gravité = +Z FreeCAD),
FreeCAD (x, y, z) -> glTF (x, -z, y). Origine : au sol, sous le centre du plateau de base.
Nœuds animables : pendule > bras (axe du codeur = X glTF) > tete (axe du servo = X glTF).
"""
import os, sys, json, re
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glb_commun import *

TRAVAIL = os.environ.get('CAO_TRAVAIL', 'travail')           # dossier de travail (sorties de l'extraction)
A = A3_PENDULE
d, z = charger(os.path.join(TRAVAIL, 'pendule'))
F = d['feuilles']

# axes relevés dans la CAO (repère FreeCAD, mm) — voir rapport
AXE_CODEUR_PT = np.array([-29.0, -26.5, -18.35])   # axe de l'arbre (Part004 « axe2 », paliers kP000 en x = 0 et -58)
AXE_CODEUR_DIR = np.array([1.0, 0.0, 0.0])
AXE_SERVO_PT = np.array([-27.45, -531.8, -222.5])  # arbre de sortie du servo (Servo_elec : axe local Z par (1,48 ; -1,07))
AXE_SERVO_DIR = np.array([1.0, 0.0, 0.0])
DIR_BRAS = np.array([0.0, -0.927, -0.375])         # direction du bras, du pivot vers la tête

TETE = {'Body', 'Cage_helice_P2d', 'Gemfan Hurricane v24', 'Helice_nut', 'Jonction', 'Visse_Moteur', 'TopbRAKCET',
        'Visse_Jonction', 'Visse_Jonction001', 'Visse_Jonction002', 'Visse_Jonction003'}
STATIQUE_DANS_BRAS = {'Palier', 'Palier003'}       # paliers à semelle : boulonnés sur le bâti
GROUPES_FILS_BRAS = ('Faisceau moteur', 'Alimentation ESC', 'Câble servo', 'Signal ESC', 'Bague collectrice - fils rotor')
SUPPORTS_BRAS = ('holder_cable', 'holder_alim', 'holder_servo', 'support_JST_servo', 'support_MT30')

NOMS_BRAS = {
    'Body': ('Moteur EMAX ECO II 2207', 'propulsion'), 'Cage_helice_P2d': ("Cage d'hélice imprimée", 'structure imprimée'),
    'Gemfan Hurricane v24': ('Hélice Gemfan Hurricane 51466', 'propulsion'),
    'Helice_nut': ("Écrou d'hélice M5", 'visserie'), 'Jonction': ('Jonction servo / moteur imprimée', 'structure imprimée'),
    'TopbRAKCET': ('Étrier supérieur du servo (pivot de tête)', 'tête orientable'),
    'Bottom_bracket': ('Étrier inférieur du servo', 'tête orientable'),
    'Servo_elec': ('Servo Feetech ST3025 (orientation de la tête)', 'tête orientable'),
    'bras': ('Bras du pendule', 'bras'), 'Part004': ('Axe du bras', 'bras'),
    'Palier': ('Palier à semelle', 'bâti'), 'Palier003': ('Palier à semelle', 'bâti'),
    'Entretoise001': ("Entretoise d'axe", 'bras'), 'Entretoise002': ("Entretoise d'axe", 'bras'),
    'Electronique': ('ESC F35A dans son boîtier', 'électronique'),
}


def type_visserie(label):
    m = re.match(r'(M\d+(?:x[\d.]+)?)-(Screw|Nut|Insert|ThreadedRod)', label)
    if m:
        dim, t = m.group(1), m.group(2)
        return {'Screw': 'Vis %s', 'Nut': 'Écrou %s', 'Insert': 'Insert laiton %s', 'ThreadedRod': 'Tige filetée %s'}[t] % dim
    if label.startswith('Vis_FHC'):
        return 'Vis FHC M4x12'
    if label.startswith('Ecrou_a_ser'):
        return 'Écrou à sertir M4'
    return None


def classe(inst):
    """-> (cle, nom_lisible, groupe, zone 'pendule'|'bras'|'tete', style)"""
    ch = inst['chemin']
    inf = F[inst['feuille']]
    lab = inf['label']
    c1 = ch[1] if len(ch) > 1 else ch[0]
    zone = 'pendule'
    if c1 == 'Assembly_bras':
        c2 = ch[2]
        zone = 'tete' if c2 in TETE else ('pendule' if c2 in STATIQUE_DANS_BRAS else 'bras')
        tv = type_visserie(lab)
        if tv:
            return (tv + ' ' + zone, tv + {'tete': ' (tête)', 'bras': ' (bras)', 'pendule': ' (paliers)'}[zone],
                    'visserie', zone, 'vis')
        nom, grp = NOMS_BRAS.get(c2, (c2, 'bras'))
        style = {'propulsion': 'moteur' if c2 == 'Body' else 'helice', 'visserie': 'vis'}.get(grp, 'plastique')
        if c2 in ('Part004',):
            style = 'metal'
        if c2.startswith('Palier'):
            style = 'metal'
        if c2 == 'Electronique':
            style = 'elec'
        return (c2, nom, grp, zone, style)
    if len(ch) >= 2 and ch[0] == 'ASSFINAL' and c1 == 'Cables':
        z_ = 'bras' if ch[2].startswith(SUPPORTS_BRAS) else 'pendule'
        if ch[2].startswith('support_MT30'):
            z_ = 'tete'
        return ('Supports de cables ' + z_, 'Supports de câbles imprimés' + {'bras': ' (bras)', 'tete': ' (tête)',
                                                                           'pendule': ' (bâti)'}[z_],
                'supports de câbles', z_, 'plastique')
    if c1 == 'Faisceau moteur - MT30 - ESC' and lab.startswith('MT30 mâle'):
        return ('MT30 male moteur', 'Connecteur MT30 mâle (fils moteur)', 'câblage', 'tete', 'elec')
    if any(c1.startswith(g) for g in GROUPES_FILS_BRAS):
        return (c1, 'Câblage — ' + c1, 'câblage', 'bras', 'cable')
    if c1.startswith(('Bague collectrice - côté stator', 'Codeur LPD3806 - câble', 'Câblage v2')):
        return (c1[:40], 'Câblage — ' + c1, 'câblage', 'pendule', 'cable')
    if c1.startswith('Boîtier d’alimentation'):
        return ('Boitier alimentation', "Boîtier d'alimentation secteur (12 V moteur + 5 V Raspberry Pi)",
                'alimentation', 'pendule', 'elec')
    if ch[0].startswith('Hacheur de freinage'):
        return ('Hacheur de freinage', 'Hacheur de freinage (XY-MOS + FZ0430 + résistance 2 Ω 50 W)',
                'électronique', 'pendule', 'elec')
    if ch[0].startswith('Connecteurs JST'):
        return ('Connecteurs JST', 'Connecteurs JST SM (bâti)', 'câblage', 'pendule', 'elec')
    tv = type_visserie(lab)
    if tv:
        return (tv + ' bati', tv + ' (bâti)', 'visserie', 'pendule', 'vis')
    if c1.startswith('Asso') or c1.startswith('Assembly_struct'):
        c2 = ch[2]
        if 'poids' in c2:
            return ('Lest 5 lb', 'Lest 5 lb (haltère)', 'bâti', 'pendule', 'metal')
        if c2.lower().startswith('plug'):
            return ('Bouchons de tube', 'Bouchons de tube imprimés', 'bâti', 'pendule', 'plastique')
        return ('Tubes du bati', 'Tubes du bâti', 'bâti', 'pendule', 'plastique')
    if c1 == 'Base002':
        return ('Plateau de base', 'Plateau de base (contreplaqué)', 'bâti', 'pendule', 'bois')
    if c1 == 'LPD3806-600BM-G5-24C005':
        return ('Codeur LPD3806', 'Codeur incrémental LPD3806 600 points (axe du bras)', 'électronique', 'pendule', 'elec')
    if c1 == 'Plaque_Codeur001':
        return ('Plaque codeur', 'Plaque support du codeur', 'bâti', 'pendule', 'plastique')
    if c1 == 'Spacer_encoderu001':
        return ('Entretoise codeur', 'Entretoise plate alu du codeur', 'bâti', 'pendule', 'metal')
    if c1 == 'SlipRing H1235-1205':
        return ('Bague collectrice', 'Bague collectrice H1235 (12 voies)', 'électronique', 'pendule', 'elec')
    if c1 == 'Collecteur_holder001':
        return ('Support collecteur', 'Support de la bague collectrice', 'bâti', 'pendule', 'plastique')
    if c1 == 'elec_mot':
        c2 = ch[2]
        if c2.startswith('Raspberry'):
            return ('Raspberry Pi Zero 2 W', 'Raspberry Pi Zero 2 W', 'électronique', 'pendule', 'elec')
        if c2.startswith('ESP32'):
            return ('ESP32 S3', 'ESP32-S3 Freenove (contrôleur)', 'électronique', 'pendule', 'elec')
        return ('Support electronique', 'Support imprimé Pi / ESP32', 'bâti', 'pendule', 'plastique')
    if c1.startswith('Support imprimé'):
        return ('Support adaptateur', "Support imprimé de l'adaptateur bus servo", 'bâti', 'pendule', 'plastique')
    return (c1[:40], c1, 'divers', 'pendule', 'plastique')


STYLES = {'vis': (0.0, 0.45), 'metal': (0.9, 0.3), 'moteur': (0.6, 0.45), 'helice': (0.0, 0.5),
          'plastique': (0.0, 0.6), 'elec': (0.0, 0.5), 'cable': (0.0, 0.55), 'bois': (0.0, 0.8)}


def fabrique_style(nom_style):
    def st(rgba):
        m, r = STYLES[nom_style]
        if abs(rgba[0] - 0.85) < 0.03 and abs(rgba[1] - 0.52) < 0.03 and abs(rgba[2] - 0.25) < 0.03:
            m, r = 1.0, 0.35            # âmes cuivre
        return m, r, nom_style
    return st


def couleurs_inst(inf, style):
    cols = [tuple(c) for c in inf['couleurs']]
    if style == 'bois':                 # plateau texturé dans FreeCAD (blanc x image) : teinte contreplaqué
        return [(0.80, 0.65, 0.45, 1.0)]
    return cols


def construire():
    C = Constructeur()
    pieces, ordre = {}, []
    for inst in d['instances']:
        inf = F[inst['feuille']]
        if inf.get('vide'):
            continue
        cle, nom, groupe, zone, style = classe(inst)
        if cle not in pieces:
            pieces[cle] = dict(nom=nom, groupe=groupe, zone=zone, style=style, inst=[])
            ordre.append(cle)
        pieces[cle]['inst'].append(inst)

    # origine : au sol (plus grand Z FreeCAD), sous le centre du plateau de base
    pts0 = []
    for inst in pieces['Plateau de base']['inst']:
        inf = F[inst['feuille']]
        G = global_gltf(matrice_fc(inst), (0, 0, 0), A)
        pts0.append(sommets_monde(G, z[inf['tableau'] + '_P']))
    pts_all = []
    for inst in d['instances']:
        inf = F[inst['feuille']]
        if inf.get('vide'):
            continue
        G = global_gltf(matrice_fc(inst), (0, 0, 0), A)
        P = z[inf['tableau'] + '_P']
        pts_all.append(sommets_monde(G, P[::max(1, len(P) // 200)]))
    pb = np.vstack(pts0)
    sol_y = np.vstack(pts_all)[:, 1].min()
    org_gltf = np.array([(pb[:, 0].min() + pb[:, 0].max()) / 2, sol_y, (pb[:, 2].min() + pb[:, 2].max()) / 2])
    PIVOT_MM = np.linalg.solve(A, org_gltf) * 1000.0     # même origine exprimée en mm FreeCAD

    p_bras = point_gltf(AXE_CODEUR_PT, PIVOT_MM, A)
    p_tete = point_gltf(AXE_SERVO_PT, PIVOT_MM, A)
    G_anim = {'pendule': np.eye(4), 'bras': np.eye(4), 'tete': np.eye(4)}
    G_anim['bras'][:3, 3] = p_bras
    G_anim['tete'][:3, 3] = p_tete
    enfants = {k: [] for k in G_anim}
    noms_pris = set(G_anim)
    manifeste, pts_tous = [], []
    tri_scene = 0

    def unique(n):
        b, k = n, 2
        while n in noms_pris:
            n = '%s_%d' % (b, k); k += 1
        noms_pris.add(n)
        return n

    for cle in ordre:
        p = pieces[cle]
        nn = unique(nom_noeud(cle))
        st = fabrique_style(p['style'])
        Gp = G_anim[p['zone']]
        nm, pts_piece, couls = [], [], []
        for inst in p['inst']:
            inf = F[inst['feuille']]
            t = inf['tableau']
            Pm, N, T, Fa = z[t + '_P'], z[t + '_N'], z[t + '_T'], z[t + '_F']
            cols = couleurs_inst(inf, p['style'])
            couls.append(cols[0])
            mi = C.mesh(inst['feuille'] + p['style'], nom_noeud(inf['label']), Pm, N, T, Fa, cols, st)
            G = global_gltf(matrice_fc(inst), PIVOT_MM, A)
            pts_piece.append(sommets_monde(G, Pm[::max(1, len(Pm) // 400)]))
            tri_scene += len(T)
            nm.append((G, mi))
        pts_piece = np.vstack(pts_piece)
        pts_tous.append(pts_piece)
        if len(nm) == 1:
            idx = C.noeud(nn, local=np.linalg.inv(Gp) @ nm[0][0], mesh=nm[0][1])
        else:
            kids = [C.noeud(unique('%s_%d' % (nn, k + 1)), local=np.linalg.inv(Gp) @ G, mesh=mi)
                    for k, (G, mi) in enumerate(nm)]
            idx = C.noeud(nn, enfants=kids)
        enfants[p['zone']].append(idx)
        bmin, bmax = boite_points(pts_piece)
        c0 = couls[0]
        manifeste.append(dict(nom_noeud=nn, nom_lisible_fr=p['nom'], groupe=p['groupe'],
                              couleur='#%02x%02x%02x' % tuple(int(round(255 * x)) for x in c0[:3]),
                              instances=len(nm), parent=p['zone'],
                              centre=[round((a + b) / 2, 4) for a, b in zip(bmin, bmax)],
                              boite_min=[round(x, 4) for x in bmin], boite_max=[round(x, 4) for x in bmax]))
    it = C.noeud('tete', local=np.linalg.inv(G_anim['bras']) @ G_anim['tete'], enfants=enfants['tete'])
    ib = C.noeud('bras', local=G_anim['bras'], enfants=enfants['bras'] + [it])
    racine = C.noeud('pendule', enfants=enfants['pendule'] + [ib])
    pts = np.vstack(pts_tous)
    bmin, bmax = boite_points(pts)
    # éclaté : écartement depuis le centre du bâti ; bras et tête poussés le long du bras
    c0 = (np.array(bmin) + np.array(bmax)) / 2
    dir_bras = direction_gltf(DIR_BRAS, A)
    for m in manifeste:
        c = np.array(m['centre'])
        v = 0.30 * (c - c0)
        v[1] *= 0.6
        if m['parent'] == 'bras':
            v += 0.10 * dir_bras
        elif m['parent'] == 'tete':
            v += 0.22 * dir_bras
        if m['groupe'] == 'visserie':
            v *= 1.3
        dist = float(np.linalg.norm(v))
        m['eclate'] = dict(direction=[round(float(x) / dist, 4) for x in v] if dist > 0 else [0, 1, 0],
                           distance_m=round(dist, 4))
    piv = dict(
        bras=dict(noeud='bras', origine=[round(float(x), 4) for x in p_bras], axe=[1, 0, 0],
                  note="axe de l'arbre du codeur LPD3806 (horizontal, X glTF = X FreeCAD). Au neutre (pose de la CAO) le "
                       "bras pointe vers direction_bras_neutre (vers -Z, relevé de 22°) ; rotation.x > 0 = le bras monte"),
        tete=dict(noeud='tete', origine=[round(float(x), 4) for x in p_tete], axe=[1, 0, 0],
                  note="axe de sortie du servo ST3025, parallèle à l'axe du codeur et coupant l'axe du bras : "
                       "la tête (jonction, étrier supérieur, moteur, cage, hélice) bascule dans le plan de "
                       "balancement ; au neutre l'axe de poussée est aligné sur le bras ; rotation.x > 0 = poussée "
                       "orientée vers le haut"),
    )
    return C, racine, manifeste, (bmin, bmax), tri_scene, piv, dir_bras


if __name__ == '__main__':
    C, racine, man, (bmin, bmax), tri, piv, dir_bras = construire()
    brut = os.path.join(TRAVAIL, 'pendule_brut.glb')
    C.ecrire(brut, [racine])
    n_inst = sum(m['instances'] for m in man)
    print('pendule : %d pièces (nœuds listés), %d instances, %d triangles uniques, %d affichés, boîte %s -> %s, '
          '%.1f Mo brut' % (len(man), n_inst, C.triangles_uniques, tri, [round(x, 3) for x in bmin],
                            [round(x, 3) for x in bmax], os.path.getsize(brut) / 1e6))
    print('pivots', json.dumps(piv, ensure_ascii=False)[:400])
    entree = dict(fichier='pendule.glb', unites='m', axe_haut='+Y', origine='au sol, sous le centre du plateau de base',
                  compression='meshopt', boite_min=[round(x, 4) for x in bmin], boite_max=[round(x, 4) for x in bmax],
                  hauteur_m=round(bmax[1] - bmin[1], 4), cdg=None, instances_exportees=n_inst, triangles=None,
                  direction_bras_neutre=[round(float(x), 4) for x in dir_bras],
                  hierarchie='pendule > bras > tete', pivots=piv, pieces=man,
                  source='AssFinale.FCStd (projet CAO du banc, CAD/), copie du ' + __import__('time').strftime('%Y-%m-%d'))
    maj_manifeste('pendule', entree)
