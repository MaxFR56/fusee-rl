# -*- coding: utf-8 -*-
"""
export_fusee.py — fusée TVC : fusee.glb (viewer CAO détaillé) + fusee_hero.glb (animation temps réel).

CHAÎNE COMPLÈTE (à relancer dans cet ordre). Variables d'environnement :
  FUSEE_TVC_CAD  copie de travail du dossier cad/ du projet CAO de la fusée (dépôt FreeCAD séparé, non publié) ;
  CAO_TRAVAIL    dossier de travail (sorties de l'extraction, GLB bruts) ;
  FC_BIN         exécutable FreeCAD 1.1 avec interface graphique.

 1. Copie de travail des sources (le projet CAO n'est jamais modifié) :
      rsync -a <projet CAO>/cad/ "$FUSEE_TVC_CAD/"
 2. Extraction FreeCAD (GUI sur plate-forme Qt « vnc », ~5 min) :
      cd "$CAO_TRAVAIL" && \
      FC_DOC="$FUSEE_TVC_CAD/assemblages/Fusée câblée.FCStd" \
      FC_SORTIE="$CAO_TRAVAIL/fusee" \
      FC_COULEURS="$FUSEE_TVC_CAD/couleurs.json" \
      QT_QPA_PLATFORM=vnc:size=640x480:port=5977 \
      "$FC_BIN" cao/outils/extraire_fcstd.py
 3. GLB bruts + manifeste (python3 + numpy, quelques secondes) :
      python3 cao/outils/export_fusee.py
    -> $CAO_TRAVAIL/fusee_brut.glb, fusee_hero_brut.glb
    -> cao/glb/modeles.json (entrées « fusee » et « fusee_hero »)
 4. Compression meshopt (node + npm « gltfpack ») : voir compresser.sh
      gltfpack -i fusee_brut.glb -o fusee.glb -cc -ce ext -kn -vn 10
      gltfpack -i fusee_hero_brut.glb -o fusee_hero.glb -cc -ce ext -kn -vn 10 -si 0.5 -se 0.0005
 5. Aperçus : rendre.sh + apercu.html (three.js 0.187 + Chromium sans écran).
 6. python3 cao/outils/finaliser_manifeste.py  (poids, triangles, contrôles)

Repère GLB : mètres, +Y = axe de la fusée (nez vers +Y), origine = centre du cardan (les deux axes du
cardan se coupent en ce point, z = 0 du repère TVC de la CAO). FreeCAD (x, y, z) -> glTF (x, z, -y).
"""
import os, sys, json, re, zipfile, math
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glb_commun import *

TRAVAIL = os.environ.get('CAO_TRAVAIL', 'travail')           # dossier de travail (sorties de l'extraction, GLB bruts)
CAD = os.environ.get('FUSEE_TVC_CAD', 'fusee-tvc-cad')       # copie du dossier cad/ du projet CAO de la fusée
SITE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'glb')
PIVOT_MM = (0.0, 0.0, 0.0)          # centre du cardan dans le repère de « Fusée câblée »
CDG_MM = None                        # lu dans masse_fusee.json

d, z = charger(os.path.join(TRAVAIL, 'fusee'))
F = d['feuilles']
couleurs_projet = json.load(open(os.path.join(CAD, 'couleurs.json')))
# clés de couleurs.json : chemins de fichiers dont on ne garde que la partie relative à cad/
couleurs_rel = {k.split('/cad/', 1)[-1]: v for k, v in couleurs_projet.items()}
cablage = json.load(open(os.path.join(CAD, 'cablage', 'cablage.json')))
masse = json.load(open(os.path.join(CAD, 'assemblages', 'masse_fusee.json')))
CDG_MM = masse['cdg_mm']
coul_fils = {f['nom']: f.get('couleur') for f in cablage['fils']}

# ------------------------------------------------------------------------------ couleurs
GRIS_DEFAUT = [(0.68, 0.71, 0.74), (0.8, 0.8, 0.8), (0.45, 0.47, 0.5)]
MOTS = [('rouge', (0.85, 0.08, 0.06)), ('noir', (0.07, 0.07, 0.07)), ('blanc', (0.93, 0.93, 0.93)),
        ('jaune', (0.98, 0.82, 0.10)), ('orange', (1.0, 0.45, 0.0)), ('vert', (0.10, 0.65, 0.20)),
        ('bleu', (0.10, 0.30, 0.85)), ('violet', (0.55, 0.15, 0.75)), ('marron', (0.45, 0.25, 0.10)),
        ('gris', (0.55, 0.55, 0.57))]
SIGNAL = {'GND': 'noir', 'V+': 'rouge', '5V': 'rouge', '3V': 'rouge', 'VIN': 'rouge', 'DATA': 'jaune',
          'TX': 'vert', 'RX': 'blanc', 'SCL': 'jaune', 'SDA': 'bleu', 'CS': 'orange', 'MIS': 'violet',
          'MOS': 'blanc', 'CLK': 'jaune', 'CMD': 'vert', 'D0': 'bleu'}


def est_gris(c):
    return any(abs(c[0] - g[0]) < 0.02 and abs(c[1] - g[1]) < 0.02 and abs(c[2] - g[2]) < 0.02 for g in GRIS_DEFAUT)


def couleur_mot(txt):
    t = txt.lower()
    for m, c in MOTS:
        if re.search(r'\b' + m, t):
            return c
    return None


def couleurs_feuille(inf):
    """liste de rgba (1 ou par face) : couleurs réelles FreeCAD, palette du projet, ou règles câblage"""
    cols = [tuple(c) for c in inf['couleurs']]
    rel = inf['fichier'].split(os.path.basename(os.path.normpath(CAD)) + '/')[-1]
    lab = inf['label']
    if len(cols) > 1 and not all(est_gris(c) for c in cols):
        return cols, 'freecad_par_face'
    if rel in couleurs_rel:
        c = couleurs_rel[rel]
        return [(c[0], c[1], c[2], 1.0)], 'couleurs.json'
    if not est_gris(cols[0]):
        return [cols[0]], 'freecad'
    # --- règles (documents enregistrés sans GUI : câblage, coaxiaux, connecteurs)
    L = lab.lower()
    if 'contact' in L or 'broche' in L or 'douille' in L or 'patte condensateur' in L:
        return [(0.86, 0.66, 0.24, 1.0)], 'regle_contact'
    if 'xt60' in L or 'mr30' in L:
        return [(0.98, 0.80, 0.08, 1.0)], 'regle_connecteur_puissance'
    if 'coax' in L:
        return [((0.86, 0.66, 0.24, 1.0) if 'fiche' in L else (0.12, 0.12, 0.13, 1.0))], 'regle_coax'
    if L.startswith('gaine') or 'gainé' in L and 'câble' in L and lab not in coul_fils:
        return [(0.08, 0.08, 0.09, 1.0)], 'regle_gaine'
    if lab in coul_fils and coul_fils[lab]:
        c = couleur_mot(coul_fils[lab])
        if c:
            return [c + (1.0,)], 'cablage.json'
    c = couleur_mot(lab)
    if c:
        return [c + (1.0,)], 'regle_mot'
    for s, mot in SIGNAL.items():
        if re.search(r'(^|\s)' + re.escape(s) + r'(\s|$)', lab):
            return [dict(MOTS)[mot] + (1.0,)], 'regle_signal'
    if 'jst' in L or 'molex' in L or 'fiche' in L or 'rilsan' in L or 'barrette' in L or 'gaine' in L \
            or 'diviseur' in L or 'résistance' in L or 'mosfet' in L or 'radiomaster' in L:
        return [(0.10, 0.10, 0.11, 1.0)], 'regle_noir'
    return [cols[0]], 'gris_par_defaut'


# ------------------------------------------------------------------------------ classement des pièces
NOMS_FR = {
    'Bâti_TVC': 'Bâti du cardan (TVC)', 'Cadre_de_cardan': 'Cadre de cardan (anneau extérieur)',
    'Demi_moyeu_haut': 'Demi-moyeu haut (bloc moteur)', 'Demi_moyeu_bas': 'Demi-moyeu bas (bloc moteur)',
    'Moteur_EMAX_ECO_II_2207': 'Moteur EMAX ECO II 2207 1900 KV', 'Hélice_Gemfan_51466_CW': 'Hélice Gemfan 51466 (CW)',
    'Hélice_Gemfan_51466_CCW': 'Hélice Gemfan 51466 (CCW)', 'Servo_Feetech_STS3032_C001': 'Servo Feetech STS3032',
    'Palonnier_Feetech_25T_C001': 'Palonnier Feetech 25T', 'Bras_de_servo': 'Bras de servo imprimé',
    'Bride_servo': 'Bride de servo', 'Roulement_684ZZ': 'Roulement 684ZZ', 'Embout_à_rotule_M2': 'Embout à rotule M2',
    'Tige_filetée_M2_L22': 'Biellette (tige filetée M2 L22)', 'Tige_filetée_M2_L23': 'Biellette (tige filetée M2 L23)',
    'Jupe_basse': 'Jupe basse', 'Tube_batterie': 'Tube batterie', 'Tube_électronique': 'Tube électronique',
    'Châssis_électronique': 'Châssis électronique', 'Nez': 'Nez', 'Aileron': 'Aileron',
    'Cage_d_admission': "Cage d'admission d'air", 'Cône_d_entrée': "Cône d'entrée d'air",
    'Porte_trappe_batterie': 'Porte de trappe batterie', 'Nacelle_ICM': 'Nacelle IMU ICM-42688-P',
    'Traîneau_baie_vidéo': 'Traîneau de la baie vidéo', 'Bride_VTX': 'Bride VTX', 'Bride_GPS': 'Bride GPS',
    'Patte_retenue_traîneau': 'Patte de retenue du traîneau', 'Bouchon_camera': 'Bouchon caméra',
    'Pack_Tattu_R_Line_V4_1300_6S': 'Batterie LiPo 6S Tattu R-Line V4 1300 mAh',
    'ESP32_S3_Waveshare_DEV_KIT_N8R8': 'ESP32-S3 Waveshare DEV-KIT N8R8 (contrôleur de vol)',
    'ESC_T_Motor_F55A_Pro_II': 'ESC T-Motor F55A Pro II', 'BEC_Matek_PM12S_4A': 'BEC Matek PM12S-4A',
    'Adaptateur_bus_servo_Waveshare': 'Adaptateur bus servo Waveshare', 'IMU_GY_BNO085': 'IMU BNO085',
    'IMU_ICM_42688_P_AG01': 'IMU ICM-42688-P', 'Baromètre_BMP390_Waveshare': 'Baromètre BMP390',
    'Capteur_MTF_01_MicoAir': 'Capteur de hauteur MTF-01 (flux optique + lidar)', 'GPS_Foxeer_M10Q_180': 'GPS Foxeer M10Q',
    'Camera_Caddx_Baby_Ratel_2': 'Caméra FPV Caddx Baby Ratel 2', 'VTX_Rush_Tank_Tiny': 'Émetteur vidéo Rush Tank Tiny',
    'RadioMaster_RP4TD': 'Récepteur ELRS RadioMaster RP4TD', 'Antenne_T_ELRS_RP4TD': 'Antenne ELRS',
    'Antenne_Foxeer_Lollipop_4': 'Antenne vidéo Foxeer Lollipop 4', 'Pont_UART_SC16IS752_CJMCU_752': 'Pont UART SC16IS752',
    'Carte_microSD_Adafruit_4682': 'Lecteur microSD Adafruit', 'Buzzer_VIFLY_Finder_2': 'Buzzer de détresse VIFLY Finder 2',
    'Condensateur_ESC_35V_10x20': "Condensateur d'ESC 35 V", 'Silentbloc_M2_IMU': 'Silentbloc M2 (IMU)',
    'Adhésif_mousse_pont_UART': 'Adhésif mousse', 'Adhésif_mousse_récepteur': 'Adhésif mousse',
    'Coaxiaux_antennes': 'Câbles coaxiaux des antennes',
}
IMPRIME = ('Bâti_TVC', 'Cadre_de_cardan', 'Demi_moyeu', 'Bras_de_servo', 'Bride_servo', 'Jupe_basse', 'Tube_',
           'Châssis_électronique', 'Nez', 'Aileron', 'Cage_d_admission', 'Cône_d_entrée', 'Porte_trappe',
           'Nacelle_ICM', 'Traîneau', 'Bride_VTX', 'Bride_GPS', 'Patte_retenue', 'Bouchon_camera')
COQUE = ('Jupe_basse', 'Tube_batterie', 'Tube_électronique', 'Nez', 'Cage_d_admission', 'Cône_d_entrée',
         'Porte_trappe_batterie')
MOBILE_Y = ('Vis pivot plusY', 'Vis pivot moinsY', 'Rotule cardan Y', 'Vis rotule cardan y')
MOBILE_X = ('Cadre', 'Roulement plusY', 'Roulement moinsY', 'Insert pivot plusX', 'Insert pivot moinsX',
            'Vis pivot plusX', 'Vis pivot moinsX', 'Insert poteau', 'Rotule cardan X', 'Vis rotule cardan x')


def classe(inst):
    """-> (cle_piece, nom_lisible, groupe, parent_animable, style)"""
    ch = inst['chemin']
    inf = F[inst['feuille']]
    docn = inf['doc']
    lien = ch[-2] if len(ch) >= 2 else ch[-1]
    parent = 'fusee'
    if len(ch) > 3 and ch[2] == 'TVC':
        if ch[3] == 'Bloc moteur' or ch[3] in MOBILE_Y:
            parent = 'cardan_y'
        elif ch[3] in MOBILE_X:
            parent = 'cardan_x'
    sous = {'cardan_y': ' (bloc moteur)', 'cardan_x': ' (cadre de cardan)'}.get(parent, '')
    if ch[1] == 'Câblage':
        liaison = ch[2]
        return ('Cablage ' + liaison, 'Câblage — ' + re.sub(r'^Liaison \d+ ', '', liaison), 'câblage', parent, 'cable')
    if docn.startswith(('Vis_', 'Écrou_', 'Insert_', 'Tige_filetée')) and not docn.startswith('Tige'):
        typ = docn.replace('_', ' ').replace('Vis épaulée', 'Vis épaulée')
        typ = re.sub(r'Insert à chaud', 'Insert laiton à chaud', typ)
        zone = sous if parent != 'fusee' else (' (TVC)' if len(ch) > 2 and ch[2] == 'TVC' else ' (fuselage)')
        if docn == 'Écrou_ISO_7044_M5':
            return ('Ecrou helice ' + ('haut' if 'haut' in lien else 'bas'),
                    'Écrou d\'hélice M5 nylstop (' + ('haut' if 'haut' in lien else 'bas') + ')', 'propulsion', parent, 'vis')
        style = 'laiton' if docn.startswith('Insert') else 'vis'
        return (typ + zone, typ + zone, 'visserie', parent, style)
    nom = NOMS_FR.get(docn, inf['label'].replace('_', ' '))
    if docn in ('Servo_Feetech_STS3032_C001', 'Palonnier_Feetech_25T_C001', 'Bras_de_servo', 'Bride_servo'):
        axe = 'X' if lien.endswith('X') else 'Y'
        nom = nom + ' (cardan %s)' % axe
    elif docn in ('Moteur_EMAX_ECO_II_2207',):
        nom = nom + (' (haut)' if 'haut' in lien else ' (bas)')
    elif docn == 'Roulement_684ZZ':
        nom = nom + ' (pivot %s)' % lien.replace('Roulement ', '')
    elif docn == 'Embout_à_rotule_M2':
        nom = nom + ' (%s)' % lien.lower()
    elif docn == 'Aileron':
        nom = nom + ' %s°' % lien.split()[-1]
    elif docn.startswith('Adhésif'):
        nom = nom + ' (%s)' % lien.lower().replace('adhésif ', '')
    elif docn == 'Antenne_T_ELRS_RP4TD':
        nom = nom + ' ' + lien.split()[-1]
    elif docn == 'Silentbloc_M2_IMU':
        nom = nom + ' ' + lien.split()[-1]
    elif docn == 'Coaxiaux_antennes':
        return ('Coaxiaux antennes', nom, 'électronique', parent, 'elec')
    if docn.startswith(IMPRIME):
        groupe, style = ('coque' if docn.startswith(COQUE) else 'structure imprimée'), 'imprime'
    elif docn.startswith(('Moteur', 'Hélice')):
        groupe, style = 'propulsion', ('moteur' if docn.startswith('Moteur') else 'helice')
    elif docn.startswith(('Servo', 'Palonnier', 'Roulement', 'Embout', 'Tige')):
        groupe, style = 'actionneurs du cardan', ('metal' if docn.startswith(('Roulement', 'Tige')) else 'plastique')
    elif docn.startswith('Pack_Tattu'):
        groupe, style = 'batterie', 'plastique'
    else:
        groupe, style = 'électronique', 'elec'
    return (lien, nom, groupe, parent, style)


STYLES = {'imprime': (0.0, 0.6), 'vis': (0.0, 0.45), 'laiton': (1.0, 0.35), 'metal': (0.9, 0.3),
          'moteur': (0.6, 0.45), 'helice': (0.0, 0.5), 'plastique': (0.0, 0.55), 'elec': (0.0, 0.5),
          'cable': (0.0, 0.55)}


def fabrique_style(nom_style):
    def st(rgba):
        m, r = STYLES[nom_style]
        if nom_style in ('cable', 'elec') and abs(rgba[0] - 0.86) < 0.02 and abs(rgba[1] - 0.66) < 0.02:
            m, r = 1.0, 0.35            # contacts dorés
        return m, r, nom_style
    return st


# ------------------------------------------------------------------------------ construction
def construire(hero):
    C = Constructeur()
    pieces = {}            # cle -> dict
    ordre = []
    for inst in d['instances']:
        inf = F[inst['feuille']]
        if inf.get('vide'):
            continue
        cle, nom, groupe, parent, style = classe(inst)
        if hero:
            docn = inf['doc']
            garde = docn.startswith(COQUE + ('Aileron', 'Bâti_TVC', 'Cadre_de_cardan', 'Demi_moyeu', 'Moteur',
                                             'Hélice', 'Écrou_ISO_7044'))
            if not garde:
                continue
        if cle not in pieces:
            pieces[cle] = dict(nom=nom, groupe=groupe, parent=parent, style=style, inst=[])
            ordre.append(cle)
        pieces[cle]['inst'].append(inst)

    # nœuds animables : globaux (repère GLB) ; tous à rotation nulle, origine au centre du cardan
    G_anim = {'fusee': np.eye(4), 'cardan_mobile': np.eye(4), 'cardan_x': np.eye(4), 'cardan_y': np.eye(4)}
    enfants = {k: [] for k in G_anim}
    manifeste = []
    noms_pris = set(['fusee', 'cardan_mobile', 'cardan_x', 'cardan_y', 'helice_haut', 'helice_bas'])
    pts_tous = []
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
        parent = p['parent']
        Gp = G_anim[parent]
        # hélices (hero et détaillé) : nœud helice_haut / helice_bas à l'origine sur l'axe de l'hélice
        helice = None
        if p['nom'].startswith('Hélice'):
            helice = 'helice_haut' if p['inst'][0]['chemin'][-2].find('haut') >= 0 else 'helice_bas'
        noeuds_mesh, pts_piece, couls = [], [], []
        for k, inst in enumerate(p['inst']):
            inf = F[inst['feuille']]
            t = inf['tableau']
            suf = ''          # hero : maillage fin, allégé ensuite par gltfpack (-si / -se, voir compresser.sh)
            Pm, N, T, Fa = z[t + '_P' + suf], z[t + '_N' + suf], z[t + '_T' + suf], z[t + '_F' + suf]
            if len(T) == 0:
                Pm, N, T, Fa = z[t + '_P'], z[t + '_N'], z[t + '_T'], z[t + '_F']
            cols, src = couleurs_feuille(inf)
            inf['couleur_finale'] = [list(c) for c in cols]; inf['source_finale'] = src
            couls.append(cols[0])
            mi = C.mesh(inst['feuille'] + suf, nom_noeud(inf['label']), Pm, N, T, Fa, cols, st)
            G = global_gltf(matrice_fc(inst), PIVOT_MM)
            if np.linalg.det(G[:3, :3]) < 0:
                print('ATTENTION miroir', cle)
            w = sommets_monde(G, Pm[::max(1, len(Pm) // 400)])
            pts_piece.append(w)
            tri_scene += len(T)
            noeuds_mesh.append((G, mi, inf))
        pts_piece = np.vstack(pts_piece)
        pts_tous.append(pts_piece)
        if helice:
            Gh = np.eye(4); Gh[:3, 3] = noeuds_mesh[0][0][:3, 3]           # sur l'axe, rotation nulle
            G_anim[helice] = Gh; enfants[helice] = []
        if len(noeuds_mesh) == 1:
            G, mi, inf = noeuds_mesh[0]
            if helice:
                idx = C.noeud(nn, local=np.linalg.inv(G_anim[helice]) @ G, mesh=mi)
                enfants[helice].append(idx)
            else:
                idx = C.noeud(nn, local=np.linalg.inv(Gp) @ G, mesh=mi)
                enfants[parent].append(idx)
        else:
            kids = []
            for k, (G, mi, inf) in enumerate(noeuds_mesh):
                kids.append(C.noeud(unique('%s_%d' % (nn, k + 1)), local=np.linalg.inv(Gp) @ G, mesh=mi))
            idx = C.noeud(nn, enfants=kids)
            enfants[parent].append(idx)
        bmin, bmax = boite_points(pts_piece)
        c0 = couls[0]
        manifeste.append(dict(nom_noeud=nn, nom_lisible_fr=p['nom'], groupe=p['groupe'],
                              couleur='#%02x%02x%02x' % tuple(int(round(255 * x)) for x in c0[:3]),
                              instances=len(noeuds_mesh), parent=helice or parent,
                              centre=[round((a + b) / 2, 4) for a, b in zip(bmin, bmax)],
                              boite_min=[round(x, 4) for x in bmin], boite_max=[round(x, 4) for x in bmax]))
    # écrous d'hélice : rattachés au nœud de leur hélice
    for m in manifeste:
        if m['nom_noeud'].startswith('Ecrou_helice'):
            h = 'helice_haut' if 'haut' in m['nom_noeud'] else 'helice_bas'
            if h in G_anim:
                i = next(i for i, n in enumerate(C.noeuds) if n['name'] == m['nom_noeud'])
                par = m['parent']
                enfants[par].remove(i)
                Gi = np.linalg.inv(G_anim[h]) @ G_anim[par] @ np.array(C.noeuds[i].get('matrix', np.eye(4).T.ravel().tolist())).reshape(4, 4).T
                C.noeuds[i]['matrix'] = [float(x) for x in Gi.T.ravel()]
                enfants[h].append(i)
                m['parent'] = h

    # hiérarchie : fusee > cardan_mobile > cardan_x > cardan_y > helice_haut / helice_bas
    def nd(nom, G, kids):
        return C.noeud(nom, local=G, enfants=kids)
    kids_y = list(enfants['cardan_y'])
    for h in ('helice_haut', 'helice_bas'):
        if h in G_anim:
            kids_y.append(nd(h, G_anim[h], enfants[h]))
    iy = nd('cardan_y', np.eye(4), kids_y)
    ix = nd('cardan_x', np.eye(4), enfants['cardan_x'] + [iy])
    im = nd('cardan_mobile', np.eye(4), [ix])
    racine = nd('fusee', np.eye(4), enfants['fusee'] + [im])

    pts = np.vstack(pts_tous)
    bmin, bmax = boite_points(pts)
    eclate(manifeste, bmin, bmax)
    return C, racine, manifeste, (bmin, bmax), tri_scene


def eclate(manifeste, bmin, bmax):
    """vue éclatée : étalement axial (Y) autour du cardan + coque écartée de côté (+X),
    ailerons / visserie / électronique écartés radialement"""
    for m in manifeste:
        c = np.array(m['centre'])
        g = m['groupe']
        v = np.array([0.0, 0.45 * c[1], 0.0])                      # étalement axial
        rad = np.array([c[0], 0.0, c[2]])
        r = np.linalg.norm(rad)
        u = rad / r if r > 0.004 else np.array([1.0, 0.0, 0.0])
        if g == 'coque':
            v += np.array([0.22, 0.0, 0.0])
        elif m['nom_lisible_fr'].startswith('Aileron'):
            v += 0.16 * u
        elif g == 'visserie':
            v += 0.05 * u
        elif g in ('électronique', 'batterie', 'câblage'):
            v += 0.06 * u
        elif m['parent'] in ('cardan_x',):
            v += 0.03 * u
        dist = float(np.linalg.norm(v))
        m['eclate'] = dict(direction=[round(float(x) / dist, 4) for x in v] if dist > 0 else [0, 1, 0],
                           distance_m=round(dist, 4))


def pivots():
    return dict(
        cardan_mobile=dict(noeud='cardan_mobile', origine=[0, 0, 0],
                           note="groupe de tout ce qui bouge avec le cardan ; tourner autour de X et Z oriente la poussée"),
        cardan_x=dict(noeud='cardan_x', origine=[0, 0, 0], axe=[1, 0, 0],
                      note="étage EXTÉRIEUR (cadre de cardan) : rotation autour de X glTF (= X FreeCAD, servo X), "
                           "débattement visé ±15°"),
        cardan_y=dict(noeud='cardan_y', origine=[0, 0, 0], axe=[0, 0, -1],
                      note="étage INTÉRIEUR (bloc moteur coaxial), imbriqué dans cardan_x : rotation autour de -Z glTF "
                           "(= +Y FreeCAD, servo Y), débattement visé ±15°"),
        helice_haut=dict(noeud='helice_haut', axe=[0, 1, 0],
                         note="hélice Gemfan 51466 CW : rotation autour de Y local, sens horaire vu de dessus (rotation.y < 0)"),
        helice_bas=dict(noeud='helice_bas', axe=[0, 1, 0],
                        note="hélice Gemfan 51466 CCW : rotation autour de Y local, sens anti-horaire vu de dessus (rotation.y > 0)"),
    )


if __name__ == '__main__':
    os.makedirs(SITE, exist_ok=True)
    cdg = [round(float(x), 4) for x in point_gltf(CDG_MM, PIVOT_MM)]
    for hero in (False, True):
        C, racine, man, (bmin, bmax), tri = construire(hero)
        nom = 'fusee_hero' if hero else 'fusee'
        brut = os.path.join(TRAVAIL, nom + '_brut.glb')
        C.ecrire(brut, [racine])
        n_inst = sum(m['instances'] for m in man)
        print('%s : %d pièces (nœuds listés), %d instances, %d triangles uniques, %d triangles affichés, '
              'boîte %s -> %s (m), %.1f Mo brut' % (nom, len(man), n_inst, C.triangles_uniques, tri,
                                                    [round(x, 3) for x in bmin], [round(x, 3) for x in bmax],
                                                    os.path.getsize(brut) / 1e6))
        entree = dict(fichier=nom + '.glb', unites='m', axe_haut='+Y', origine='centre du cardan (pivot de poussée)',
                      compression='meshopt', boite_min=[round(x, 4) for x in bmin], boite_max=[round(x, 4) for x in bmax],
                      hauteur_m=round(bmax[1] - bmin[1], 4), cdg=cdg,
                      cdg_note="masse_fusee.json : %.0f g, CdG %.0f mm au-dessus du cardan" % (
                          masse['masse_totale_g'], masse['cdg_au_dessus_du_cardan_mm']),
                      triangles=None, instances_exportees=n_inst,
                      hierarchie="fusee > cardan_mobile > cardan_x > cardan_y > {helice_haut, helice_bas}",
                      pivots=pivots(), pieces=man,
                      source='Fusée câblée.FCStd (projet CAO de la fusée, cad/assemblages), copie du ' + __import__('time').strftime('%Y-%m-%d'))
        if hero:
            entree['note'] = ("version allégée : coque, ailerons, nez, bâti, cardan, bloc moteur, moteurs et hélices ; "
                              "électronique, câblage, visserie et servos retirés (invisibles de l'extérieur)")
        maj_manifeste(nom, entree)
        json.dump(dict(feuilles={k: dict(label=v['label'], source=v.get('source_finale'), couleur=v.get('couleur_finale'))
                                 for k, v in F.items()}),
                  open(os.path.join(TRAVAIL, nom + '_couleurs_controle.json'), 'w'), ensure_ascii=False, indent=0)
