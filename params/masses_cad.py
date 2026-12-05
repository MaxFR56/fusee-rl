# -*- coding: utf-8 -*-
"""Masses, CdG et inerties de la fusée TVC depuis la CAO, matériau par pièce (reprise du script de masse du projet CAO).

Entrées (lecture seule) :
  - params/cad_extrait.json  : géométrie de chaque solide (extraire_cad.py, dans freecadcmd) ;
  - <projet CAO>/cad/cablage/{cablage.json, supports.json}, <projet CAO>/cablage_v2l/assemblage_cablee.json : câblage V2l
    (projet CAO : variable FUSEE_TVC_CAO).
Sortie : params/masses_cad.json (lu par construire_params.py -> fusee_params.json).

Repère fusée : Z = axe (vers le nez), origine = centre du cardan (intersection des deux axes de pivot), X/Y = axes des
pivots (cadre de cardan : pivote autour de X par rapport au bâti ; bloc moteur : autour de Y par rapport au cadre).
Unités internes : g, mm, g·mm² ; sorties SI (kg, m, kg·m²).

Usage : python3 params/masses_cad.py [--mc N]      (N tirages Monte-Carlo des incertitudes, défaut 4000)
"""
import json, math, os, sys
import numpy as np

ICI = os.path.dirname(os.path.abspath(__file__))
TVC = os.environ.get('FUSEE_TVC_CAO', os.path.join(ICI, '..', '..', 'fusee-tvc'))   # chemin vers le projet CAO (non publié)
RHO = {'petg': 1.27e-3, 'acier': 7.90e-3, 'laiton': 8.50e-3, 'alu': 2.70e-3, 'pc': 1.20e-3}   # g/mm³
# PC des hélices : Gemfan annonce du polycarbonate (1,20) ; avec 1,20 la 51466 du STEP pèse 3,9 g (fiche : 4,1-4,5 g selon revendeur)
# -> on garde le volume du STEP et on cale la masse sur 4,3 g (voir CATALOGUE).

# ---------------------------------------------------------------- impression FDM (PETG 1,27 g/cm³)
# Coques du fuselage (parois 1,2-4 mm) : imprimées en périmètres seuls (0,4 mm -> 3 à 10 périmètres) -> pleines.
# Facteur 0,98 : sous-extrusion / interstices entre cordons (densité apparente FDM 0,95-1,0 mesurée en essais de traction).
# Pièces massives (TVC, brides, bras, supports) : 4 périmètres + 5 couches pleines dessus/dessous (peau e = 1,6 mm) et
# remplissage gyroïde 40 % (30-50 %) au cœur. Volume de peau ≈ Aire × e (borné au volume) -> facteur par pièce :
#     f = k_FDM × [1 − (1 − ι) × max(0, V − A·e) / V]
# (justification : une paroi de 4 mm est pleine, un moyeu de 20 mm est ~55 % plein ; remplace le 0,70 forfaitaire).
FUSELAGE = ('Aileron', 'Jupe basse', "Cage d'admission", "Cône d'entrée", 'Tube batterie', 'Tube électronique',
            'Châssis électronique', 'Nez', 'Traîneau baie vidéo')
K_FDM, E_PEAU, INFILL = 0.98, 1.6, 0.40
INFILL_PLAGE = (0.30, 0.50)

# ---------------------------------------------------------------- masses catalogue (g) : (masse, incertitude relative, source)
CATALOGUE = {
    'Moteur EMAX ECO II 2207': (33.5, 0.02, 'fiche EMAX (sans fils ; fils de phase comptés dans le câblage)'),
    'Servo Feetech STS3032': (20.6, 0.03, 'fiche Feetech (20-20,6 g)'),
    'Pack Tattu R-Line V4 1300 6S': (190.0, 0.05, 'fiche Tattu 200 g (±10) dont ~10 g de fils/XT60/équilibrage tracés dans le câblage'),
    'Hélice Gemfan 51466': (4.3, 0.06, 'fiche Gemfan 51466 (4,1-4,5 g selon revendeur) ; inertie : forme du STEP'),
    'ESC Holybro Tekko32 F4 65A': (15.8, 0.05, 'fiche Holybro (variante Hobbywing XRotor 65A 4in1 Lite : ~16-18 g, dans la plage)'),
    'IMU GY-BNO085': (2.0, 0.15, 'estimation (carte 20x20)'),
    'Adaptateur bus servo Waveshare': (8.0, 0.25, 'à peser'),
    'ESP32-S3 Waveshare': (14.3, 0.10, 'fiche Waveshare'),
    'Baromètre BMP390': (1.5, 0.2, 'estimation'),
    'Silentbloc ESC': (0.1, 0.5, 'estimation'),
    'BEC Matek PM12S': (18.0, 0.10, 'fiche Matek'),
    'Capteur MTF-01': (4.5, 0.10, 'fiche MicoAir'),
    'GPS Foxeer M10Q': (7.5, 0.10, 'fiche Foxeer'),
    'Camera Caddx Baby Ratel 2': (3.0, 0.15, 'fiche Caddx'),
    'VTX Rush Tank Tiny': (1.4, 0.15, 'fiche Rush'),
    'Antenne Foxeer Micro Lollipop': (1.6, 0.15, 'fiche Foxeer'),
    'RadioMaster RP4TD': (5.0, 0.15, 'fiche RadioMaster (antennes à part)'),
    'Antenne T ELRS': (1.8, 0.2, 'estimation'),
    'Adhésif mousse': (0.1, 0.5, 'estimation'),
    'Pont UART': (2.0, 0.25, 'estimation'),
    'Buzzer VIFLY': (5.0, 0.15, 'fiche VIFLY'),
    'Condensateur 1000uF': (2.5, 0.2, 'estimation'),
    'Coaxiaux antennes': (1.5, 0.3, 'estimation'),
}
# matériaux homogènes (densité x volume CAO) : (préfixe du fichier, matériau, incertitude relative)
MATIERE = [('Insert à chaud', 'laiton', 0.05), ('Embout à rotule', 'alu', 0.10), ('Palonnier', 'alu', 0.05),
           ('Roulement', 'acier', 0.10), ('Vis', 'acier', 0.05), ('Tige filetée', 'acier', 0.05), ('Écrou', 'acier', 0.05)]

# ---------------------------------------------------------------- cardan : appartenance des pièces (vérifié sur la CAO)
CADRE = ('Cadre', 'Roulement plusY', 'Roulement moinsY', 'Vis pivot plusY', 'Vis pivot moinsY', 'Insert pivot plusX',
         'Insert pivot moinsX', 'Insert poteau', 'Rotule cardan X', 'Vis rotule cardan x')
BLOC_HORS_SOUS_ASM = ('Rotule cardan Y', 'Vis rotule cardan y')
TIGES = {'Tige Y': 'bloc', 'Tige X': 'cadre'}          # biellette : moitié avec la pièce entraînée, moitié avec le corps

# ---------------------------------------------------------------- rotor (partie tournante) d'un moteur 2207 : estimation
# Cloche alu + anneau de culasse acier + 14 aimants N52 + arbre Ø4. Ø ext 27,5 mm (fiche), aimants r 11,2-12,4 mm.
ROTOR = dict(masse_g=14.0, incert=0.2,
             parts=[('anneau culasse + aimants', 9.0, 10.9, 13.0),    # (nom, g, r_int mm, r_ext mm) anneau épais
                    ('flasque de cloche', 3.0, 2.0, 13.75),
                    ('arbre Ø4 + circlip', 2.0, 0.0, 2.0)],
             source='estimation : 2207 ~14 g tournants sur 33,5 g (stator ~19,5 g), géométrie fiche Ø27,5')


def huygens(I, m, d):
    d = np.asarray(d, float)
    return I + m * (np.dot(d, d) * np.eye(3) - np.outer(d, d))


class Item:
    __slots__ = ('nom', 'm', 'c', 'I', 'src', 'poste', 'rel', 'groupe')

    def __init__(s, nom, m, c, I, src, poste, rel, groupe='corps'):
        s.nom, s.m, s.c, s.I, s.src, s.poste, s.rel, s.groupe = nom, m, np.asarray(c, float), np.asarray(I, float), src, poste, rel, groupe


def solide_plein(sol, m):
    """Masse m répartie uniformément sur les solides -> (CdG, inertie au CdG)."""
    V = sum(s['V'] for s in sol)
    c = sum(np.array(s['c']) * s['V'] for s in sol) / V
    I = np.zeros((3, 3))
    for s in sol:
        ms = m * s['V'] / V
        I += huygens(np.array(s['I1']) * (m / V), ms, np.array(s['c']) - c)
    return c, I


def facteur_fdm(sol, infill=INFILL):
    V = sum(s['V'] for s in sol); A = sum(s['A'] for s in sol)
    coeur = max(0.0, V - A * E_PEAU)
    return K_FDM * (1.0 - (1.0 - infill) * coeur / V)


def classer(p):
    """-> (masse g, source, poste d'incertitude, incertitude relative, groupe cardan)."""
    ch = p['chemin']; b = os.path.basename(p['fichier'])[:-6]; lab = ch[-1]
    sol = p['solides']; V = sum(s['V'] for s in sol)
    groupe = 'corps'
    if len(ch) >= 2 and ch[0] == 'TVC' and ch[1] == 'Bloc moteur':
        groupe = 'bloc'
    elif ch[0] == 'TVC' and lab in BLOC_HORS_SOUS_ASM:
        groupe = 'bloc'
    elif ch[0] == 'TVC' and lab in CADRE:
        groupe = 'cadre'
    elif ch[0] == 'TVC' and lab in TIGES:
        groupe = 'tige:' + TIGES[lab]
    for k, (m, rel, src) in CATALOGUE.items():
        if b.startswith(k):
            poste = {'Moteur': 'moteurs', 'Servo': 'servos', 'Pack': 'batterie', 'Hélice': 'hélices'}.get(k.split()[0], 'électronique')
            return m, 'catalogue : ' + src, poste, rel, groupe
    if p['fichier'].startswith('cad/pieces/'):
        if b in FUSELAGE:
            return V * RHO['petg'] * K_FDM, 'PETG coque pleine x %.2f' % K_FDM, 'PETG coques', 0.07, groupe
        f = facteur_fdm(sol)
        f_lo, f_hi = facteur_fdm(sol, INFILL_PLAGE[0]), facteur_fdm(sol, INFILL_PLAGE[1])
        rel = max(0.03, (f_hi - f_lo) / 2 / f + 0.03)
        poste = 'PETG TVC' if ch[0] == 'TVC' else 'PETG pièces massives'
        return V * RHO['petg'] * f, 'PETG 4 périm. + %d %% -> x %.2f' % (INFILL * 100, f), poste, rel, groupe
    for pref, mat, rel in MATIERE:
        if b.startswith(pref):
            return V * RHO[mat], '%s (%.2f g/cm³)' % (mat, RHO[mat] * 1e3), 'visserie', rel, groupe
    return V * RHO['acier'], 'acier (défaut)', 'visserie', 0.10, groupe


def items_cad(extrait):
    out = []
    for p in extrait['pieces']:
        m, src, poste, rel, groupe = classer(p)
        c, I = solide_plein(p['solides'], m)
        nom = ' / '.join(p['chemin'])
        if groupe.startswith('tige:'):
            out.append(Item(nom + ' (½ mobile)', m / 2, c, I / 2, src, poste, rel, groupe[5:]))
            out.append(Item(nom + ' (½ corps)', m / 2, c, I / 2, src, poste, rel, 'corps'))
        else:
            out.append(Item(nom, m, c, I, src, poste, rel, groupe))
    return out


def tige(points, m):
    """Fil le long d'une polyligne : masse répartie à la longueur, inertie de barres minces -> (c, I, longueur)."""
    P = np.asarray(points, float)
    if len(P) < 2:
        return P[0], np.zeros((3, 3)), 0.0
    seg = P[1:] - P[:-1]; L = np.linalg.norm(seg, axis=1); Lt = L.sum()
    if Lt < 1e-9:
        return P[0], np.zeros((3, 3)), 0.0
    mi = m * L / Lt; ci = (P[1:] + P[:-1]) / 2
    c = (mi[:, None] * ci).sum(0) / m
    I = np.zeros((3, 3))
    for k in range(len(L)):
        if L[k] < 1e-12:
            continue
        u = seg[k] / L[k]
        Ik = mi[k] * L[k] ** 2 / 12 * (np.eye(3) - np.outer(u, u))
        I += huygens(Ik, mi[k], ci[k] - c)
    return c, I, Lt


def items_cablage():
    cj = json.load(open(os.path.join(TVC, 'cad', 'cablage', 'cablage.json')))
    out = []
    for fl in cj['fils']:
        pts = np.asarray(fl['axe'], float)
        if fl.get('mobile'):   # fil de phase : la partie près du moteur (≤ 40 mm du centre du cardan) bascule avec le bloc
            r = np.linalg.norm(pts, axis=1)
            mob, fix = pts[r <= 40.0], pts[r > 40.0]
            Lm = tige(mob, 1.0)[2] if len(mob) > 1 else 0.0
            Lf = tige(fix, 1.0)[2] if len(fix) > 1 else 0.0
            fr = Lm / (Lm + Lf) if Lm + Lf > 0 else 0.0
            for part, frac, gr in ((mob, fr, 'bloc'), (fix, 1 - fr, 'corps')):
                if len(part) > 1 and frac > 0:
                    c, I, _ = tige(part, fl['masse'] * frac)
                    out.append(Item('Câblage / ' + fl['nom'] + (' (mobile)' if gr == 'bloc' else ''), fl['masse'] * frac, c, I,
                                    'cuivre + isolant AWG%s (cablage.json)' % fl['awg'], 'câblage', 0.15, gr))
            continue
        c, I, _ = tige(pts, fl['masse'])
        out.append(Item('Câblage / ' + fl['nom'], fl['masse'], c, I, 'cuivre + isolant AWG%s (cablage.json)' % fl['awg'], 'câblage', 0.15))
    for g_ in cj.get('gaines', []):
        c, I, _ = tige(g_['axe'], g_['masse'])
        out.append(Item('Câblage / ' + g_['nom'], g_['masse'], c, I, 'gaine PET tressée', 'câblage', 0.2))
    MCON = (('XT60', 3.2), ('MR30', 1.1), ('SMP-04', 0.35), ('SMR-04', 0.55), ('SMP-03', 0.28), ('SMR-03', 0.42))
    for c_ in cj.get('connecteurs', []):
        m_ = next((mm for k_, mm in MCON if k_ in c_['nom']), 0.3)
        pb = list(c_['broches'].values())[0][0]
        out.append(Item('Câblage / ' + c_['nom'], m_, pb, np.zeros((3, 3)), 'connecteur (catalogue)', 'câblage', 0.15))
    spj = json.load(open(os.path.join(TVC, 'cad', 'cablage', 'supports.json')))
    sj = os.path.join(TVC, 'cablage_v2l', 'assemblage_cablee.json')
    ms = json.load(open(sj))['supports'] if os.path.exists(sj) else {}
    for sp in spj:
        m_ = ms.get(sp['nom'], {}).get('masse_g', 0.6) + 0.35          # + vis M2 et insert
        out.append(Item('Porte-câbles / ' + sp['nom'], m_, sp['placement']['base'], np.zeros((3, 3)), 'PETG + vis M2 + insert', 'porte-câbles', 0.2))
    out.append(Item('Câblage / épissures, thermo, MOSFET, diviseur, prise XH-7 (estimé)', 2.5, (5.0, 5.0, 300.0), np.zeros((3, 3)),
                    'estimé', 'câblage', 0.5))
    return out


def bilan(items, poids=None):
    """Masse (g), CdG (mm), inertie au CdG (g·mm²). poids : facteur multiplicatif par item (Monte-Carlo)."""
    w = np.ones(len(items)) if poids is None else poids
    m = np.array([it.m for it in items]) * w
    M = m.sum()
    C = (m[:, None] * np.array([it.c for it in items])).sum(0) / M
    I = np.zeros((3, 3))
    for k, it in enumerate(items):
        I += huygens(it.I * w[k], m[k], it.c - C)
    return M, C, I


def rotor_inertie(prop_item):
    """Inertie (kg·m²) autour de l'axe moteur : rotor du moteur (anneaux) + hélice (STEP) + écrou M5."""
    Jm = sum(m * (ri ** 2 + re ** 2) / 2 for _, m, ri, re in ROTOR['parts']) * 1e-9
    Jp = prop_item.I[2, 2] * 1e-9           # hélice : axe = Z du bloc au neutre
    Je = 2.49 * (2.5 ** 2 + 4.6 ** 2) / 2 * 1e-9   # écrou M5 nylstop (CAO 2,49 g)
    return Jm, Jp, Je


def si(M, C, I):
    return {'masse_kg': round(M * 1e-3, 5), 'cdg_m': [round(v * 1e-3, 5) for v in C],
            'inertie_au_cdg_kg_m2': [[float('%.6g' % (v * 1e-9)) for v in r] for r in I]}


def main(n_mc=4000, graine=0):
    extrait = json.load(open(os.path.join(ICI, 'cad_extrait.json')))
    items = items_cad(extrait) + items_cablage()
    M, C, I = bilan(items)
    out = {'note': 'Repère fusée : Z axe vers le nez, origine = centre du cardan (axes des pivots X et Y s\'y coupent). Cardan au neutre.',
           'source_cad': {k: extrait[k] for k in ('source', 'commit_fusee_tvc', 'date')},
           'fusee': si(M, C, I)}
    w, v = np.linalg.eigh(I * 1e-9)
    out['fusee']['inerties_principales_kg_m2'] = [float('%.6g' % x) for x in w]
    out['fusee']['cdg_au_dessus_du_cardan_m'] = round(C[2] * 1e-3, 5)
    # ---- groupes du cardan
    grp = {g: [it for it in items if it.groupe == g] for g in ('corps', 'cadre', 'bloc')}
    res = {}
    for g, lst in grp.items():
        Mg, Cg, Ig = bilan(lst)
        d = si(Mg, Cg, Ig)
        Io = huygens(Ig, Mg, -Cg) if True else None        # au centre du cardan (origine)
        d['inertie_au_centre_cardan_kg_m2'] = [[float('%.6g' % (x * 1e-9)) for x in r] for r in Io]
        res[g] = (Mg, Cg, Ig, Io, d)
    Mb, Cb, Ib, Iob, db = res['bloc']; Mc, Cc, Ic, Ioc, dc = res['cadre']
    db['axe_pivot'] = 'Y (par rapport au cadre), passe par l\'origine'
    db['J_autour_axe_Y_pivot_kg_m2'] = float('%.6g' % (Iob[1, 1] * 1e-9))
    db['J_autour_axe_X_pivot_kg_m2'] = float('%.6g' % (Iob[0, 0] * 1e-9))
    dc['axe_pivot'] = 'X (par rapport au bâti/corps), passe par l\'origine'
    dc['J_autour_axe_X_pivot_kg_m2'] = float('%.6g' % (Ioc[0, 0] * 1e-9))
    mob = {'masse_kg': round((Mb + Mc) * 1e-3, 5),
           'J_axe_X_bloc_plus_cadre_kg_m2': float('%.6g' % ((Iob[0, 0] + Ioc[0, 0]) * 1e-9)),
           'J_axe_Y_bloc_seul_kg_m2': db['J_autour_axe_Y_pivot_kg_m2'],
           'cdg_m': [round(v * 1e-3, 5) for v in (Cb * Mb + Cc * Mc) / (Mb + Mc)]}
    corps = res['corps'][4]
    out['cardan'] = {'pivots': {'axe_X_paliers_m': [[0.0375, 0, 0], [-0.0375, 0, 0]], 'axe_Y_paliers_m': [[0, 0.025, 0], [0, -0.025, 0]],
                                'centre_m': [0, 0, 0], 'note': 'roulements 684ZZ (CAO) ; les 2 axes se coupent au centre (z = 0)'},
                     'bloc_moteur': db, 'cadre': dc, 'partie_mobile': mob, 'corps_sans_partie_mobile': corps,
                     'ordre': 'corps -> (rotation X) cadre -> (rotation Y) bloc moteur'}
    # ---- rotors
    prop = next(it for it in items if it.nom.endswith('Hélice haut CW'))
    Jm, Jp, Je = rotor_inertie(prop)
    out['rotors'] = {'J_rotor_moteur_kg_m2': float('%.4g' % Jm), 'J_helice_kg_m2': float('%.4g' % Jp), 'J_ecrou_kg_m2': float('%.3g' % Je),
                     'J_total_un_rotor_kg_m2': float('%.4g' % (Jm + Jp + Je)), 'incertitude_rel': 0.25,
                     'masse_tournante_un_rotor_kg': round((ROTOR['masse_g'] + 4.3 + 2.49) * 1e-3, 5),
                     'positions_helices_m': [[0, 0, 0.0496], [0, 0, -0.0496]], 'positions_moteurs_m': [[0, 0, 0.0371], [0, 0, -0.0371]],
                     'sens': 'hélice haute CW, basse CCW (vues de dessus)',
                     'source': ROTOR['source'] + ' ; hélice : forme du STEP Gemfan à 4,3 g',
                     'comparaison': 'pendule : J_r ≈ 8,6e-6 kg·m² déduit de τ ≈ 34 ms (non séparable de R) — valeur effective, pas une inertie'}
    # ---- groupes de masse et postes d'incertitude
    par_poste, inc_poste = {}, {}
    for it in items:
        par_poste[it.poste] = par_poste.get(it.poste, 0.0) + it.m
        inc_poste[it.poste] = inc_poste.get(it.poste, 0.0) + (it.m * it.rel) ** 2
    out['par_poste_g'] = {k: {'masse_g': round(v, 1), 'incertitude_g': round(math.sqrt(inc_poste[k]), 1)} for k, v in sorted(par_poste.items(), key=lambda x: -x[1])}
    # ---- Monte-Carlo : un facteur par poste (erreur systématique : même filament, même balance) + bruit par pièce
    rng = np.random.default_rng(graine)
    postes = sorted(par_poste)
    rel_poste = {p: math.sqrt(inc_poste[p]) / par_poste[p] for p in postes}
    tirs = []
    for _ in range(n_mc):
        fp = {p: 1 + rel_poste[p] * rng.uniform(-1, 1) * math.sqrt(3) * 0.7 for p in postes}   # 70 % systématique
        wv = np.array([fp[it.poste] * (1 + it.rel * 0.3 * math.sqrt(3) * rng.uniform(-1, 1)) for it in items])  # 30 % par pièce
        Mk, Ck, Ik = bilan(items, wv)
        tirs.append([Mk, Ck[0], Ck[1], Ck[2], Ik[0, 0], Ik[1, 1], Ik[2, 2]])
    T = np.array(tirs)
    noms = ['masse_g', 'cdg_x_mm', 'cdg_y_mm', 'cdg_z_mm', 'Ixx_g_mm2', 'Iyy_g_mm2', 'Izz_g_mm2']
    out['monte_carlo'] = {'n': n_mc, 'modele': 'uniforme ; écart-type du poste = somme quadratique des pièces ; 70 % commun au poste, 30 % par pièce',
                          'stats': {n: {'moy': float('%.6g' % T[:, k].mean()), 'ecart_type': float('%.4g' % T[:, k].std()),
                                        'p2.5': float('%.6g' % np.percentile(T[:, k], 2.5)), 'p97.5': float('%.6g' % np.percentile(T[:, k], 97.5))}
                                    for k, n in enumerate(noms)}}
    out['hypotheses_materiaux'] = {'rho_g_cm3': {k: v * 1e3 for k, v in RHO.items()}, 'K_FDM': K_FDM, 'peau_mm': E_PEAU,
                                   'remplissage_TVC': INFILL, 'remplissage_plage': INFILL_PLAGE,
                                   'coques': 'pleines (périmètres) : ' + ', '.join(FUSELAGE)}
    out['detail'] = [[it.nom, round(it.m, 3), [round(x, 1) for x in it.c], it.src, it.poste, it.groupe, it.rel] for it in items]
    json.dump(out, open(os.path.join(ICI, 'masses_cad.json'), 'w'), indent=1, ensure_ascii=False)
    return out


if __name__ == '__main__':
    n = int(sys.argv[sys.argv.index('--mc') + 1]) if '--mc' in sys.argv else 4000
    o = main(n)
    f = o['fusee']
    print('MASSE %.1f g  CdG %s mm' % (f['masse_kg'] * 1e3, [round(v * 1e3, 1) for v in f['cdg_m']]))
    print('I_cdg (kg m2)', f['inertie_au_cdg_kg_m2'])
    for k, v in o['par_poste_g'].items():
        print('  %-22s %7.1f ± %.1f g' % (k, v['masse_g'], v['incertitude_g']))
    c = o['cardan']
    print('bloc', c['bloc_moteur']['masse_kg'], c['bloc_moteur']['cdg_m'], 'J_Y', c['bloc_moteur']['J_autour_axe_Y_pivot_kg_m2'],
          '| cadre', c['cadre']['masse_kg'], 'J_X', c['cadre']['J_autour_axe_X_pivot_kg_m2'], '| mobile', c['partie_mobile'])
    print('rotors', o['rotors']['J_rotor_moteur_kg_m2'], o['rotors']['J_helice_kg_m2'], o['rotors']['J_total_un_rotor_kg_m2'])
    print('MC', {k: (v['moy'], v['ecart_type']) for k, v in o['monte_carlo']['stats'].items()})
