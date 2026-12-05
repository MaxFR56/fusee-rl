# Attribue une masse à chaque pièce visible d'AssFinale (tree_unique.json, produit par extract_tree.py).
# Deux méthodes :
#   'densite' : masse = volume CAD × masse volumique de la matière (pièces à géométrie réelle) ;
#   'fiche'   : masse constructeur, répartie sur les solides du composant au prorata du volume
#               (maquettes simplifiées ou creuses) -> masse volumique équivalente rho_eq = m / V,
#               à reprendre telle quelle dans un modèle Nastran / Ansys bâti sur cette géométrie.
# Sorties : masses.csv (une ligne par pièce), bilan.json (ensembles mobile / fixe).
import json, csv, re, math
import numpy as np

u = json.load(open('tree_unique.json'))

# --- masses volumiques (g/cm3) ---------------------------------------------------------------
RHO = {
    'acier':        7.85,   # A500 / 1018 : tubes du cadre, axe, entretoises, barre d'haltère
    'inox_A2':      7.93,   # visserie CHC inox, écrous
    'alu_6061':     2.70,   # bras, pesons, plaque du codeur, entretoise du codeur, jonction
    'alu_equerre':  2.70,   # équerres Waveshare (alliage d'alu)
    'petg_plein':   1.27,   # PETG massique
    'petg_clip':    1.10,   # petits clips (< 2 cm3) : quasi pleins (4 périmètres), ~87 %
    'petg_moyen':   0.80,   # 2-30 cm3 : périmètres + 30 % de remplissage, ~63 %
    'petg_gros':    0.60,   # > 30 cm3 : ~47 % (760 cm3 -> ~350 g à 30 %)
    'bouleau':      0.68,   # contreplaqué bouleau 3/4"
    'pc':           1.20,   # polycarbonate (boîtier Hammond)
    'cuivre':       8.96,
    'fil_silicone': 2.50,   # silicone : 22 AWG 4,7 g/m, 18 AWG 10 g/m, 14 AWG 26 g/m ramenés à la section pleine
    'fil_ptfe26':   3.70,   # 26 AWG PTFE : 2,83 g/m (M22759/11-26)
    'cable_blinde': 1.80,   # 4 x 24 AWG blindé (Belden 9534 : 26,8 g/m, Ø4,4)
    'cable_usb':    2.40,
    'gaine_epissure': 2.50, # gaine thermo + épissure soudée dedans
    'connecteur':   2.00,   # plastique + contacts laiton (JST, Dupont, Molex, MT30, XT60)
    'fonte':        7.10,
    'pla':          1.24,   # PLA (matière retenue le 22/10) : toutes les pièces imprimées, volume CAD plein
}

# --- masses constructeur (g), complétées par la recherche des fiches -------------------------
# (masse g TOTALE du groupe d'instances, source). conf : H = fiche constructeur, M = revendeur, E = estimation -> à peser
DS = {
    'KP000':       (124.0, 'M  2 × 62 g, revendeurs (246 g / 4 : corps zamak + roulement)'),
    'ST3025':      (124.0, 'H  Waveshare, masse nette'),
    'motor':       (33.5,  'M  ECO II 2207 1900KV sans fils (fils modélisés à part)'),
    'prop':        (4.0,   'PESÉE 22/10 (hélice seule)'),
    'bras':        (569.0, 'PESÉE 22/10 (bras usiné seul)'),
    'jonction':    (7.0,   'PESÉE 22/10 (jonction équerre -> moteur)'),
    'ESC':         (10.0,  'M  T-Motor F45A V2, carte nue'),
    'cap':         (4.0,   'E  1000 µF 35 V radial'),
    'disque10lb':  (18144.0,'M  4 disques modélisés × 2 × CAP 5 lb (2 268 g) : 8 disques de 5 lb'),
    'encoder':     (80.0,  'E  LPD3806 ~100 g avec 1,5 m de câble ; câble modélisé à part'),
    'slipring':    (50.0,  'E  Senring H1235, non publié (40-60 g) ; fils modélisés à part'),
    'pi':          (10.0,  'M  Pi Zero 2 W sans embase'),
    'esp32':       (11.0,  'E  Freenove ESP32-S3, carte seule, non publié'),
    'MT30_demi':   (1.48,  'H  Amass MT30, 2,96 g la paire'),
    'XT60_demi':   (3.86,  'M  Amass XT60, 7,72 g la paire'),
    'hammond_fond':(465.0, 'M  Hammond 1554V2GY 600 g complet ; partage fond / couvercle estimé'),
    'hammond_couv':(135.0, 'E  idem'),
    'LRS':         (340.0, 'H  Mean Well'),
    'RS15':        (130.0, 'M  element14'),
    'DD11':        (32.2,  'M  TME, brut'),
    'AU':          (63.0,  'M  XB5AS8442 60 g + ZB5AZ902 3 g'),
    'PE16':        (8.8,   'E  Heyco M4336 avec contre-écrou'),
    'PE12':        (5.4,   'E  Heyco M4332 avec contre-écrou'),
    'WAGO_L':      (2.53,  'H  WAGO 221-413'),
    'WAGO_N':      (2.53,  'H  WAGO 221-413'),
    'WAGO_PE':     (2.53,  'H  WAGO 221-413'),
    'ATO':         (19.0,  'H  Littelfuse FHAC0002ZXJ + fusible'),
}

def rule(r):
    """Retourne (famille, matière, méthode, clé_fiche) pour une pièce."""
    p = r['path']; lab = r['linked']; V = r['V'] / 1000.0
    s = p.split('.')
    top = s[1]
    # visserie partout
    if re.search(r'Screw|Nut|Visse_encodeur|Vis_FHC|Ecrou_a_sertir|Visse_holder|visse_collecteur', p) and 'VISSE' not in lab:
        return ('visserie', 'inox_A2', 'densite', None)
    if top == 'Assembly_bras':
        if 'Palier.' in p or 'Palier003.' in p: return ('palier KP000', None, 'fiche', 'KP000')
        if 'Part010.' in p or 'Entretoise.' in p: return ('entretoise d\'axe', 'acier', 'densite', None)
        if 'Part004.' in p: return ('axe du pivot', 'acier', 'densite', None)
        if '.bras.' in p: return ('bras usiné', None, 'fiche', 'bras')
        if 'peson' in p: return ('peson (bloc alu)', 'alu_6061', 'densite', None)
        if 'Jonction.' in p: return ('jonction servo-moteur', None, 'fiche', 'jonction')
        if 'TopbRAKCET.' in p: return ('équerre haute ST3025', 'alu_equerre', 'densite', None)
        if 'Bottom_bracket.' in p: return ('équerre basse ST3025', 'alu_equerre', 'densite', None)
        if 'Servo_elec.' in p: return ('servo ST3025', None, 'fiche', 'ST3025')
        if '.Body.' in p and lab == 'Body': return ('moteur 2207', None, 'fiche', 'motor')
        if 'Gemfan' in p: return ('hélice 51466', None, 'fiche', 'prop')
        if 'Electronique' in p:
            if 'Enveloppe' in lab: return ('ESC F45A (enveloppe)', None, 'fiche', 'ESC')
            if lab == 'Condensateur': return ('condensateur 1000 µF', None, 'fiche', 'cap')
            if lab in ('bottom', 'top001'): return ('berceau ESC imprimé', 'pla', 'densite', None)
            return ('ESC F45A (détail, compté dans l\'enveloppe)', None, 'zero', None)
    if top in ('Assembly_struct', 'Assembly_struct001'):
        if 'poids' in p: return ('disque fonte 2 × 5 lb', None, 'fiche', 'disque10lb')
        if 'Tube_altere' in p: return ('barre d\'haltère', 'acier', 'densite', None)
        if 'Plug_tube_altere' in p: return ('embout de barre', 'pla', 'densite', None)
        if 'plug_tube' in p.lower(): return ('bouchon de tube imprimé', None, 'petg_auto', None)
        if 'Tube' in p: return ('tube du cadre', 'acier', 'densite', None)
    if top == 'Base002': return ('plateau contreplaqué', 'bouleau', 'densite', None)
    if top == 'Visse': return ('vis M5 des KP000', 'inox_A2', 'densite', None)
    if top.startswith('LPD3806'): return ('codeur LPD3806', None, 'fiche', 'encoder')
    if top == 'Plaque_Codeur': return ('plaque du codeur', 'alu_6061', 'densite', None)
    if top == 'Spacer_encoderu001': return ('entretoise du codeur', 'alu_6061', 'densite', None)
    if top.startswith('SlipRing'): return ('bague collectrice H1235', None, 'fiche', 'slipring')
    if top.startswith('Collecteur_holder'): return ('support de bague imprimé', None, 'petg_auto', None)
    if top == 'elec_mot':
        if 'Raspberry' in p: return ('Raspberry Pi Zero 2 W', None, 'fiche', 'pi')
        if 'ESP32' in p: return ('ESP32-S3 Freenove', None, 'fiche', 'esp32')
        return ('support électronique imprimé', None, 'petg_auto', None)
    if top == 'Group001': return ('clip / support imprimé', None, 'petg_auto', None)
    if top in ('Faisceau_MT30', 'Alim_ESC', 'Cable_servo', 'Bague_rotor', 'Bague_stator', 'Codeur_cable'):
        if 'CableConnector' in p or 'Fiche' in lab or 'JST' in p or 'Dupont' in p:
            if top == 'Faisceau_MT30': return ('connecteur MT30 (demi)', None, 'fiche', 'MT30_demi')
            if 'CableConnector002' in p: return ('XT60 (demi)', None, 'fiche', 'XT60_demi')
            return ('connecteur', 'connecteur', 'densite', None)
        if 'Cuivre' in p or 'cuivre' in p: return ('âme dénudée', 'cuivre', 'densite', None)
        if 'Gaine' in p or 'Jonction_' in p: return ('épissure sous gaine', 'gaine_epissure', 'densite', None)
        if 'Codeur_R' in p: return ('résistance', 'connecteur', 'densite', None)
        if 'CodeurEnc' in p or 'CodeurExt' in p: return ('câble blindé codeur', 'cable_blinde', 'densite', None)
        if 'FilD' in p or 'Cond_' in p or 'DSHOT' in p or 'BUS' in p or 'JUMPER' in p:
            return ('fil de signal', 'fil_ptfe26', 'densite', None)
        return ('fil de puissance silicone', 'fil_silicone', 'densite', None)
    if top == 'Boitier_alim':
        L = s[2]
        if L == 'Boitier_fond': return ('boîtier Hammond (fond)', None, 'fiche', 'hammond_fond')
        if L == 'Boitier_couvercle': return ('boîtier Hammond (couvercle)', None, 'fiche', 'hammond_couv')
        if L.startswith('LRS100'): return ('Mean Well LRS-100-12', None, 'fiche', 'LRS')
        if L.startswith('RS15'): return ('Mean Well RS-15-5', None, 'fiche', 'RS15')
        if L.startswith('DD11'): return ('embase Schurter DD11', None, 'fiche', 'DD11')
        if L.startswith('AU_'): return ('arrêt d\'urgence XB5AS8442', None, 'fiche', 'AU')
        if L.startswith('PE_XT60'): return ('presse-étoupe M16', None, 'fiche', 'PE16')
        if L.startswith('PE_USB'): return ('presse-étoupe M12', None, 'fiche', 'PE12')
        if L.startswith('WAGO'): return ('WAGO 221-413', None, 'fiche', 'WAGO_' + L.split('_')[1])
        if L == 'Fusible_ATO': return ('porte-fusible ATO', None, 'fiche', 'ATO')
        if 'cuivre' in L: return ('âme dénudée', 'cuivre', 'densite', None)
        if L.startswith('Fil_M'): return ('fil secteur 18 AWG', 'fil_silicone', 'densite', None)
        if L.startswith('Paire12V'): return ('paire 14 AWG', 'fil_silicone', 'densite', None)
        if L == 'CableConnector003': return ('XT60 (demi)', None, 'fiche', 'XT60_demi')
        if L.startswith('USB'): return ('câble USB', 'cable_usb', 'densite', None)
    if top in ('Group', 'Boulon'): return ('écrou M5', 'inox_A2', 'densite', None)
    if top == 'Visse_Base': return ('vis M5 plateau', 'inox_A2', 'densite', None)
    if top == 'Fixation_entretoise_codeur': return ('visserie', 'inox_A2', 'densite', None)
    return ('NON CLASSÉ', None, 'inconnu', None)


def petg_auto(V):
    return 'pla'          # 22/10 : densité du PLA pour toutes les impressions


def run(DS, out_csv='masses.csv', out_json='bilan.json'):
    rows = []
    groups = {}
    for r in u:
        fam, mat, meth, key = rule(r)
        V = r['V'] / 1000.0
        if meth == 'petg_auto':
            mat = petg_auto(V); meth = 'densite'
        r.update(fam=fam, mat=mat, meth=meth, key=key)
        if meth == 'fiche':
            groups.setdefault(key, []).append(r)
    # PESÉE 22/10 : servo + câble (groupe Cable_servo) + 2 équerres = 112 g. Les équerres et le câble gardent leur
    # masse calculée (alu, fils) ; le corps du servo reçoit le reste.
    def dens(x):
        return x['V'] / 1000.0 * RHO[x['mat']] if x['meth'] == 'densite' else 0.0
    autres = [x for x in u if x['fam'] in ('équerre haute ST3025', 'équerre basse ST3025')
              or (x['path'].split('.')[1] == 'Cable_servo')]
    m_autres = sum(dens(x) for x in autres)
    DS = dict(DS)
    DS['ST3025'] = (112.0 - m_autres, 'PESÉE 22/10 : 112 g (servo + câble + 2 équerres) - %.1f g (équerres et câble, calculés)' % m_autres)
    # répartition des masses de fiche au prorata du volume
    for key, lst in groups.items():
        if key not in DS:
            raise SystemExit('fiche manquante : ' + key)
        m_tot, src = DS[key]
        Vt = sum(x['V'] for x in lst)
        for x in lst:
            x['m'] = m_tot * x['V'] / Vt
            x['src'] = src
    for r in u:
        V = r['V'] / 1000.0
        if r['meth'] == 'densite':
            r['m'] = V * RHO[r['mat']]; r['src'] = f"{RHO[r['mat']]} g/cm3 × V CAD"
        elif r['meth'] == 'zero':
            r['m'] = 0.0; r['src'] = 'inclus dans l\'enveloppe ESC'
        elif r['meth'] == 'inconnu':
            r['m'] = float('nan'); r['src'] = '?'
        r['rho_eq'] = r['m'] / V if V > 0 else 0
    return u


PIVOT = np.array([-29.08, -26.50, -18.35])   # axe du pivot : direction X globale

def mobile(r):
    p = r['path']; top = p.split('.')[1]
    if top == 'Assembly_bras':
        return not ('Palier.' in p or 'Palier003.' in p)
    if top == 'Group001':
        return any(k in p for k in ('holder_cable.', 'holder_cable001.', 'support_MT30', 'holder_alim', 'holder_servo'))
    if top in ('Faisceau_MT30', 'Alim_ESC', 'Cable_servo', 'Bague_rotor'):
        return True
    return False


def props(lst, key_m='m'):
    M = sum(x[key_m] for x in lst)
    G = sum(x[key_m] * np.array(x['com']) for x in lst) / M
    # inertie autour de l'axe pivot (X) : Σ [ Icg_xx,i + m_i d_i² ]
    J = 0.0; I_G = np.zeros((3, 3))
    for x in lst:
        rho = x[key_m] / (x['V'] / 1000.0) if x['V'] > 0 else 0
        Icg = np.array(x['I_V']) * rho / 1000.0   # (g/cm3 × mm^5) -> g·mm² : V en mm3, I_V en mm^5
        c = np.array(x['com'])
        d = c - PIVOT
        J += Icg[0, 0] + x[key_m] * (d[1] ** 2 + d[2] ** 2)
        dg = c - G
        I_G += Icg + x[key_m] * (np.dot(dg, dg) * np.eye(3) - np.outer(dg, dg))
    return M, G, J, I_G


if __name__ == '__main__':
    import collections
    u = run(DS)
    for r in u:
        r['mobile'] = mobile(r)
    # --- CSV ---
    with open('masses.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['ensemble', 'chemin', 'piece', 'famille', 'matiere', 'methode', 'V_cm3', 'rho_eq_g_cm3',
                    'masse_g', 'Gx_mm', 'Gy_mm', 'Gz_mm', 'Ixx_G_g_mm2', 'Iyy_G_g_mm2', 'Izz_G_g_mm2',
                    'Ixy_G', 'Ixz_G', 'Iyz_G', 'source'])
        for r in sorted(u, key=lambda r: (not r['mobile'], r['path'])):
            V = r['V'] / 1000.0
            I = np.array(r['I_V']) * (r['rho_eq'] / 1000.0)
            w.writerow(['mobile' if r['mobile'] else 'fixe', r['path'], r['label'], r['fam'], r['mat'] or '',
                        r['meth'], f"{V:.4f}", f"{r['rho_eq']:.3f}", f"{r['m']:.3f}",
                        *[f"{c:.2f}" for c in r['com']],
                        f"{I[0,0]:.1f}", f"{I[1,1]:.1f}", f"{I[2,2]:.1f}", f"{I[0,1]:.1f}", f"{I[0,2]:.1f}",
                        f"{I[1,2]:.1f}", r['src']])
    mob = [r for r in u if r['mobile']]; fix = [r for r in u if not r['mobile']]
    out = {}
    for name, lst in (('mobile', mob), ('fixe', fix), ('total', u)):
        M, G, J, IG = props(lst)
        out[name] = dict(m_g=M, G_mm=G.tolist(), J_pivot_kgm2=J * 1e-9, I_G_gmm2=IG.tolist())
    M, G, J, IG = props(mob)
    d = G - PIVOT
    r_cg = math.hypot(d[1], d[2])
    out['mobile'].update(r_cg_mm=r_cg, x_cg_mm=d[0], k_giration_mm=math.sqrt(J / M),
                         p_rad_s=math.sqrt(M * 1e-3 * 9.81 * r_cg * 1e-3 / (J * 1e-9)),
                         omega_pendule_bas_Hz=math.sqrt(M * 1e-3 * 9.81 * r_cg * 1e-3 / (J * 1e-9)) / (2 * math.pi))
    # contributions à J du mobile, par famille
    fam = collections.defaultdict(lambda: [0.0, 0.0])
    for r in mob:
        rho = r['rho_eq'] / 1000.0
        c = np.array(r['com']) - PIVOT
        Jr = np.array(r['I_V'])[0, 0] * rho + r['m'] * (c[1] ** 2 + c[2] ** 2)
        fam[r['fam']][0] += r['m']; fam[r['fam']][1] += Jr
    out['mobile_par_famille'] = {k: dict(m_g=v[0], J_pct=100 * v[1] / J) for k, v in
                                 sorted(fam.items(), key=lambda x: -x[1][1])}
    famf = collections.defaultdict(float)
    for r in fix: famf[r['fam']] += r['m']
    out['fixe_par_famille'] = dict(sorted(famf.items(), key=lambda x: -x[1]))
    json.dump(out, open('bilan.json', 'w'), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in out.items() if k != 'fixe_par_famille'}, indent=1, ensure_ascii=False))
    print('fixe par famille :')
    for k, v in out['fixe_par_famille'].items(): print(f'  {k:40s} {v:9.1f} g')
