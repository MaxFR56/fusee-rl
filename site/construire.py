#!/usr/bin/env python3
"""Régénère les données du site d'une page (site/donnees/*.js, site/qr.png) depuis les résultats du dépôt.

  JAX_PLATFORMS=cpu .venv/bin/python site/construire.py          (CPU, < 1 min ; aucune simulation)
  .venv/bin/python site/construire.py --url-site                 (affiche l'URL du site lue dans publication.json)

Entrées (rien n'est inventé : tout vient des fichiers ci-dessous) :
  experiences/resultats_s/batteries_<bat>.json.gz, horizon.json.gz, grille.json.gz  traces réelles (experiences/s_grille_traces.py)
      à défaut : resultats/traces_<bat>.json (volet apprentissage ; vitesse du cardan et vitesse horizontale par différences finies,
      pas de poussée)
  experiences/resultats_d/brut/*.npz, resultats_e/brut/*.npz              succès par épisode (N = 1 000) : courbe
      succès(horizon), Wilson, McNemar
  resultats/tableau_final.md                                              tableau final
  experiences/resultats_f/tableau.json                                    borne a posteriori (« pourquoi pas 100 % »)
  docs/figures/f_*.png                                                    figures statiques copiées
  experiences/resultats_g/budget_calcul.json                              budget embarqué (latence du MPC, variantes)
  experiences/resultats_h/tableau.json, tableau.md (étage) et experiences/resultats_i/evaluation.json, tableau.md
      (information) : sections masquées si absentes
  affiche/figures_affiche.py (fonction chiffres) et resultats_g/graines.md   chiffres cités dans le texte, identiques à l'affiche
  publication.json (racine)                                               adresses du site et du dépôt (QR, liens)
  pytest --collect-only                                                   nombre de tests affiché

  experiences/resultats_site/*.json.gz                                   traces 3D (quaternion, cardan, gaz) des mêmes
      épisodes (experiences/site_traces.py) : héros 3D, vols rejoués, horizon, grille, cas d'échec, étage
  donnees/ (fonctions de donnees/identification.py)                       banc réel : poussée, régime, servo, journaux du pendule
  cao/glb/*.glb, cao/glb/modeles.json                                      CAO exportée de FreeCAD (cao/outils/)

Sorties : site/donnees/index.js (tout sauf les traces), bat_<bat>.js, horizon.js, grille.js (chargés à la demande par
<script>, ce qui marche aussi en file://), site/qr.png, site/.nojekyll.
"""
import glob, gzip, html, json, math, os, re, shutil, sys

os.environ.setdefault('JAX_PLATFORMS', 'cpu')

SITE = os.path.dirname(os.path.abspath(__file__))
RAC = os.path.dirname(SITE)


# ---------------------------------------------------------------- adresses de publication : une seule source, publication.json
def adresses():
    """(URL du site, URL du dépôt) depuis publication.json (racine du dépôt) ; FUSEE_COMPTE_GITHUB remplace le compte."""
    pub = json.load(open(os.path.join(RAC, 'publication.json'), encoding='utf-8'))
    compte = os.environ.get('FUSEE_COMPTE_GITHUB') or pub['compte_github']
    site = pub.get('url_site') or 'https://%s.github.io/%s/' % (compte, pub['depot'])
    return site, 'https://github.com/%s/%s' % (compte, pub['depot'])


URL_SITE, URL_DEPOT = adresses()

sys.path.insert(0, RAC)
sys.path.insert(0, SITE)
import numpy as np  # noqa: E402

D_OUT = os.path.join(SITE, 'donnees')
F_OUT = os.path.join(SITE, 'fig')
RS = os.path.join(RAC, 'experiences', 'resultats_s')
BATTERIES = ('N', 'V', 'U-etats', 'U-vent', 'U-modele', 'U-capteurs', 'U-tout')
METHODES = ('mpc', 'amortie48', 'ppo', 'lqr', 'cascade', 'guidage')
SEUILS = dict(xy=0.5, vz=1.0, vxy=0.3, incl_deg=5.0, om=0.5)
SOUS_ECH = 2          # 20 Hz -> 10 Hz
ARR = dict(t=2, x=2, y=2, z=2, vx=2, vy=2, vz=2, incl=1, cardan_x=1, cardan_y=1, vcardan_x=0, vcardan_y=0,
           gaz_haut=2, gaz_bas=2, poussee=1, vent_x=1, vent_y=1)


def lire_s(nom):
    """JSON de resultats_s (compressé .json.gz, ou .json) ; None si absent."""
    for f in (os.path.join(RS, nom + '.gz'), os.path.join(RS, nom)):
        if os.path.exists(f):
            op = gzip.open if f.endswith('.gz') else open
            with op(f, 'rt', encoding='utf-8') as fh:
                return json.load(fh), f
    return None, None


def ecrire_js(nom, var, obj):
    os.makedirs(D_OUT, exist_ok=True)
    f = os.path.join(D_OUT, nom)
    with open(f, 'w', encoding='utf-8') as fh:
        fh.write('window.SITE=window.SITE||{};window.SITE[%s]=' % json.dumps(var))
        json.dump(obj, fh, separators=(',', ':'), ensure_ascii=False, allow_nan=False)
        fh.write(';\n')
    return os.path.getsize(f)


def compacter(tr):
    """Sous-échantillonne une trace (garde le dernier point) et arrondit."""
    n = len(tr['t'])
    idx = list(range(0, n, SOUS_ECH))
    if idx[-1] != n - 1:
        idx.append(n - 1)
    out = {k: tr[k] for k in ('succes', 'classe', 't_contact', 'toucher') if k in tr}
    for k, d in ARR.items():
        if k in tr and tr[k] is not None:
            v = [tr[k][i] for i in idx]
            out[k] = [int(round(a)) if d == 0 else round(float(a), d) for a in v]
    return out


def completer_ancienne(tr):
    """Traces du volet apprentissage (resultats/traces_*.json) : dérive vx, vy et la vitesse du cardan par différences finies."""
    t = np.asarray(tr['t'])
    for src, dst in (('x', 'vx'), ('y', 'vy'), ('cardan_x', 'vcardan_x'), ('cardan_y', 'vcardan_y')):
        tr[dst] = np.gradient(np.asarray(tr[src]), t).tolist() if len(t) > 1 else [0.0] * len(t)
    if tr.get('toucher') is not None and 'x' not in tr['toucher']:
        k = min(range(len(t)), key=lambda i: abs(t[i] - (tr['t_contact'] or t[-1])))
        tr['toucher'] = dict(tr['toucher'], x=tr['x'][k], y=tr['y'][k])
    return tr


# ---------------------------------------------------------------- statistiques (mêmes définitions que evaluation.py)
def wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, c - h), min(1.0, c + h)]


def mcnemar(s1, s2):
    """McNemar exact (binomial bilatéral) : (b, c, p)."""
    b = int(np.sum(s1 & ~s2)); c = int(np.sum(~s1 & s2)); n = b + c
    if n == 0:
        return b, c, 1.0
    k = min(b, c)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return b, c, min(1.0, float(p))


_EV = None


def succes_npz_dict(d):
    global _EV
    if _EV is None:
        from fusee_rl.controle import evaluation as Ev
        _EV = Ev
    return np.asarray(_EV.succes(d), bool)


def succes_npz(f):
    return succes_npz_dict(dict(np.load(f)))


def npz_methode(bat, m):
    d = os.path.join(RAC, 'experiences', 'resultats_d', 'brut', '%s__%s.npz' % (bat, m))
    e = os.path.join(RAC, 'experiences', 'resultats_e', 'brut', '%s__%s.npz' % (bat, m))
    return d if os.path.exists(d) else (e if os.path.exists(e) else None)


# ---------------------------------------------------------------- petit rendu Markdown (sections étage / information)
def md_inline(s):
    s = html.escape(s)
    s = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', s)
    s = re.sub(r'`(.+?)`', r'<code>\1</code>', s)
    return s


def md_vers_html(md):
    out, tab, liste = [], [], False
    def vider_tab():
        if tab:
            lignes = [l for l in tab if not re.match(r'^\|\s*:?-', l)]
            cel = [[c.strip() for c in l.strip().strip('|').split('|')] for l in lignes]
            h = '<div class="tab"><table><thead><tr>' + ''.join('<th>%s</th>' % md_inline(c) for c in cel[0]) + '</tr></thead><tbody>'
            h += ''.join('<tr>' + ''.join('<td>%s</td>' % md_inline(c) for c in r) + '</tr>' for r in cel[1:])
            out.append(h + '</tbody></table></div>')
            tab.clear()
    for l in md.splitlines():
        if l.startswith('|'):
            tab.append(l); continue
        vider_tab()
        if l.startswith('- '):
            if not liste:
                out.append('<ul>'); liste = True
            out.append('<li>%s</li>' % md_inline(l[2:])); continue
        if liste:
            out.append('</ul>'); liste = False
        m = re.match(r'^(#+)\s+(.*)', l)
        if m:
            out.append('<h4>%s</h4>' % md_inline(m.group(2)))
        elif l.strip():
            out.append('<p>%s</p>' % md_inline(l))
    vider_tab()
    if liste:
        out.append('</ul>')
    return '\n'.join(out)


# ---------------------------------------------------------------- chiffres cités dans le texte (mêmes calculs que l'affiche)
def fr(x, nd=1):
    """Arrondi commercial et virgule décimale (identique à affiche/figures_affiche.py)."""
    from decimal import Decimal, ROUND_HALF_UP
    return str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)).replace('.', ',')


def p_html(p):
    """« = 0,13 » ou « < 10^-21 » (puissance de dix au-dessus), en HTML."""
    if p >= 0.001:
        return '= ' + fr(p, 2 if p >= 0.01 else 3)
    return '&lt; 10<sup>−%d</sup>' % -(math.floor(math.log10(p)) + 1)


def compter_tests():
    """(tous, rapides) lus par pytest --collect-only (CPU) ; None si pytest indisponible."""
    import subprocess
    out = []
    for extra in ([], ['-m', 'not lent']):
        try:
            r = subprocess.run([sys.executable, '-m', 'pytest', '--collect-only', '-q', 'tests'] + extra, cwd=RAC, capture_output=True,
                               text=True, timeout=300, env=dict(os.environ, JAX_PLATFORMS='cpu'))
            m = re.search(r'(\d+)(?:/\d+)? tests? collected', r.stdout)
            out.append(int(m.group(1)) if m else None)
        except Exception:  # noqa: BLE001
            out.append(None)
    return out


def chiffres_communs():
    """Chiffres de l'affiche (affiche/figures_affiche.py, mêmes JSON) + 3 graines + tests : une seule source pour les deux."""
    sys.path.insert(0, os.path.join(RAC, 'affiche'))
    import figures_affiche as FA   # noqa: E402  (aucune figure produite à l'import)
    ch = dict(FA.chiffres())
    gr = open(os.path.join(RAC, 'experiences', 'resultats_g', 'graines.md'), encoding='utf-8').read()
    cel = [c.strip() for c in next(l for l in gr.splitlines() if l.startswith('| V |')).strip('|').split('|')]
    m = re.match(r'([\d.]+) ± ([\d.]+)', cel[6])
    ch['V_graines'] = '%s ± %s' % (fr(float(m.group(1))), fr(float(m.group(2))))
    ch['V_graines_en'] = '%s ± %s' % (m.group(1), m.group(2))
    F = FA.F
    ch['Ue_impossible_n'] = str(F['borne']['U-etats']['impossibles'])
    ch['V_meilleur_ecart'] = fr(100 * (F['methodes']['mpc_refcmaes']['V']['brut'] - F['methodes']['mpc']['V']['brut']))
    te = json.load(open(os.path.join(RAC, 'experiences', 'resultats_e', 'tableau.json')))['mcnemar']
    ch['p_amortie_mpc_V'] = p_html(te['V__amortie48_vs_mpc']['p'])
    n, nr = compter_tests()
    ch['n_tests'] = str(n) if n else '?'
    ch['n_tests_rapides'] = str(nr) if nr else '?'
    for k, v in list(ch.items()):           # versions anglaises des nombres décimaux (résumé en anglais)
        if isinstance(v, str) and re.fullmatch(r'[\d ]+(,\d+)?( ± [\d,]+)?', v) and (',' in v or ' ' in v.strip()):
            ch[k + '_en'] = v.replace(',', '.').replace(' ± ', ' ± ').replace(' ', ',').replace(',±,', ' ± ')
    return ch


# ---------------------------------------------------------------- étage réutilisable (volet étage)
H_METHODES = (('convexe', 'Guidage convexe 2 Hz + PD (baseline publiée)', '#6c757d'),
              ('cascade_E', 'PID en cascade réglé CMA-ES', '#2a9d8f'),
              ('expert_v3', 'Expert iLQR v3 (MPC)', '#1d4e89'),
              ('amortie_E', 'Politique amortie (DAgger, distribution d\'origine)', '#f4a261'),
              ('amortie_elargie_privilegie_v3', 'Politique élargie (enseignant privilégié), retenue', '#e76f51'))
H_BAT = ('vu', 'U-cardan', 'U-vent', 'U-etats', 'U-poussee', 'U-modele', 'U-tout')


def md_nombres_fr(md):
    """Décimales à virgule et suppression des pictogrammes dans un tableau Markdown (lisible sans police emoji)."""
    md = md.replace(' ⭐', ' (retenue)').replace('⭐', '')
    return re.sub(r'(?<![\w.])(\d+)\.(\d+)(?![\w.])', r'\1,\2', md)


def section_etage():
    d = os.path.join(RAC, 'experiences', 'resultats_h')
    fj = os.path.join(d, 'tableau.json')
    if not os.path.exists(fj):
        return None
    H = json.load(open(fj, encoding='utf-8'))
    s, fa = H['succes'], H['faisabilite']
    ret = 'amortie_elargie_' + H['retenue'][0]
    nv = [b for b in H_BAT if b != 'vu']
    pm = H['mcnemar']['U-tout__%s_vs_amortie_E' % ret]['p']
    ch = dict(
        vu_convexe=fr(s['vu__convexe'][0]), Up_convexe=fr(s['U-poussee__convexe'][0], 0),
        Ut_amortie=fr(s['U-tout__amortie_E'][0]), Ut_retenue=fr(s['U-tout__%s' % ret][0]), p_Ut=p_html(pm),
        Up_amortie=fr(s['U-poussee__amortie_E'][0]), Up_retenue=fr(s['U-poussee__%s' % ret][0], 0),
        fa_min=fr(min(fa[b]['faisable'][0] for b in nv), 0), fa_max=fr(max(fa[b]['faisable'][0] for b in nv), 0),
        Ut_expert=fr(s['U-tout__expert_v3'][0]), Ut_cascade=fr(s['U-tout__cascade_E'][0]),
        Uc_cascade=fr(s['U-cardan__cascade_E'][0], 0), vu_cascade=fr(s['vu__cascade_E'][0]),
        ergols_convexe=fr(H['ergols']['vu__convexe'][0], 0), ergols_retenue=fr(H['ergols']['vu__%s' % ret][0], 0))
    corps = md_vers_html(md_nombres_fr(open(os.path.join(d, 'tableau.md'), encoding='utf-8').read()))
    figs = []   # (figure statique h_benchmark.png : remplacée sur le site par le rejeu animé du cas publié)
    return dict(chiffres=ch, batteries=list(H_BAT), retenue=ret,
                methodes=[dict(cle=k, nom=n, couleur=c, succes=[s['%s__%s' % (b, k)] for b in H_BAT],
                               ergols=[(H['ergols'].get('%s__%s' % (b, k)) or [None])[0] for b in H_BAT]) for k, n, c in H_METHODES],
                faisable=[fa[b]['faisable'][0] for b in H_BAT], tableau_html=corps, figures=figs,
                source='experiences/resultats_h/tableau.json')


# ---------------------------------------------------------------- information et robustesse (volet information)
def section_information():
    fj = os.path.join(RAC, 'experiences', 'resultats_i', 'evaluation.json')
    if not os.path.exists(fj):
        return None
    I = json.load(open(fj, encoding='utf-8'))
    R, A = I['resultats'], I['agregats']
    def mpc(b):
        return [100 * x for x in R['%s__mpc' % b]['succes']]
    def pol(b, k):
        a = A.get('%s__%s' % (b, k))
        return None if a is None else [a['moyenne'], a['ecart_type']]
    paires = [('U-capteurs', 'U-capteurs+T', 'capteurs dégradés (U-capteurs)'), ('U-tout', 'U-tout+T', 'tout combiné (U-tout)'), ('V', 'V+T', 'conditions vues (V)')]
    groupes = []
    for sans, avec, nom in paires:
        groupes.append(dict(nom=nom, sans=sans, avec=avec,
                            mpc=[mpc(sans), mpc(avec)], amortie48=[pol(sans, 'amortie48'), pol(avec, 'amortie48')],
                            enrichie=[pol(sans, 'enrichie'), pol(avec, 'enrichie')]))
    gi = I['gain_information']
    p_t = max(v['p'] for k, v in gi.items() if 'U-capteurs+T_vs_U-capteurs' in k and (k.startswith('amortie48') or k.startswith('mpc')))
    rob, robc = A['U-modele__robuste'], A['U-capteurs__robuste']
    p_r = max(v['p'] for k, v in I['mcnemar'].items() if k.startswith('U-modele__robuste_g') and k.endswith('_vs_mpc'))
    seuil = next(x for x in (0.001, 0.005, 0.01, 0.05, 1.0) if p_r < x)
    pc = sorted(v['p'] for k, v in I['mcnemar'].items() if k.startswith('U-capteurs__robuste_g') and k.endswith('_vs_mpc'))
    ch = dict(Uc_amortie=fr(A['U-capteurs__amortie48']['moyenne'], 0), UcT_amortie=fr(A['U-capteurs+T__amortie48']['moyenne'], 0),
              Uc_mpc=fr(mpc('U-capteurs')[0], 0), UcT_mpc=fr(mpc('U-capteurs+T')[0], 0), p_T=p_html(p_t),
              Um_robuste='%s ± %s' % (fr(rob['moyenne']), fr(rob['ecart_type'])), Um_mpc=fr(mpc('U-modele')[0]),
              seuil_r=str(seuil).replace('.', ','), Uc_robuste='%s ± %s' % (fr(robc['moyenne']), fr(robc['ecart_type'])),
              Uc_mpc1=fr(mpc('U-capteurs')[0]), Uc_robuste_n_pire=str(sum(p < 0.05 for p in pc)), Uc_robuste_pmax=fr(sorted(pc)[1], 3) if len(pc) > 1 else '?',
              Uc_enrichie=fr(A['U-capteurs__enrichie']['moyenne']))
    robuste = [dict(batterie=b, mpc=mpc(b), amortie48=pol(b, 'amortie48'), robuste=pol(b, 'robuste'))
               for b in ('V', 'U-etats', 'U-vent', 'U-modele', 'U-capteurs', 'U-tout')]
    figs = []   # les deux graphiques de la section sont interactifs (docs/figures/i_*.png : versions statiques)
    fm = os.path.join(RAC, 'experiences', 'resultats_i', 'tableau.md')
    corps = md_vers_html(md_nombres_fr(open(fm, encoding='utf-8').read())) if os.path.exists(fm) else ''
    return dict(chiffres=ch, groupes=groupes, robuste=robuste, tableau_html=corps, figures=figs,
                source='experiences/resultats_i/evaluation.json')


# ---------------------------------------------------------------- budget de calcul embarqué (volet G)
def section_budget(stats):
    fj = os.path.join(RAC, 'experiences', 'resultats_g', 'budget_calcul.json')
    if not os.path.exists(fj):
        return None
    G = json.load(open(fj, encoding='utf-8'))
    R, B = G['resultats'], G['budget']
    TI = json.load(open(os.path.join(RAC, 'experiences', 'resultats_e', 'temps_inference.json')))['politiques']['amortie48']
    lat = {}
    for b in ('V', 'U-modele'):
        pts = [dict(ms=0, comp=stats[b]['taux']['mpc'], brut=stats[b]['taux']['mpc'])]
        for L in (40, 80, 160, 320):
            c, n = R.get('%s__mpc_lat%d_c' % (b, L)), R.get('%s__mpc_lat%d' % (b, L))
            if c and n:
                pts.append(dict(ms=L, comp=c['succes'], brut=n['succes']))
        lat[b] = dict(points=pts, politique=stats[b]['taux']['amortie48'])
    variantes = []
    for cle, nom, flop in (('mpc_lat320_c', 'MPC complet (N = 20, 6 itérations), retardé de son calcul', 'N20_it6'),
                           ('mpc_it2_lat120_c', 'MPC à 2 itérations, retardé de son calcul', 'N20_it2'),
                           ('mpc_reduit_lat40_c', 'MPC réduit (N = %d, 1 itération) qui tient en 40 ms' % B['N_reduit'], 'N%d_it1' % B['N_reduit']),
                           ('mpc_N7_it1_lat40_c', 'même MPC réduit si le calculateur est 2 fois plus lent (N = 7)', 'N7_it1')):
        v = dict(cle=cle, nom=nom, flop=B['flop_par_resolution'][flop]['flop'], esp32_ms=B['flop_par_resolution'][flop]['esp32_ms'])
        for b in ('V', 'U-modele'):
            v[b] = R['%s__%s' % (b, cle)]['succes']
            mc = G['mcnemar'].get('%s__amortie48_vs_%s' % (b, cle))
            v['p_' + b] = mc['p'] if mc else None
        variantes.append(v)
    return dict(latence=lat, variantes=variantes, mflops=B['hypothese_esp32_MFLOPS'], periode_ms=B['periode_ms'],
                politique=dict(flop=TI['decision_100Hz_flop_xla'], esp32_ms=TI['esp32_decision_ms'], n_param=TI['n_parametres']),
                source='experiences/resultats_g/budget_calcul.json')


# ---------------------------------------------------------------- tableau final
def lire_tableau_final():
    lignes = []   # premier tableau seulement (les sections F, H, I qui suivent ont d'autres colonnes)
    for l in open(os.path.join(RAC, 'resultats', 'tableau_final.md'), encoding='utf-8'):
        if l.startswith('|'):
            lignes.append(l)
        elif lignes:
            break
    cel = [[c.strip() for c in l.strip().strip('|').split('|')] for l in lignes if not re.match(r'^\|\s*-', l)]
    entetes, rangs = cel[0], cel[1:]
    def val(s):
        m = re.match(r'([\d.]+)\s*\[([\d.]+)-([\d.]+)\]', s)
        if m:
            return [float(m.group(1)), float(m.group(2)), float(m.group(3))]
        m = re.match(r'([\d.]+)\s*±\s*([\d.]+)', s)
        return [float(m.group(1)), float(m.group(1)) - float(m.group(2)), float(m.group(1)) + float(m.group(2))] if m else None
    return dict(colonnes=entetes, lignes=rangs, valeurs=[[val(c) for c in r[1:]] for r in rangs])


# ================================================================ reconstitutions 3D, banc, modèles CAO
R3D = os.path.join(RAC, 'experiences', 'resultats_site')   # experiences/site_traces.py (GPU)


def _ent(v, f):
    """Liste de flottants -> entiers (valeur × f), pour des fichiers compacts ; le site redivise par f."""
    a = np.nan_to_num(np.asarray(v, float)) * f
    return np.rint(a).astype(int).ravel().tolist()


def compacter3d(tr, leger=False):
    """Trace 3D (experiences/site_traces.py, 20 Hz) -> forme compacte : p (cm), q (×10⁴), d cardan (×10 °), g gaz (×10³),
    T poussée (×10 N), v vent (×10 m/s). Tableaux aplatis : p = [x0, y0, z0, x1, …]."""
    if leger:   # vues de côté 2D (horizon, grille) : 10 Hz, position, attitude, poussée et cardan
        k = list(range(1, len(tr['t']), 2))
        sel = lambda a: [a[i] for i in k]
        return dict(s=tr['succes'], c=tr['classe'], tc=tr['t_contact'], to=tr['toucher'], ok=tr.get('coherent'), n=len(k), dt=0.1,
                    p=_ent(sel(tr['pos']), 100), q=_ent(sel(tr['q']), 1e3), qk=1e3, T=_ent(sel(tr['poussee']), 10),
                    d=_ent(sel(tr['cardan']), 10))   # cardan (×10 °) : dessin du bloc moteur braqué dans les vues de côté
    return dict(s=tr['succes'], c=tr['classe'], tc=tr['t_contact'], to=tr['toucher'], ok=tr.get('coherent'), n=len(tr['t']),
                p=_ent(tr['pos'], 100), q=_ent(tr['q'], 1e4), d=_ent(tr['cardan'], 10), g=_ent(tr['gaz'], 1e3),
                T=_ent(tr['poussee'], 10), v=_ent(tr['vent'], 10))


def lire_3d(nom):
    f = os.path.join(R3D, nom + '.gz')
    if not os.path.exists(f):
        return None
    with gzip.open(f, 'rt', encoding='utf-8') as fh:
        return json.load(fh)


def donnees_3d(index, tailles):
    """Vols 3D par batterie, horizon, grille, cas d'échec, étage (experiences/resultats_site/) -> site/donnees/v3_*.js."""
    vols = {}
    for bat in BATTERIES:
        d = lire_3d('batteries_%s.json' % bat)
        if d is None:
            continue
        eps = [dict(i=e['indice'], dep=e['depart'], vm=e['vent_moyen'], m=e['masse_kg'],
                    me={k: compacter3d(v) for k, v in e['methodes'].items()}) for e in d['episodes']]
        tailles['v3_%s.js' % bat] = ecrire_js('v3_%s.js' % bat, 'v3_' + bat, dict(batterie=bat, episodes=eps))
        vols[bat] = dict(n=len(eps), indices=[e['i'] for e in eps],
                         succes={m: [e['me'][m]['s'] for e in eps if m in e['me']] for m in METHODES},
                         coherents=sum(1 for e in eps for v in e['me'].values() if v['ok'] is not False),
                         traces=sum(len(e['me']) for e in eps))
    index['vols3d'] = vols
    d = lire_3d('horizon.json')
    if d is not None:
        eps = [dict(i=e['indice'], dep=e['depart'], me={k: compacter3d(v, leger=True) for k, v in e['horizons'].items()}) for e in d['episodes']]
        tailles['v3_horizon.js'] = ecrire_js('v3_horizon.js', 'v3_horizon', dict(episodes=eps))
        index['horizon']['traces3d'] = True
    d = lire_3d('grille.json')
    if d is not None:
        cases = [dict(v=c['vitesse_deg_s'], w=c['vent_m_s'], e=c['episode'], dir=c['direction_vent_deg'],
                      me={m: compacter3d(tr, leger=True) for m, tr in c['methodes'].items()}) for c in d['cases']]
        tailles['v3_grille.js'] = ecrire_js('v3_grille.js', 'v3_grille', dict(vitesses=d['vitesses_deg_s'], vents=d['vents_m_s'],
                                                                             n_episodes=d['n_episodes'], comptes=d.get('comptes'), cases=cases))
        index['grille3d'] = True
    d = lire_3d('echecs.json')
    if d is not None:
        cas = [dict(i=c['indice'], bat=c['batterie'], cat=c['categorie'], expl=c['explication'], dep=c['depart'], vm=c['vent_moyen'],
                    me={k: compacter3d(v) for k, v in c['methodes'].items()}) for c in d['cas']]
        tailles['v3_echecs.js'] = ecrire_js('v3_echecs.js', 'v3_echecs', dict(cas=cas))
        index['echecs3d'] = [dict(bat=c['bat'], cat=c['cat'], i=c['i']) for c in cas]
    d = lire_3d('etage.json')
    if d is not None:
        tailles['v3_etage.js'] = ecrire_js('v3_etage.js', 'v3_etage', d)
        index['etage3d'] = dict(meta=d['meta'], benchmark={k: dict(succes=v['succes'], ergols=v['ergols'], t_fin=v['t_fin'])
                                                            for k, v in d['benchmark'].items()})
    index['sources']['vols3d'] = 'experiences/resultats_site/ (experiences/site_traces.py)'


def donnees_banc(index, tailles):
    """Banc réel (donnees/) : paliers de poussée et k_T, un échelon de régime ajusté, l'essai aléatoire du servo et son
    modèle ajusté, deux journaux du pendule (NMPC, politique RL). Mêmes fonctions que tests/test_donnees.py."""
    sys.path.insert(0, os.path.join(RAC, 'donnees'))
    import identification as Id   # noqa: E402
    from scipy.optimize import least_squares
    out = {}
    p = Id.paliers_escalier()
    kT, rms = Id.poussee_kT(p)
    out['paliers'] = dict(u=np.round(p['u'], 3).tolist(), T=np.round(p['T'], 3).tolist(), omega=np.round(p['omega'], 1).tolist(),
                          kT=kT, rms_rel=rms, source='donnees/moteur/20261028_172846_dshot_tlm_escalier_5-100pc*.csv.gz')
    R = Id.echelons_regime()
    out['echelons'] = dict(td_ms=np.round(1e3 * R[:, 2], 2).tolist(), tau_ms=np.round(1e3 * R[:, 3], 2).tolist(),
                           u0=R[:, 0].tolist(), u1=R[:, 1].tolist(), td_med=float(np.median(R[:, 2])), tau_med=float(np.median(R[:, 3])))
    # un échelon montré en détail : 30 -> 45 % (le premier trouvé), points bruts de télémétrie et ajustement
    base = 'moteur/20261029_082941_dshot_tlm_echelons'
    m, t = Id.lire_csv(base + '.csv.gz'), Id.lire_csv(base + '_tlm.csv.gz')
    te, g = m['t_esp_s'], m['gaz_pm']
    tt, W = t['t_esp_s'], Id.omega_de_erpm(t['erpm'])
    for i in np.nonzero(np.diff(g))[0] + 1:
        if (g[i - 1], g[i]) == (300, 450):
            t0 = 0.5 * (te[i - 1] + te[i])
            mk = (tt > t0 - 0.15) & (tt < t0 + 0.5)
            x, y = tt[mk] - t0, W[mk]
            f = least_squares(lambda q: Id._premier_ordre_retard(q, x) - y, [y[x < 0].mean(), y[x > 0.3].mean(), 0.005, 0.03],
                              bounds=([0, 0, -0.01, 0.003], [1e4, 1e4, 0.05, 0.2]))
            xf = np.linspace(-0.15, 0.5, 200)
            out['echelon'] = dict(u0=0.30, u1=0.45, t=np.round(x, 4).tolist(), omega=np.round(y, 1).tolist(),
                                  t_fit=np.round(xf, 4).tolist(), omega_fit=np.round(Id._premier_ordre_retard(f.x, xf), 1).tolist(),
                                  td_ms=1e3 * f.x[2], tau_ms=1e3 * f.x[3], source=base + '*.csv.gz')
            break
    d = Id.servo_donnees()
    xs, rms_s, _ = Id.servo_ajuste(d)
    mk = (d['t'] >= 30.0) & (d['t'] <= 36.0)
    ts = d['t'][mk]
    sim = Id.servo_simuler(xs, ts, d['tc'], d['phic'], d['phi'][mk][0])[0]
    cmd = np.interp(ts, d['tc'], d['phic'], left=np.nan)
    kc = np.searchsorted(d['tc'], ts, side='right') - 1
    cmd = d['phic'][np.clip(kc, 0, None)]
    out['servo'] = dict(t=np.round(ts - ts[0], 3).tolist(), mesure=np.round(np.degrees(d['phi'][mk]), 2).tolist(),
                        consigne=np.round(np.degrees(cmd), 2).tolist(), modele=np.round(np.degrees(sim), 2).tolist(),
                        constantes={k: float(v) for k, v in Id.servo_constantes(xs).items()}, rms_deg=float(np.degrees(rms_s)),
                        source='donnees/servo/20261114_145841_aleatoire_G_*.csv*')
    jour = {}
    for cle, f, nom in (('nmpc', 'pendule/20261115_115045_nmpc_poussees.csv.gz', 'commande prédictive non linéaire (NMPC), 15/11'),
                        ('rl', 'pendule/20261114_215656_pol50.csv.gz', 'politique d\'apprentissage par renforcement, 14/11')):
        j = Id.lire_csv(f)
        k = np.arange(0, len(j['t_s']), 2)   # 100 Hz -> 50 Hz
        jour[cle] = dict(nom=nom, source='donnees/' + f, dt=0.02, t0=float(j['t_s'][0]),
                         alpha=_ent(j['alpha_rad'][k], 1e3), phi=_ent(j['phi_rad'][k], 1e3), gaz=_ent(j['gaz'][k], 1e3))
    tailles['banc_pendule.js'] = ecrire_js('banc_pendule.js', 'banc_pendule', jour)
    index['banc'] = out
    index['banc_journaux'] = {k: dict(nom=v['nom'], source=v['source'], duree=len(v['alpha']) * v['dt']) for k, v in jour.items()}


def donnees_modele(index):
    """Section « banc réel » : paramètres du simulateur tels qu'utilisés (fusee_rl.params.charger : valeur, plage de la
    randomisation de domaine, type de source dans les fiches), constantes recalculées depuis donnees/ (identification.py,
    mêmes fonctions que tests/test_donnees.py) avec leur écart, et courbes « modèle » à superposer aux mesures :
    régime établi Ω_ss(u, V), couple K_t I = Q_0 + k_Q Ω², forme du servo du simulateur rejouée sur l'essai du 14/11."""
    sys.path.insert(0, os.path.join(RAC, 'donnees'))
    import identification as Id   # noqa: E402
    from fusee_rl import params as P
    p, plages, _ = P.charger()
    p = {k: np.asarray(v, dtype=float) for k, v in p.items()}
    fa = json.load(open(os.path.join(RAC, 'params', 'fusee_params.json'), encoding='utf-8'))['parametres']
    fb = json.load(open(os.path.join(RAC, 'params', 'fusee_params_provisoire.json'), encoding='utf-8'))['parametres']
    # noms du simulateur -> fiche (pour le type de source) ; la correspondance des noms est celle de fusee_rl/correspondance_a.py
    def type_source(k):
        for f in (fa, fb):
            if k in f and f[k].get('type_source'):
                return f[k]['type_source']
        return 'fiche provisoire'
    garder = ('kT_haut', 'kQ_haut', 'Q0_moteur', 'K_obstruction', 'coax_poussee_haut', 'coax_poussee_bas', 'coax_couple_bas',
              'Kt_moteur', 'R_moteur_eff', 'd0_rapport_cyclique', 'd1_rapport_cyclique', 'u_seuil_demarrage', 'tau_moteur',
              'retard_moteur', 'kp_avance', 'servo_tau', 'servo_kv', 'servo_vitesse_max', 'servo_acc_max', 'servo_retard',
              'servo_quantum', 'servo_jeu', 'cardan_course_cmd', 'cardan_butee', 'r_interne', 'capacite', 'n_cellules',
              'courant_avionique', 'c_ram', 'z_ram', 'cd_transverse', 'cd_axial', 'cd_axial_descente', 'aileron_cna', 'rho_air',
              'A_ref', 'A_disque', 'J_rotor', 'masse', 'vrs_bruit', 'vrs_bruit_tau', 'bruit_gyro', 'biais_gyro', 'bruit_acc',
              'biais_acc', 'bruit_attitude', 'bruit_baro', 'derive_baro', 'bruit_gps_h', 'bruit_gps_v', 'bruit_gps_vit',
              'retard_gps', 'periode_gps', 'portee_telemetre', 'bruit_telemetre', 'bruit_flux', 'retard_flux', 'vent_sigma',
              'vent_L', 'sol_k', 'sol_c', 'sol_mu', 'inertie_mobile_x', 'inertie_mobile_y', 'gravite')
    mod = {}
    for k in garder:
        if k in p and p[k].ndim == 0:
            mod[k] = dict(v=float(p[k]), p=[float(x) for x in plages[k]] if k in plages else None, t=type_source(k))
    mod['cdg_z'] = dict(v=float(p['cdg'][2]), p=None, t='CAO')
    mod['n_parametres'] = dict(v=len(p), p=None, t='')
    mod['n_plages'] = dict(v=len(plages), p=None, t='')
    index['modele'] = mod

    B = index['banc']
    # --- constantes recalculées depuis les données brutes, comparées au simulateur
    R = Id.resume()
    lignes = (('kT_haut', 'k<sub>T</sub>, poussée de l\'hélice', 'N·s²/rad²', 'escalier DShot 28/10', 0.10),
              ('kQ_haut', 'k<sub>Q</sub>, couple de l\'hélice', 'N·m·s²/rad²', 'escalier 28/10, courant de l\'alimentation', 0.25),
              ('Q0_moteur', 'Q<sub>0</sub>, pertes du moteur', 'N·m', 'escalier 28/10', 0.25),
              ('tau_moteur', 'τ<sub>m</sub>, constante de temps du moteur', 's', '41 échelons du 29/10 (médiane)', None),
              ('retard_moteur', 'retard commande → régime', 's', '41 échelons du 29/10 (médiane)', None),
              ('servo_tau', 'τ<sub>s</sub>, premier ordre équivalent du servo', 's', 'essai aléatoire du 14/11', 0.25),
              ('servo_retard', 'retard commande → tête du servo', 's', 'essai aléatoire du 14/11', None))
    rc = []
    for k, nom, unite, src, tol in lignes:
        sim, mes = float(p[k]), float(R[k])
        rc.append(dict(cle=k, nom=nom, unite=unite, source=src, sim=sim, mesure=mes, ecart=mes / sim - 1, tol=tol))
    B['recalcul'] = rc
    B['servo_rms_deg'] = R['servo_rms_deg']
    # --- régime établi : mesuré (escalier, 12 V) contre le modèle du simulateur (hélice isolée : kQ seul)
    pal = Id.paliers_escalier()
    def w_ss(u, V, kq=float(p['kQ_haut'])):
        d = np.where(u > p['u_seuil_demarrage'], p['d0_rapport_cyclique'] + p['d1_rapport_cyclique'] * np.clip(u, 0, 1), 0.0)
        Rm, Kt = float(p['R_moteur_eff']), float(p['Kt_moteur'])
        a, c = Rm * kq / Kt, Rm * float(p['Q0_moteur']) / Kt - d * V
        return np.maximum((-Kt + np.sqrt(np.maximum(Kt * Kt - 4 * a * c, 0))) / (2 * a), 0)
    ok = pal['I_alim'] < 8.4                                   # hors limitation de courant de l'alimentation (u ≥ 0,85)
    V0 = float(np.nanmean(pal['V'][ok]))
    uu = np.linspace(0, 1, 81)
    B['regime'] = dict(u=np.round(pal['u'], 3).tolist(), omega=np.round(pal['omega'], 1).tolist(), limite=(~ok).tolist(),
                       u_mod=np.round(uu, 3).tolist(), omega_mod=np.round(w_ss(uu, V0), 1).tolist(), V=V0,
                       rms_rel=float(np.sqrt(np.mean((w_ss(pal['u'][ok & (pal['u'] >= 0.1)], pal['V'][ok & (pal['u'] >= 0.1)]) /
                                                     pal['omega'][ok & (pal['u'] >= 0.1)] - 1) ** 2))))
    # --- couple : K_t I_alim / u contre Q_0 + k_Q Ω²
    okc = (pal['u'] >= 0.1) & ok
    Qm = float(p['Kt_moteur']) * pal['I_alim'][okc] / pal['u'][okc]
    ww = np.linspace(0, float(pal['omega'].max()) * 1.05, 60)
    B['couple'] = dict(omega=np.round(pal['omega'][okc], 1).tolist(), Q=np.round(1e3 * Qm, 3).tolist(),
                       omega_mod=np.round(ww, 1).tolist(), Q_mod=np.round(1e3 * (float(p['Q0_moteur']) + float(p['kQ_haut']) * ww ** 2), 3).tolist())
    # --- servo : forme du simulateur (cascade position -> vitesse, saturations), paramètres du simulateur ramenés à l'arbre
    d = Id.servo_donnees()
    S = B['servo']
    mk = (d['t'] >= 30.0) & (d['t'] <= 36.0)
    ts = d['t'][mk]
    rap = 15.0 / 22.0                                          # dθ_cardan / dφ_servo au neutre (biellette) : fiche, 0,682
    vmax, amax, tau, kv = float(p['servo_vitesse_max']) / 0.682, float(p['servo_acc_max']) / 0.682, float(p['servo_tau']), float(p['servo_kv'])
    td = float(R['servo_retard_mesure'])
    h = 5e-4
    tg = np.arange(ts[0], ts[-1] + h, h)
    kc = np.clip(np.searchsorted(d['tc'], tg - td, side='right') - 1, 0, None)
    cons = d['phic'][kc]
    phi, w = float(d['phi'][mk][0]), 0.0
    out = np.empty(len(tg))
    for i in range(len(tg)):
        wd = np.clip((cons[i] - phi) / tau, -vmax, vmax)
        w += h * np.clip(kv * (wd - w), -amax, amax)
        phi += h * w
        out[i] = phi
    sim = np.interp(ts, tg, out)
    S['modele_sim'] = np.round(np.degrees(sim), 2).tolist()
    S['rms_sim_deg'] = float(np.degrees(np.sqrt(np.mean((sim - d['phi'][mk]) ** 2))))
    S['sim_params'] = dict(tau_s=tau, k_v=kv, v_max_arbre=vmax, a_max_arbre=amax, t_d=td, rapport=rap)
    # --- échelons : τ et retard des 41 échelons (déjà dans B['echelons']) ; valeurs du simulateur pour les repères
    B['echelons']['tau_sim'] = float(p['tau_moteur'])
    B['echelons']['td_sim'] = float(p['retard_moteur'])


def modeles_cao(index, tailles):
    """GLB de cao/glb/ (exportés de FreeCAD par cao/outils/, compression meshopt) -> site/modeles/<nom>.glb.js (base64,
    chargeable par <script>, donc aussi en file://) ; manifeste cao/glb/modeles.json recopié dans l'index (noms des pièces,
    groupes, éclaté, pivots des articulations)."""
    import base64
    src = os.path.join(RAC, 'cao', 'glb')
    dm = os.path.join(SITE, 'modeles')
    shutil.rmtree(dm, ignore_errors=True)
    if not os.path.isdir(src):
        return
    os.makedirs(dm)
    man = os.path.join(src, 'modeles.json')
    M = json.load(open(man, encoding='utf-8')) if os.path.exists(man) else {}
    index['modeles'] = {k: v for k, v in M.items() if not k.startswith('_')}
    index['modeles_fichiers'] = {}
    for f in sorted(glob.glob(os.path.join(src, '*.glb'))):
        nom = os.path.basename(f)[:-4]
        b = base64.b64encode(open(f, 'rb').read()).decode('ascii')
        sortie = os.path.join(dm, nom + '.glb.js')
        with open(sortie, 'w') as fh:
            fh.write('window.GLB=window.GLB||{};window.GLB[%s]="%s";\n' % (json.dumps(nom), b))
        index['modeles_fichiers'][nom] = dict(octets=os.path.getsize(f))
        tailles['modeles/' + nom + '.glb.js'] = os.path.getsize(sortie)


def cas_batteries(index):
    """Plages réelles de chaque cas d'étude (panneau de détails des listes de cas) : MESURÉES sur 4 000 tirages des fonctions
    de tirage du code (fusee_rl/controle/evaluation.py : tirer_scenarios ; fusee_rl/etage/batteries.py : tirer_batterie),
    pas recopiées à la main. Les min/max empiriques sont arrondis vers l'extérieur ; un mélange de deux plages (altitude
    1-2 m ou 15-30 m, vitesse verticale en descente ou en montée) est séparé."""
    import jax
    from fusee_rl import params as P
    from fusee_rl.controle import evaluation as Ev
    from fusee_rl.etage import batteries as Bh, modele as Mo
    p, plages, _ = P.charger()
    pn = {k: np.asarray(v, dtype=float) for k, v in p.items()}

    def pl(a, nd=1):
        a = np.asarray(a, dtype=float)
        if a.size == 0:
            return None
        k = 10 ** nd
        a = np.round(a * k, 2)          # bruit float32 (0,95 -> 94,9999) avant l'arrondi vers l'extérieur
        lo, hi = math.floor(a.min()) / k, math.ceil(a.max()) / k
        return [int(lo) if nd <= 0 else lo, int(hi) if nd <= 0 else hi]

    out = {}
    for b in BATTERIES:
        s = Ev.tirer_scenarios(jax.random.PRNGKey(11), 4000, b, p, plages)
        pos, vel, q = (np.asarray(s[k], dtype=float) for k in ('pos', 'vel', 'q'))
        sp = {k: np.asarray(v, dtype=float) for k, v in s['p'].items()}
        r = np.hypot(pos[:, 0], pos[:, 1])
        vh = np.hypot(vel[:, 0], vel[:, 1])
        # « en s'éloignant » : vitesse horizontale dans le demi-plan opposé à la cible
        loin = ((vel[:, 0] * pos[:, 0] + vel[:, 1] * pos[:, 1]) / np.maximum(r * vh, 1e-9)) > 0.8
        incl = np.degrees(np.arccos(np.clip(1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2), -1, 1)))
        z, vz = pos[:, 2], vel[:, 2]
        w = np.hypot(np.asarray(s['vent_moyen'])[:, 0], np.asarray(s['vent_moyen'])[:, 1])
        raf = np.hypot(np.asarray(s['rafale'])[:, 2], np.asarray(s['rafale'])[:, 3])
        coax = np.minimum(sp['coax_poussee_haut'] / pn['coax_poussee_haut'], sp['coax_poussee_bas'] / pn['coax_poussee_bas'])
        cdg_lat = 1e3 * np.hypot(sp['cdg'][:, 0] - pn['cdg'][0], sp['cdg'][:, 1] - pn['cdg'][1])
        cdg_z = 1e3 * (sp['cdg'][:, 2] - pn['cdg'][2])
        inert = np.diagonal(sp['inertie_cdg'], axis1=1, axis2=2) / np.diag(pn['inertie_cdg'])
        d = dict(
            vu=b in ('N', 'V'),
            r=pl(r), z=pl(z[z >= 2.0 - 1e-6]), z_bas=pl(z[z < 2.0 - 1e-6]), part_bas=round(float((z < 2.0 - 1e-6).mean()), 2),
            vh=pl(vh), part_loin=round(float(loin.mean()), 2),
            vz=pl(vz[vz <= 2.0 + 1e-6]) if b not in ('U-etats', 'U-tout') else pl(vz[vz < 0]), vz_mont=pl(vz[vz > 2.0 + 1e-6]),
            part_mont=round(float((vz > 2.0 + 1e-6).mean()), 2), incl=pl(incl, 0),
            vent=pl(w), sigma=pl(sp['vent_sigma'], 2), rafale=pl(raf),
            masse=pl(100 * (sp['masse'] / pn['masse'] - 1), 0), kT=pl(100 * (sp['kT_haut'] / pn['kT_haut'] - 1), 0),
            coax=pl(100 * (coax - 1), 0), cdg_lat=pl(cdg_lat, 0), cdg_z=pl(cdg_z, 0), inertie=pl(100 * (inert - 1), 0),
            tau=pl(1e3 * sp['tau_moteur'], 0), retard_moteur=pl(1e3 * sp['retard_moteur'], 0),
            servo_retard=pl(1e3 * sp['servo_retard'], 0), servo_vitesse=pl(100 * (sp['servo_vitesse_max'] / pn['servo_vitesse_max'] - 1), 0),
            soc=pl(100 * np.asarray(s['soc']), 0), gps=pl(sp['bruit_gps_h'], 1), baro=pl(sp['derive_baro'], 1),
            telemetre=pl(sp['portee_telemetre'], 0), biais=pl(sp['biais_gyro'] / pn['biais_gyro'], 1))
        out[b] = d
    # étage (modèle plan) : mêmes mesures sur les tirages du volet étage
    pe = Mo.charger()
    et = {}
    for b in Bh.BATTERIES_H:
        s0, qq, vent, raf = Bh.tirer_scenarios_h(jax.random.PRNGKey(11), 4000, b, pe)
        s0 = np.asarray(s0, dtype=float)
        qq = {k: np.asarray(v, dtype=float) for k, v in qq.items()}
        et[b] = dict(vu=b == 'vu', z=pl(s0[:, 1], 0), vz=pl(s0[:, 3], 0), x=pl(np.abs(s0[:, 0]), 0), vx=pl(np.abs(s0[:, 2]), 0),
                     theta=pl(np.degrees(np.abs(s0[:, 4])), 0), omega=pl(np.degrees(np.abs(s0[:, 5])), 1), masse=pl(s0[:, 8], -2),
                     kT=pl(100 * qq['k_T'], 0), cardan=pl(15 * qq['k_vit'], 1), tau=pl(1e3 * qq['tau_delta'], 0),
                     vent=pl(np.abs(np.asarray(vent)), 0), rafale=pl(np.abs(np.asarray(raf)[:, 2]), 0),
                     bras=pl(100 * (qq['k_l'] - 1), 0), inertie=pl(100 * (qq['k_J'] - 1), 0), aero=pl(qq['k_aero'], 2))
    et['benchmark'] = dict(vu=False, publie=True, z=[600, 600], vz=[-60, -60], x=[round(math.hypot(50, 50), 1)] * 2, vx=[round(math.hypot(10, 10), 1)] * 2,
                           masse=[4000, 4000], vent=[0, 0], source='experiences/h_benchmark.py (Lee & Lee 2023 ; Carradori 2024, tab. 2.1)')
    index['cas'] = dict(demonstrateur=out, etage=et, tirages=4000,
                        source='fusee_rl/controle/evaluation.py (tirer_scenarios) et fusee_rl/etage/batteries.py (tirer_batterie), 4 000 tirages')


# ---------------------------------------------------------------- volet validation : d'où viennent les chiffres, validation mesuré / simulé
# type de source des grandeurs du jeu provisoire (fusee_params_provisoire.json, 31 grandeurs absentes du fichier CAO + banc)
TYPE_PROVISOIRE = dict(barrowman_descente='littérature', barrowman_montee='littérature', barrowman_echelle='estimation',
                       biais_acc='fiche', biais_gyro='fiche', bruit_acc='fiche', bruit_attitude='fiche', bruit_baro='fiche', bruit_flux='estimation',
                       bruit_gps_h='fiche', bruit_gps_v='fiche', bruit_gps_vit='fiche', bruit_gyro='fiche', bruit_telemetre='fiche',
                       cardan_decalage='estimation', cd_axial_descente='estimation', courant_avionique='estimation', derive_baro='estimation',
                       periode_gps='fiche', portee_telemetre='fiche', rendement_moteur='estimation', retard_flux='estimation', retard_gps='fiche',
                       sol_c='estimation', sol_eps='calcul', sol_k='estimation', sol_mu='littérature', vent_L='littérature', vent_sigma='littérature',
                       vrs_bruit='littérature', vrs_bruit_tau='estimation')
# lien vers la donnée (chemin du dépôt) selon la grandeur, sinon selon le type de source
LIEN_CLE = {'kT_haut': 'donnees/moteur/', 'kQ_haut': 'donnees/moteur/', 'Q0_moteur': 'donnees/moteur/', 'tau_moteur': 'donnees/moteur/',
            'retard_moteur': 'donnees/moteur/', 'd0_rapport_cyclique': 'donnees/moteur/paliers_pwm_2026-10-21.csv',
            'd1_rapport_cyclique': 'donnees/moteur/paliers_pwm_2026-10-21.csv', 'u_seuil_demarrage': 'donnees/moteur/paliers_pwm_2026-10-21.csv',
            'R_moteur_eff': 'donnees/moteur/', 'K_obstruction': 'donnees/moteur/', 'J_rotor_eff_dynamique': 'donnees/moteur/',
            'kp_avance': 'donnees/pendule/', 'servo_omega': 'donnees/servo/', 'servo_tau': 'donnees/servo/', 'servo_kv': 'donnees/servo/',
            'servo_retard': 'donnees/servo/', 'aileron_cna': 'params/aero.json', 'CN_alpha_montee': 'params/aero.json',
            'CN_alpha_descente': 'params/aero.json', 'z_cp_montee': 'params/aero.json', 'z_cp_descente': 'params/aero.json'}
LIEN_TYPE = {'CAO': 'params/masses_cad.json', 'mesure pendule': 'donnees/README.md', 'fiche': 'params/fusee_params.json',
             'littérature': 'docs/modele.md', 'calcul': 'params/construire_params.py', 'estimation': 'params/fusee_params.json'}


def donnees_origines(index):
    """Toutes les constantes du simulateur avec leur origine (CAO, banc, fiche technique, littérature, calcul, estimation) :
    params/fusee_params.json (111 grandeurs, CAO + banc) puis le jeu provisoire pour les 31 qui n'y sont pas."""
    from fusee_rl import params as P
    pa, _ = P._lire(P.FICHIER_A)
    va, _ = P.adapter_a(pa)
    pb, _ = P._lire(P.FICHIER_B)

    def val(v):
        if isinstance(v, list):
            plat = np.asarray(v, dtype=float).ravel()
            return '[' + ', '.join('%.4g' % x for x in plat[:4]) + (', …' if plat.size > 4 else '') + ']'
        return '%.6g' % v if isinstance(v, (int, float)) else str(v)
    lignes = []
    for k, d in pa.items():
        t = d.get('type_source', 'estimation')
        t = 'banc' if t == 'mesure pendule' else t
        lignes.append(dict(k=k, v=val(d.get('valeur')), u=d.get('unite', ''), t=t, s=str(d.get('source', ''))[:220],
                           l=LIEN_CLE.get(k, LIEN_TYPE.get(d.get('type_source'), 'params/fusee_params.json')), f='params/fusee_params.json'))
    for k in sorted(set(pb) - set(va)):
        d = pb[k]; t = TYPE_PROVISOIRE.get(k, 'estimation')
        lignes.append(dict(k=k, v=val(d.get('valeur')), u=d.get('unite', ''), t=t, s=str(d.get('source', ''))[:220],
                           l='params/fusee_params_provisoire.json', f='params/fusee_params_provisoire.json'))
    from collections import Counter
    comptes = Counter(l['t'] for l in lignes)
    index['origines'] = dict(lignes=lignes, comptes=dict(comptes), n=len(lignes), n_cao_banc=len(pa), n_provisoire=len(lignes) - len(pa),
                             pendule=[l['k'] for l in lignes if l['t'] == 'banc'])


def donnees_validation(index):
    """Mesuré contre simulé : lâchers et prédictions (experiences/resultats_m/validation.json, experiences/m_validation.py),
    et la « réalité numérique » du simulateur (experiences/resultats_b/validation.json)."""
    f = os.path.join(RAC, 'experiences', 'resultats_m', 'validation.json')
    if not os.path.exists(f):
        raise SystemExit('experiences/resultats_m/validation.json absent : lancer python experiences/m_validation.py')
    V = json.load(open(f))
    L = V['lachers']
    out = dict(lachers=dict(n_trains=L['n_trains'], synthese=L['synthese'], courbes=L['courbes'], params_publies=L['params_publies']),
               predictions={k: {kk: r[kk] for kk in ('nom', 'fichier', 'n_departs', 'duree_s', 'horizons', 'vu_identification', 'montre')}
                            for k, r in V['predictions'].items()}, source='experiences/resultats_m/validation.json')
    B = json.load(open(os.path.join(RAC, 'experiences', 'resultats_b', 'validation.json')))
    out['numerique'] = {k: B[k] for k in ('chute_libre_err_max_m', 'energie_derive_rel_10s', 'moment_cinetique_derive_rel_10s',
                                          'quaternion_ecart_max', 'pole_instable_stationnaire', 'cardan_t90_ms')}
    # chiffres cités dans le texte
    S = L['synthese']
    rnv = [S[t]['croisee'] for t in ('petit', 'moyen', 'grand')]
    out['chiffres'] = dict(per_max=100 * max(r['ecart_periode_med'] for r in rnv),
                           rms_petit=S['petit']['croisee']['rms_deg_med'], rms_moyen=S['moyen']['croisee']['rms_deg_med'],
                           rms_grand=S['grand']['croisee']['rms_deg_med'],
                           rel_petit=100 * S['petit']['croisee']['rms_rel_med'], rel_grand=100 * S['grand']['croisee']['rms_rel_med'])
    P = V['predictions']
    out['chiffres'].update(pred_nmpc_05=P['nmpc']['horizons']['0.50']['mediane_deg'], pred_rl_05=P['rl']['horizons']['0.50']['mediane_deg'],
                           pred_nmpc_05_naif=P['nmpc']['horizons']['0.50']['naif_mediane_deg'], pred_rl_05_naif=P['rl']['horizons']['0.50']['naif_mediane_deg'])
    index['validation'] = out


def polices_css():
    """site/polices/polices.css : @font-face avec les woff2 en base64 (en file://, Chrome refuse de charger une police
    depuis un fichier voisin ; une URI data: passe partout). Archivo et Source Serif 4 : SIL Open Font License."""
    import base64
    d = os.path.join(SITE, 'polices')
    faces = (('Archivo', 'archivo-variable.woff2', 'normal', 'font-weight: 100 900; font-stretch: 62% 125%;'),
             ('Source Serif 4', 'source-serif-4-variable.woff2', 'normal', 'font-weight: 200 900;'),
             ('Source Serif 4', 'source-serif-4-variable-italique.woff2', 'italic', 'font-weight: 200 900;'))
    with open(os.path.join(d, 'polices.css'), 'w') as fh:
        fh.write('/* généré par site/construire.py depuis les woff2 de ce dossier (OFL-*.txt) */\n')
        for fam, f, st, ax in faces:
            b = base64.b64encode(open(os.path.join(d, f), 'rb').read()).decode('ascii')
            fh.write('@font-face { font-family: "%s"; src: url(data:font/woff2;base64,%s) format("woff2"); font-style: %s; %s font-display: swap; }\n'
                     % (fam, b, st, ax))


def main():
    shutil.rmtree(F_OUT, ignore_errors=True)   # plus de figures statiques sur le site (tout est dessiné depuis les données)
    tailles = {}
    index = dict(url_site=URL_SITE, url_depot=URL_DEPOT, seuils=SEUILS, methodes=list(METHODES), batteries=[], sources={})
    meta_s = os.path.join(RS, 'meta.json')
    meta = json.load(open(meta_s)) if os.path.exists(meta_s) else {}
    index['cardan'] = dict(butee_deg=meta.get('cardan_butee_deg', 19.0), commande_deg=meta.get('cardan_course_cmd_deg', 15.0),
                           vitesse_max_deg_s=meta.get('servo_vitesse_max_nominale_deg_s', 363.6))
    index['graine_test'] = meta.get('graine_test', 20261203)

    # (traces 2D des batteries du volet site : remplacées par les traces 3D, voir donnees_3d)
    # ---- horizon : succès (N = 1 000, V) + traces
    hz = []
    for N in (10, 15, 20, 25, 30, 40, 50, 60):
        nom = 'mpc' if N == 20 else 'mpc_N%d' % N
        f = os.path.join(RAC, 'experiences', 'resultats_d', 'brut', 'V__%s.npz' % nom)
        if not os.path.exists(f):   # horizons ajoutés pour le site (experiences/site_traces.py, mêmes 1 000 épisodes de V)
            f = os.path.join(R3D, 'brut', 'V__%s.npz' % nom)
        if os.path.exists(f):
            s = succes_npz(f)
            hz.append(dict(N=N, horizon_s=round(N * 0.04, 2), k=int(s.sum()), n=int(s.size), taux=float(s.mean()), ic=wilson(int(s.sum()), s.size)))
    ref = {}
    for m in ('lqr', 'cascade', 'guidage', 'amortie48'):
        f = npz_methode('V', m)
        if f:
            s = succes_npz(f)
            ref[m] = dict(taux=float(s.mean()), ic=wilson(int(s.sum()), s.size))
    index['horizon'] = dict(batterie='V', points=hz, references=ref)
    # ---- McNemar apparié (N = 1 000) et taux par batterie
    paires = (('amortie48', 'mpc'), ('amortie48', 'lqr'), ('mpc', 'lqr'), ('mpc', 'cascade'))
    stats = {}
    for bat in BATTERIES:
        brut = {m: dict(np.load(f)) for m in ('cascade', 'lqr', 'guidage', 'mpc', 'amortie48', 'ppo') if (f := npz_methode(bat, m))}
        S = {m: succes_npz_dict(d) for m, d in brut.items()}
        res = {m: _EV.resumer(d) for m, d in brut.items()}
        stats[bat] = dict(taux={m: [float(s.mean()), *wilson(int(s.sum()), s.size)] for m, s in S.items()},
                          n={m: int(s.size) for m, s in S.items()},
                          cout={m: r['J_moy'] for m, r in res.items()},
                          violation={m: r['violations']['au_moins_une'] for m, r in res.items()},
                          energie={m: r['energie_moy_J'] for m, r in res.items()},
                          classes={m: r['classes_echec'] for m, r in res.items()},
                          mcnemar=[dict(m1=a, m2=b, **dict(zip(('n12', 'n21', 'p'), mcnemar(S[a], S[b])))) for a, b in paires if a in S and b in S])
    index['stats'] = stats
    index['tableau'] = lire_tableau_final()

    # ---- borne a posteriori (volet F)
    ff = os.path.join(RAC, 'experiences', 'resultats_f', 'tableau.json')
    if os.path.exists(ff):
        F = json.load(open(ff))
        meil = {}
        for bat in BATTERIES:
            best = max(((m, v[bat]['brut']) for m, v in F['methodes'].items() if bat in v), key=lambda x: x[1])
            meil[bat] = dict(methode=best[0], taux=best[1])
        index['borne'] = dict(borne={b: {k: F['borne'][b][k] for k in ('faisables', 'impossibles', 'indetermines')} for b in BATTERIES if b in F['borne']},
                              meilleur=meil, decomposition=F['decomposition'])

    # ---- budget embarqué (G), étage (H), information (I) ; chiffres du texte (communs avec l'affiche)
    index['budget'] = section_budget(stats)
    index['etage'] = section_etage()
    index['information'] = section_information()
    index['chiffres'] = chiffres_communs()
    index['politique_graine'] = 'la 48×48 du volet apprentissage (graine 2)'
    donnees_3d(index, tailles)
    donnees_banc(index, tailles)
    donnees_modele(index)
    donnees_origines(index)
    donnees_validation(index)
    f_ppo0 = npz_methode('V', 'ppo_zero')     # PPO de zéro (volet apprentissage) : taux sur V, cité dans « Modéliser de bout en bout »
    if f_ppo0:
        s = succes_npz(f_ppo0)
        index['chiffres']['V_ppo_zero'] = fr(100 * s.mean())
    v3 = index.get('vols3d', {})
    n_tr, n_ok = sum(v['traces'] for v in v3.values()), sum(v['coherents'] for v in v3.values())
    index['chiffres']['coherence'] = ('%d des %d couples (épisode, méthode) rejoués ont la même issue que dans les campagnes à 1 000 '
                                      'épisodes (réductions GPU non déterministes).' % (n_ok, n_tr)) if n_tr else ''
    index['chiffres']['kT_e6'] = fr(index['banc']['paliers']['kT'] * 1e6, 3)
    modeles_cao(index, tailles)
    cas_batteries(index)
    dm =os.path.join(SITE, 'media')   # vidéos et images déposées (media/LISEZMOI.md) : le site ne demande que les fichiers présents
    index['media'] = {f: os.path.getsize(os.path.join(dm, f)) for f in sorted(os.listdir(dm)) if f.endswith(('.mp4', '.jpg', '.webm'))} if os.path.isdir(dm) else {}

    tailles['index.js'] = ecrire_js('index.js', 'index', index)

    # ---- QR code (paquet qrcode, sortie PNG pure par pypng)
    import qrcode
    from qrcode.image.pure import PyPNGImage
    qr = qrcode.QRCode(error_correction=qrcode.constants.ERROR_CORRECT_M, box_size=12, border=4)
    qr.add_data(URL_SITE)
    qr.make(fit=True)
    qr.make_image(image_factory=PyPNGImage).save(os.path.join(SITE, 'qr.png'))
    open(os.path.join(SITE, '.nojekyll'), 'w').close()

    polices_css()
    import remplir   # index.modele.html -> index.html (chiffres écrits dans la page, lisibles sans JavaScript)
    remplir.remplir()
    tot = sum(os.path.getsize(f) for f in glob.glob(os.path.join(SITE, '**', '*'), recursive=True) if os.path.isfile(f))
    for k, v in sorted(tailles.items()):
        print('%-20s %7.0f ko' % (k, v / 1024))
    print('site/ au total : %.1f Mo (QR -> %s)' % (tot / 1e6, URL_SITE))


if __name__ == '__main__':
    if '--url-site' in sys.argv:          # URL du site (celle du code QR)
        print(URL_SITE)
    else:
        main()
