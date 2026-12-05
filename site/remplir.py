#!/usr/bin/env python3
"""Remplit les modèles de la page avec les chiffres de site/donnees/index.js (écrits par construire.py), dans les deux langues :

  site/index.modele.html    -> site/index.html      (français : virgule décimale, espace fine des milliers, « 92,3 % »)
  site/index.modele.en.html -> site/index.en.html   (anglais : point décimal, virgule des milliers « 1,000 », « 92.3% »)

  python3 site/remplir.py              construit les deux pages (l'anglaise seulement si son modèle existe ; appelé par construire.py)
  python3 site/remplir.py --lang en    une seule langue (fr | en)
  python3 site/remplir.py --verifier   contrôle : aucun {{ restant, même nombre d'emplacements résolus dans les deux pages

Syntaxe des modèles (identique dans les deux langues) : {{cle}} = index.chiffres[cle] (chiffres communs avec l'affiche), {{url_site}},
{{url_depot}}, {{v:chemin}} = chaîne de l'index telle quelle, {{n:chemin.vers.valeur:format}} = valeur numérique de l'index
(format : pct1 = pourcentage à 1 décimale, pct0, f1, f2, f0, e3, ms0, deg1, spct1 ; préfixe t = TeX).
Le signe « % » est écrit dans le modèle, après le placeholder (« {{n:…:pct1}} % » en français, « {{n:…:pct1}}% » en anglais) :
les formats pct ne produisent que le nombre, dans l'écriture de la langue.
Une clé absente fait échouer la construction (aucun chiffre manquant sur la page).

Page anglaise : les valeurs texte déjà formatées à la française (index.chiffres, {{v:…}} : « 92,9 », « 3 891 », « 92,1 ± 0,1 ») sont
réécrites à l'anglaise (point décimal, virgule des milliers) ; les placeholders dont le nom figure dans site/i18n/chaines_en.json
(phrases françaises générées, ex. {{coherence}}) prennent la chaîne anglaise de ce fichier (les clés commençant par « _ » sont des
commentaires). Les URL ne sont jamais touchées."""
import json, math, os, re, sys
from decimal import Decimal, ROUND_HALF_UP

SITE = os.path.dirname(os.path.abspath(__file__))
MODELES = {'fr': ('index.modele.html', 'index.html'), 'en': ('index.modele.en.html', 'index.en.html')}
CHAINES_EN = os.path.join(SITE, 'i18n', 'chaines_en.json')
FINE = ' '   # espace fine insécable (milliers, avant %), français seulement


def nombre(x, nd=1, lang='fr'):
    """Nombre décimal dans l'écriture de la langue : 1 234,5 (fr, espace fine) ou 1,234.5 (en) ; signe « − »."""
    s = str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))
    ent, _, dec = s.partition('.')
    neg = ent.startswith('-')
    ent = ent.lstrip('-')
    ent = re.sub(r'(?<=\d)(?=(\d{3})+$)', ',' if lang == 'en' else ' ', ent)
    return ('−' if neg else '') + ent + ((('.' if lang == 'en' else ',') + dec) if dec else '')


def fr(x, nd=1):
    """Compatibilité : écriture française (espace ordinaire des milliers, remplacée par l'espace fine à la fin)."""
    return nombre(x, nd, 'fr')


SUP = str.maketrans('-0123456789', '⁻⁰¹²³⁴⁵⁶⁷⁸⁹')


def sci(x, nd, tex=False, lang='fr'):
    """Notation scientifique : 1,57·10⁻⁶ (fr) ou 1.57·10⁻⁶ (en) en texte ; 1{,}57\\cdot 10^{-6} ou 1.57\\cdot 10^{-6} en TeX ;
    nd chiffres significatifs."""
    if x == 0:
        return '0'
    e = int(math.floor(math.log10(abs(x))))
    m = x / 10 ** e
    if round(abs(m), nd - 1) >= 10:
        m, e = m / 10, e + 1
    ms = nombre(m, nd - 1, lang)
    if tex:
        ms = ms.replace(',', '{,}').replace('−', '-')
    if e == 0:
        return ms
    if tex:
        return '%s\\cdot 10^{%d}' % (ms, e)
    return '%s·10%s' % (ms, str(e).translate(SUP))


def formater(v, fmt, lang='fr'):
    """Formats de {{n:chemin:format}} : pct0/pct1 (fraction -> %, nombre seul), f0-f3 (décimales), e2/e3 (scientifique, chiffres
    significatifs), ms0/ms1 (s -> ms), deg0-deg2 (rad -> °), spct0/spct1 (fraction -> % signé) ; préfixe t = version TeX
    (virgule décimale {,} en français, ex. tf2, te3, tms0, tdeg1)."""
    tex = fmt.startswith('t') and fmt[1:2] in ('f', 'e', 'm', 'd', 'p')
    f = fmt[1:] if tex else fmt
    nom, nd = f.rstrip('0123456789'), int(f[len(f.rstrip('0123456789')):] or 0)
    if nom == 'e':
        return sci(v, nd, tex, lang)
    x = dict(pct=100 * v, spct=100 * v, f=v, ms=1e3 * v, deg=math.degrees(v))[nom]
    s = nombre(x, nd, lang)
    if nom == 'spct' and x > 0:
        s = '+' + s
    if tex:
        s = s.replace(',', '{,}').replace('−', '-').replace(' ', '\\,')
    return s


def en_texte(s):
    """Chaîne de données écrite à la française -> anglaise : virgule décimale -> point, séparateur des milliers -> virgule."""
    s = str(s)
    s = re.sub(r'(?<=\d),(?=\d)', '.', s)
    s = re.sub(r'(?<=\d)[   ](?=\d{3}(?!\d))', ',', s)
    return s


def lire_json_js(fichier):
    t = open(fichier, encoding='utf-8').read()
    return json.loads(t[t.index('=', t.index(']')) + 1:].rstrip().rstrip(';'))


def lire_index():
    return lire_json_js(os.path.join(SITE, 'donnees', 'index.js'))


def lire_chaines_en():
    if not os.path.exists(CHAINES_EN):
        return {}
    d = json.load(open(CHAINES_EN, encoding='utf-8'))
    return {k: v for k, v in d.items() if not k.startswith('_')}


def valeur(I, chemin):
    v = I
    for k in chemin.split('.'):
        v = v[int(k)] if isinstance(v, list) else v[k]
    return v


def remplir_langue(lang, I=None):
    """Construit la page d'une langue ; renvoie (nombre d'emplacements du modèle, fichier écrit)."""
    I = I or lire_index()
    modele, sortie = MODELES[lang]
    ch = dict(I['chiffres'], url_site=I['url_site'], url_depot=I['url_depot'])
    en = lang == 'en'
    chaines_en = lire_chaines_en() if en else {}
    manquants = []

    def texte(cle, v):
        """Valeur texte d'un placeholder : telle quelle en français ; en anglais, chaîne de chaines_en.json ou nombres réécrits."""
        if not en or cle.startswith('url_'):
            return str(v)
        if cle in chaines_en:
            return chaines_en[cle]
        return en_texte(v)

    def rempl(m):
        cle = m.group(1)
        if cle.startswith('v:'):
            try:
                return texte(cle, valeur(I, cle[2:]))
            except (KeyError, IndexError, TypeError):
                manquants.append(cle); return '?'
        if cle.startswith('n:'):
            _, chemin, fmt = cle.split(':')
            try:
                v = valeur(I, chemin)
            except (KeyError, IndexError, TypeError):
                manquants.append(cle); return '?'
            return formater(v, fmt, lang)
        if cle not in ch:
            manquants.append(cle); return '?'
        return texte(cle, ch[cle])
    src = open(os.path.join(SITE, modele), encoding='utf-8').read()
    out = re.sub(r'\{\{([^}]+)\}\}', rempl, src)
    if not en:
        out = re.sub(r'(?<=\d) (?=\d{3}(?!\d))', FINE, out)   # « 1 000 », « 3 891 » : jamais coupés en fin de ligne
    if manquants:
        sys.exit('remplir.py (%s) : clés absentes : %s' % (lang, ', '.join(sorted(set(manquants)))))
    open(os.path.join(SITE, sortie), 'w', encoding='utf-8').write(out)
    n = len(re.findall(r'\{\{', src))
    print('%s rempli (%d emplacements)' % (sortie, n))
    return n, sortie


def langues_disponibles():
    return [l for l in ('fr', 'en') if os.path.exists(os.path.join(SITE, MODELES[l][0]))]


def remplir(lang=None):
    """lang : 'fr', 'en' ou None = toutes les langues dont le modèle existe (le français est obligatoire)."""
    I = lire_index()
    langues = [lang] if lang else langues_disponibles()
    if 'fr' not in langues_disponibles():
        sys.exit('remplir.py : index.modele.html absent')
    for l in langues:
        if not os.path.exists(os.path.join(SITE, MODELES[l][0])):
            sys.exit('remplir.py : modèle absent pour la langue %s (%s)' % (l, MODELES[l][0]))
        remplir_langue(l, I)


def verifier():
    """Contrôle des deux pages : même nombre d'emplacements résolus, aucun {{ ou }} restant, aucun « ? » de chiffre manquant,
    mêmes clés de placeholders dans les deux modèles (les écarts sont listés). Code de sortie 0 si tout va bien."""
    ok = True
    comptes, cles = {}, {}
    for l in ('fr', 'en'):
        modele, sortie = MODELES[l]
        pm, ps = os.path.join(SITE, modele), os.path.join(SITE, sortie)
        if not os.path.exists(pm):
            print('%s : modèle %s absent' % (l, modele)); ok = False; continue
        if not os.path.exists(ps):
            print('%s : page %s absente (lancer remplir.py)' % (l, sortie)); ok = False; continue
        src = open(pm, encoding='utf-8').read()
        page = open(ps, encoding='utf-8').read()
        comptes[l] = len(re.findall(r'\{\{[^}]+\}\}', src))
        cles[l] = set(re.findall(r'\{\{([^}]+)\}\}', src))
        restes = re.findall(r'\{\{[^}]+\}\}', page)   # même motif que le remplacement (les accolades des formules TeX ne comptent pas)
        if restes:
            print('%s : %d emplacements non résolus dans %s : %s' % (l, len(restes), sortie, ', '.join(restes[:5]))); ok = False
        print('%s : %d emplacements dans %s -> %s' % (l, comptes[l], modele, sortie))
    if len(comptes) == 2:
        if comptes['fr'] != comptes['en']:
            print('ÉCART : %d emplacements en français, %d en anglais' % (comptes['fr'], comptes['en'])); ok = False
        for a, b in (('fr', 'en'), ('en', 'fr')):
            d = sorted(cles[a] - cles[b])
            if d:
                print('clés présentes en %s seulement : %s' % (a, ', '.join(d)))
                ok = False
        if ok:
            print('OK : %d emplacements résolus dans chaque page, mêmes clés, aucun {{ restant' % comptes['fr'])
    return ok


if __name__ == '__main__':
    args = sys.argv[1:]
    if '--verifier' in args:
        sys.exit(0 if verifier() else 1)
    lang = None
    if '--lang' in args:
        lang = args[args.index('--lang') + 1]
        if lang not in MODELES:
            sys.exit('remplir.py : --lang fr | en')
    remplir(lang)
