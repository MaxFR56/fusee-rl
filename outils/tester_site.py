#!/usr/bin/env python3
"""Teste le site d'une page (site/) de bout en bout dans un Chromium headless séparé (WebGL logiciel).

  PYTHONPATH="$PWTEST" .venv/bin/python outils/tester_site.py [--captures DOSSIER] [--rapide]

Ouvre site/index.html (ou --page index.en.html) en http (serveur local) puis en file://, sur bureau (1440 × 900) et téléphone (390 × 844) ;
parcourt les interactions (héros 3D, vols rejoués, grandeurs des résultats, horizon, grille cardan × vent, retard de
calcul, échecs rejoués, étage, CAO, journal du pendule) ; échoue s'il y a une erreur console, une exception JS, une
requête hors du site, une image cassée, un graphique vide, un débordement horizontal sur téléphone ou un « ? » de
chiffre manquant. Le parcours est fait dans les deux thèmes (clair, sombre : prefers-color-scheme du contexte) ; il vérifie
la bascule de thème (mémorisée), le panneau de détails des listes de cas (survol, clavier), l'en-tête du panneau du héros. Captures de chaque section si --captures. Paquet playwright hors du dépôt (PWTEST) ; Chromium
installé par playwright (ou variable CHROME).
"""
import argparse, functools, glob, http.server, os, sys, threading, time

from playwright.sync_api import sync_playwright

SITE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'site')
CHROME = os.environ.get('CHROME') or (sorted(glob.glob(os.path.expanduser('~/.cache/ms-playwright/chromium-*/chrome-linux*/chrome'))) or [None])[-1]
BENINS = ('GL Driver Message', 'willReadFrequently', 'GPU stall', 'Automatic fallback to software WebGL', 'GroupMarkerNotSet',
          'WebGL: INVALID_ENUM', 'swiftshader', 'SwiftShader', 'ReadPixels')
SECTIONS = ['heros', 'resume', 'probleme', 'engin', 'modele', 'dynamique', 'origines', 'methode', 'vols', 'resultats', 'horizon', 'cardan',
            'calcul', 'pourquoi', 'etage', 'banc', 'realite', 'demonstrateur', 'verification', 'limites', 'reproduire']


class Silencieux(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


def serveur():
    s = http.server.ThreadingHTTPServer(('127.0.0.1', 0), functools.partial(Silencieux, directory=SITE))
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s


def choisir(page, hote, i):
    """Liste de cas maison (js/cas.js) : ouvrir, choisir l'option i (clic)."""
    page.click(hote + ' .lc-bouton')
    page.locator(hote + ' [role=option]').nth(i).click()


def options(page, hote):
    return page.locator(hote + ' [role=option]').count()


def verifier_liste(page, hote, bilan):
    """Survol d'un cas -> panneau de détails visible et rempli ; clavier : ↓ change l'option active et le panneau ; Échap ferme."""
    page.click(hote + ' .lc-bouton')
    assert page.get_attribute(hote + ' .lc-bouton', 'aria-expanded') == 'true', 'liste %s : ne s\'ouvre pas' % hote
    n = options(page, hote)
    page.locator(hote + ' [role=option]').nth(min(n - 1, 1)).hover(); page.wait_for_timeout(150)
    det = page.locator(hote + ' .lc-details')
    assert det.is_visible() and ('Pourquoi ce cas' in det.inner_text() or 'Why this case' in det.inner_text()), 'liste %s : panneau de détails absent au survol' % hote
    t1 = det.inner_text()
    page.focus(hote + ' .lc-bouton')
    a1 = page.get_attribute(hote + ' .lc-bouton', 'aria-activedescendant')
    page.keyboard.press('End'); page.wait_for_timeout(100)
    a2 = page.get_attribute(hote + ' .lc-bouton', 'aria-activedescendant')
    assert a1 != a2 and det.inner_text() != t1, 'liste %s : le clavier ne déplace pas l\'option active' % hote
    page.keyboard.press('Escape'); page.wait_for_timeout(100)
    assert page.get_attribute(hote + ' .lc-bouton', 'aria-expanded') == 'false', 'liste %s : Échap ne ferme pas' % hote
    bilan.setdefault('listes', []).append(hote)


def parcourir(nav, url, base, vue, captures, tag, rapide, theme='clair'):
    ctx = nav.new_context(viewport=vue, device_scale_factor=1 if vue['width'] > 800 else 2, reduced_motion='no-preference',
                          color_scheme='dark' if theme == 'sombre' else 'light')
    page = ctx.new_page()
    page.set_default_timeout(90000)   # machine parfois chargée par les campagnes GPU/CPU voisines
    erreurs, externes = [], []
    page.on('console', lambda m: erreurs.append('console.%s : %s' % (m.type, m.text)) if m.type in ('error', 'warning') and not any(b in m.text for b in BENINS) else None)
    page.on('pageerror', lambda e: erreurs.append('exception : %s' % e))
    page.on('request', lambda r: externes.append(r.url) if not (r.url.startswith(base) or r.url.startswith('data:') or r.url.startswith('blob:')) else None)
    page.on('requestfailed', lambda r: erreurs.append('requête échouée : %s' % r.url) if not r.url.split('?')[0].endswith(('.mp4', '.jpg')) else None)
    t0 = time.time()
    page.goto(url, wait_until='load', timeout=600000)
    page.wait_for_function('document.querySelector("#heros-hud [data-h=t]").textContent.includes("s")', timeout=300000)
    page.wait_for_timeout(2500)
    bilan = {'chargement_s': round(time.time() - t0, 1)}
    n = 0
    # thème : suit prefers-color-scheme, puis la bascule (mémorisée dans localStorage, relue au rechargement)
    assert page.get_attribute('html', 'data-theme') == theme, 'thème initial %s au lieu de %s' % (page.get_attribute('html', 'data-theme'), theme)
    fond0 = page.evaluate('getComputedStyle(document.body).backgroundColor')
    page.click('#bascule-theme'); page.wait_for_timeout(300)
    autre = 'clair' if theme == 'sombre' else 'sombre'
    assert page.get_attribute('html', 'data-theme') == autre, 'la bascule ne change pas le thème'
    assert page.evaluate('getComputedStyle(document.body).backgroundColor') != fond0, 'la bascule ne change pas le fond'
    assert page.evaluate('localStorage.getItem("fusee-theme")') == autre, 'choix de thème non mémorisé'
    page.click('#bascule-theme'); page.wait_for_timeout(300)
    assert page.get_attribute('html', 'data-theme') == theme and page.evaluate('localStorage.getItem("fusee-theme")') == theme
    n += 2
    if captures:
        page.screenshot(path=os.path.join(captures, '%s_00_heros.png' % tag))
        page.wait_for_timeout(9000)
        page.screenshot(path=os.path.join(captures, '%s_00b_heros_toucher.png' % tag))
    # héros : légende des contrôleurs (survol = isoler, clic = suivre), étiquettes 3D, vols
    assert page.locator('#heros-methodes .item').count() == 4, 'légende du héros incomplète'
    assert page.locator('#heros .etiq3d').count() >= 2, 'étiquettes 3D absentes dans le héros'
    page.hover('#heros-methodes .item >> nth=1'); page.wait_for_timeout(250)
    assert page.locator('#heros .etiq3d.estompe').count() >= 1, 'le survol de la légende n\'estompe pas les autres contrôleurs'
    page.mouse.move(5, 5)
    for b in page.locator('#heros-methodes .item').all():
        b.click(); n += 1; page.wait_for_timeout(300)
        nom = b.locator('b').inner_text()
        assert page.inner_text('#heros-hud .hud-qui b') == nom, 'le panneau du héros ne nomme pas la fusée suivie (%s)' % nom
    page.locator('#heros-methodes .item').first.click(); page.wait_for_timeout(200)
    assert page.locator('#heros-hud .hud-aide').is_visible(), 'indication « cliquez une fusée » absente'
    verifier_liste(page, '#heros-vol', bilan)
    if captures:
        page.click('#heros-vol .lc-bouton'); page.locator('#heros-vol [role=option]').nth(min(options(page, '#heros-vol') - 1, 30)).hover(); page.wait_for_timeout(300)
        page.screenshot(path=os.path.join(captures, '%s_00c_heros_liste.png' % tag))
        page.keyboard.press('Escape')
    nv = options(page, '#heros-vol')
    for v in (range(nv) if not rapide else range(2)):
        choisir(page, '#heros-vol', v); n += 1; page.wait_for_timeout(250)
    page.click('#heros-fantomes'); page.click('#heros-fantomes'); page.click('#heros-vitesse'); page.click('#heros-rejouer'); n += 4
    # chaque section : défiler, attendre le chargement paresseux, capturer
    for i, s in enumerate(SECTIONS[1:], 1):
        page.locator('#' + s).scroll_into_view_if_needed()
        page.wait_for_timeout(1800 if s in ('engin', 'vols', 'banc', 'pourquoi', 'cardan', 'horizon', 'etage', 'dynamique', 'origines', 'realite') else 500)
        if s == 'vols':
            page.wait_for_function('document.querySelectorAll("#vols-tuiles .tuile").length > 0', timeout=30000)
            verifier_liste(page, '#vols-bat', bilan); verifier_liste(page, '#vols-ep', bilan)
            for b in range(options(page, '#vols-bat'))[: (2 if rapide else 99)]:
                choisir(page, '#vols-bat', b); n += 1; page.wait_for_timeout(500)
                for e in range(options(page, '#vols-ep'))[: (1 if rapide else 99)]:
                    choisir(page, '#vols-ep', e); n += 1; page.wait_for_timeout(250)
            choisir(page, '#vols-bat', page.eval_on_selector_all('#vols-bat [role=option]', 'os => os.findIndex(o => o.dataset.v === "V")')); page.wait_for_timeout(600)
            page.select_option('#vols-principal', 'mpc'); page.wait_for_timeout(1500); n += 2
        if s == 'probleme':
            assert page.locator('#schema-systeme svg *').count() > 80, 'schéma du système vide'
            page.hover('#schema-systeme'); page.wait_for_timeout(900); n += 1
        if s == 'vols':
            page.hover('#vols-legende .item >> nth=1'); page.wait_for_timeout(200)
            page.locator('#vols-legende .item').nth(0).click(); n += 2; page.wait_for_timeout(800)
            assert page.locator('#vols .etiq3d').count() >= 3, 'étiquettes 3D absentes dans « Rejouer un vol »'
        if s == 'resultats':
            for b in page.locator('#resultats [data-g]').all():
                b.click(); n += 1; page.wait_for_timeout(150)
            page.locator('#resultats [data-g]').first.click()
            assert page.locator('#g-resultats rect').count() > 30, 'graphique des résultats vide'
        if s == 'horizon':
            for k in range(5):
                page.fill('#hz-curseur', str(k)); page.dispatch_event('#hz-curseur', 'input'); n += 1; page.wait_for_timeout(150)
            page.fill('#hz-curseur', '1'); page.dispatch_event('#hz-curseur', 'input'); page.wait_for_timeout(2500)
        if s == 'cardan':
            page.wait_for_function('document.querySelectorAll("#g-grille rect").length > 20', timeout=30000)
            for k in range(4):
                page.fill('#gr-w', str(k)); page.dispatch_event('#gr-w', 'input'); n += 1; page.wait_for_timeout(120)
            page.locator('#g-grille rect[role=button]').nth(5).click(); n += 1; page.wait_for_timeout(2500)
        if s == 'calcul':
            for k in range(5):
                page.fill('#lat-curseur', str(k)); page.dispatch_event('#lat-curseur', 'input'); n += 1
            page.locator('#calcul [data-lb]').nth(1).click(); page.locator('#calcul [data-lb]').nth(0).click(); n += 2
        if s == 'pourquoi':
            page.wait_for_function('document.querySelectorAll("#echecs-choix button").length > 0', timeout=30000)
            for b in page.locator('#echecs-choix button').all():
                b.click(); n += 1; page.wait_for_timeout(600)
            page.locator('#echecs-choix button').nth(1).click(); page.wait_for_timeout(2500)
        if s == 'etage':
            verifier_liste(page, '#et-cas', bilan)
            for v in range(options(page, '#et-cas')):
                choisir(page, '#et-cas', v); n += 1; page.wait_for_timeout(120)
            choisir(page, '#et-cas', 0); page.wait_for_timeout(200); page.click('#et-jouer'); page.wait_for_timeout(3000)
        if s == 'engin' and page.locator('#cao-fusee-pieces button').count():
            page.fill('#cao-fusee-eclate', '0.6'); page.dispatch_event('#cao-fusee-eclate', 'input')
            page.locator('#cao-fusee-pieces button').nth(2).click(); n += 2; page.wait_for_timeout(500)
        if s == 'banc':
            page.wait_for_function('document.querySelectorAll("#banc .formule").length > 0 && document.querySelectorAll("#banc .formule:not([data-rendu])").length === 0', timeout=30000)
            assert page.locator('#banc .katex-error').count() == 0, 'formule KaTeX en erreur'
            assert page.locator('#tab-recalcul tbody tr').count() >= 5, 'tableau des constantes recalculées vide'
            if page.locator('#pend-journal option').count():
                page.click('#pend-jouer'); n += 1; page.wait_for_timeout(2500)
            # journal réel du banc : trois bandes, toutes les données dans leurs axes, rien hors du conteneur
            for o in range(page.locator('#pend-journal option').count()):
                page.select_option('#pend-journal', index=o); page.wait_for_timeout(400); n += 1
                assert page.locator('#g-pendule-journal .jp-bande svg').count() == 3, 'journal du banc : trois bandes attendues'
                assert page.get_attribute('#g-pendule-journal', 'data-dans-les-axes') == 'true', 'journal du banc : données hors des axes'
                ok = page.evaluate("""() => { const h = document.querySelector('#g-pendule-journal').getBoundingClientRect();
                  return Array.from(document.querySelectorAll('#g-pendule-journal svg')).every(s => { const r = s.getBoundingClientRect(); return r.left >= h.left - 1 && r.right <= h.right + 1 && r.width > 250; }); }""")
                assert ok, 'journal du banc : graphique plus large que son conteneur'
            page.select_option('#pend-journal', index=0)
        if s == 'dynamique':   # volet validation : équations KaTeX rendues, figure de corps libre dessinée
            page.wait_for_function('document.querySelectorAll("#dynamique .formule").length >= 5 && document.querySelectorAll("#dynamique .formule:not([data-rendu])").length === 0', timeout=60000)
            assert page.locator('#dynamique .katex-error').count() == 0, 'formule KaTeX en erreur (dynamique)'
            assert page.locator('#corps-libre svg line').count() > 30 and page.locator('#corps-libre svg text').count() > 20, 'figure de corps libre vide'
            r = page.evaluate('() => { const h = document.querySelector("#corps-libre").getBoundingClientRect(), s = document.querySelector("#corps-libre svg").getBoundingClientRect(); return s.right <= h.right + 1 && s.width > 200; }')
            assert r, 'figure de corps libre hors de son cadre'
        if s == 'origines':
            page.wait_for_function('document.querySelectorAll("#tab-origines tbody tr").length > 100', timeout=60000)
            assert page.locator('#g-origines svg rect').count() >= 5, 'barre des origines vide'
            ntot = page.locator('#tab-origines tbody tr').count()
            page.locator('#origines-filtres button[data-orig="banc"]').click(); page.wait_for_timeout(200); n += 1
            nb = page.locator('#tab-origines tbody tr').count()
            assert 0 < nb < ntot and page.locator('#tab-origines tbody .src.banc').count() == nb, 'filtre des origines inopérant'
            assert page.locator('#fil-liste li').count() == nb, 'liste des constantes issues du banc incomplète'
            page.locator('#origines-filtres button[data-orig="tout"]').click(); n += 1
        if s == 'realite':
            page.wait_for_function('document.querySelectorAll("#tab-lachers tbody tr").length === 3', timeout=60000)
            for g in ('#g-lacher-petit', '#g-lacher-moyen', '#g-lacher-grand', '#g-prediction'):
                assert page.locator(g + ' svg circle').count() > 50 and page.locator(g + ' svg path').count() >= 1, 'graphique %s vide' % g
            assert page.locator('#tab-predictions tbody tr').count() >= 6 and page.locator('#tab-bilan tbody tr').count() >= 6, 'tableaux de validation vides'
            assert page.locator('#tab-numerique tbody tr').count() >= 5, 'tableau de la réalité numérique vide'
            assert page.locator('#realite .katex-error').count() == 0, 'formule KaTeX en erreur (réalité)'
        if s == 'engin' and page.locator('#cao-fusee-pieces button').count():
            page.click('#cao-fusee-realiste'); n += 1
            page.wait_for_function('document.querySelector("#cao-fusee-rendu").textContent.length > 30 && !document.querySelector("#cao-fusee-realiste").disabled', timeout=60000)
            bilan['rendu_realiste'] = page.inner_text('#cao-fusee-rendu')
            if page.get_attribute('#cao-fusee-realiste', 'aria-pressed') == 'true':
                page.click('#cao-fusee-realiste'); page.wait_for_timeout(300)
        if captures:   # la section entière, pour la relecture ; découpée en écrans si elle est très haute
            boite = page.evaluate('(id) => { const r = document.getElementById(id).getBoundingClientRect(); return [r.top + scrollY, r.height]; }', s)
            if boite[1] < 2.5 * vue['height']:
                page.locator('#' + s).screenshot(path=os.path.join(captures, '%s_%02d_%s.png' % (tag, i, s)))
            else:
                for k, y in enumerate(range(int(boite[0]), int(boite[0] + boite[1]), vue['height'] - 60)):
                    page.evaluate('(y) => window.scrollTo(0, y)', y); page.wait_for_timeout(700)
                    page.screenshot(path=os.path.join(captures, '%s_%02d_%s_%d.png' % (tag, i, s, k)))
    # contrôles
    vides = page.evaluate('''() => Array.from(document.querySelectorAll('[id^="g-"]')).filter(e => !e.querySelector('svg, canvas, img, video, .absente')).map(e => e.id)''')
    cassees = page.evaluate('() => Array.from(document.images).filter(i => i.complete && i.naturalWidth === 0).map(i => i.src)')
    deborde = page.evaluate('() => document.documentElement.scrollWidth > window.innerWidth + 1')
    larges = page.evaluate('''() => deborde = Array.from(document.querySelectorAll('body *')).filter(e => { const r = e.getBoundingClientRect(); if (!(r.right > window.innerWidth + 1 && r.width > 0 && getComputedStyle(e).position !== 'fixed')) return false; for (let a = e.parentElement; a; a = a.parentElement) { const o = getComputedStyle(a).overflowX; if (o === 'auto' || o === 'hidden' || o === 'scroll') return false; } return true; }).slice(0, 6).map(e => e.tagName + '#' + e.id + '.' + e.className + ' ' + Math.round(e.getBoundingClientRect().right))''') if deborde else []
    texte = page.inner_text('main')
    bilan.update(interactions=n, larges=larges, erreurs=erreurs, externes=sorted(set(externes)), vides=vides, cassees=cassees, deborde=deborde,
                 points_interrogation=texte.count(' ? ') + texte.count('(?)'))
    if captures and vue['width'] > 800 and not rapide:
        page.goto(url + ('&' if '?' in url else '?') + 'realiste=force', wait_until='load')
        page.locator('#engin').scroll_into_view_if_needed(); page.wait_for_timeout(2500)
        page.fill('#cao-fusee-eclate', '0.45'); page.dispatch_event('#cao-fusee-eclate', 'input')
        page.click('#cao-fusee-realiste')
        try:   # capture seulement (rendu logiciel très lent si la machine est chargée) : ne fait pas échouer le test
            page.wait_for_function('document.querySelector("#cao-fusee-realiste").getAttribute("aria-pressed") === "true"', timeout=300000)
            page.wait_for_timeout(4000)
            page.locator('#cao-fusee').screenshot(path=os.path.join(captures, '%s_%s_realiste.png' % (tag, 'engin')))
        except Exception as e:
            bilan['capture_realiste'] = 'non faite : %s' % str(e).splitlines()[0]
    bilan['erreurs'] = erreurs
    ctx.close()
    return bilan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--captures', default=None)
    ap.add_argument('--rapide', action='store_true')
    ap.add_argument('--modes', default='http,file')
    ap.add_argument('--page', default='index.html')   # index.html (FR) ou index.en.html (EN)
    ap.add_argument('--themes', default='clair,sombre')
    a = ap.parse_args()
    if a.captures:
        os.makedirs(a.captures, exist_ok=True)
    s = serveur()
    base_http = 'http://127.0.0.1:%d/' % s.server_address[1]
    echec = False
    with sync_playwright() as p:
        nav = p.chromium.launch(executable_path=CHROME, headless=True, args=['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'])
        for mode in a.modes.split(','):
            url, base = (base_http + a.page, base_http) if mode == 'http' else ('file://' + os.path.join(SITE, a.page), 'file://' + SITE)
            for theme in a.themes.split(','):
                for nom, vue in (('bureau', dict(width=1440, height=900)), ('telephone', dict(width=390, height=844))):
                    if mode == 'file' and nom == 'telephone' and a.rapide:
                        continue
                    try:
                        b = parcourir(nav, url, base, vue, a.captures if mode == 'http' else None, theme + '_' + nom, a.rapide, theme)
                    except AssertionError as e:
                        b = {'erreurs': ['assertion : %s' % e], 'externes': [], 'vides': [], 'cassees': [], 'deborde': False, 'points_interrogation': 0}
                    ok = not (b['erreurs'] or b['externes'] or b['vides'] or b['cassees'] or (b['deborde'] and nom == 'telephone') or b['points_interrogation'])
                    echec |= not ok
                    print('%-5s %-6s %-9s %s  %s' % (mode, theme, nom, 'OK ' if ok else 'ÉCHEC', b), flush=True)
        nav.close()
    sys.exit(1 if echec else 0)


if __name__ == '__main__':
    main()
