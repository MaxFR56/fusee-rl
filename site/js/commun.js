/* Outils communs du site : chargement des données (balises <script>, marche aussi en file://), décodage des traces,
   format des nombres selon la langue (js/i18n.js : LANG, T), couleurs des méthodes. Aucune requête hors du site. */
(function () {
  'use strict';
  const C = {};
  window.COMMUN = C;

  C.reduit = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  C.I = (window.SITE && window.SITE.index) || null;

  // ---------------------------------------------------------------- langue : js/i18n.js (LANG, T, T_html) ; repli identité s'il n'est pas chargé
  if (typeof window.T !== 'function') {
    window.LANG = String(document.documentElement.getAttribute('lang') || 'fr').toLowerCase().slice(0, 2) === 'en' ? 'en' : 'fr';
    window.T = (s, p) => (p ? String(s).replace(/\{(\w+)\}/g, (m, k) => (Object.prototype.hasOwnProperty.call(p, k) ? String(p[k]) : m)) : s);
    window.T.manquants = () => [];
    window.T_html = h => h;
  }
  const T = (s, p) => window.T(s, p);
  C.EN = window.LANG === 'en';
  // table de libellés lue à travers T : la traduction se fait à la lecture (identité en français)
  const tableT = o => { const r = {}; Object.keys(o).forEach(k => Object.defineProperty(r, k, { enumerable: true, get: () => T(o[k]) })); return r; };

  // ---------------------------------------------------------------- méthodes : noms et couleurs (DESIGN.md)
  // c : couleur sur fond clair (graphiques) ; c3 : couleur dans la 3D (ciel sombre) ; trait : style de traînée dans la 3D
  // (largeur en px, tirets en mètres, halo) ; phrase : ce qu'est la méthode, en une phrase (légendes du héros et des vols).
  C.METH = {
    amortie48: { nom: 'Politique apprise', court: 'Politique', c: '#B07A1F', c3: '#F2B544', trait: { l: 4.5, halo: true },
      desc: 'réseau 48×48 qui imite le MPC (DAgger)', phrase: 'petit réseau de neurones entraîné à imiter le MPC ; 0,17 ms par décision.' },
    mpc: { nom: 'MPC (iLQR)', court: 'MPC', c: '#2156F2', c3: '#6F97FF', trait: { l: 4 },
      desc: 'commande prédictive, horizon 0,8 s', phrase: 'recalcule 25 fois par seconde la meilleure commande pour les 0,8 s à venir.' },
    ppo: { nom: 'PPO affiné', court: 'PPO', c: '#6A47C2', c3: '#B49BFF', trait: { l: 2.5, tirets: [0.9, 0.25] },
      desc: 'politique affinée par apprentissage par renforcement', phrase: 'la politique apprise, affinée ensuite par apprentissage par renforcement.' },
    lqr: { nom: 'LQR', court: 'LQR', c: '#5F6878', c3: '#E4E9F2', trait: { l: 3, tirets: [0.45, 0.3] },
      desc: 'régulateur linéaire quadratique', phrase: 'retour d\'état linéaire réglé autour du vol stationnaire ; ne regarde pas devant.' },
    cascade: { nom: 'PID en cascade', court: 'PID', c: '#2B8A80', c3: '#57D6C6', trait: { l: 3.5, tirets: [0.07, 0.2] },
      desc: 'PID position → attitude → cardan', phrase: 'trois boucles imbriquées : position, puis attitude, puis cardan.' },
    guidage: { nom: 'Guidage ZEM/ZEV', court: 'ZEM/ZEV', c: '#A3547F', c3: '#EE9DCB', trait: { l: 2.5, tirets: [0.25, 0.12] },
      desc: 'guidage à erreur nulle (D\'Souza 1997)', phrase: 'guidage publié qui annule les erreurs finales de position et de vitesse (D\'Souza 1997).' },
    mpc_etat_vrai: { nom: 'MPC avec l\'état vrai', court: 'MPC état vrai', c: '#2E9E6A', c3: '#7FE0A8', trait: { l: 3.5, tirets: [0.3, 0.15] },
      desc: 'même MPC, sans estimateur', phrase: 'le même MPC, à qui l\'on donne l\'état exact au lieu de l\'estimation.' }
  };
  // libellés (nom, court, desc, phrase) traduits à la lecture ; les couleurs et traits restent tels quels
  Object.keys(C.METH).forEach(k => { const M = C.METH[k]; ['nom', 'court', 'desc', 'phrase'].forEach(f => { const fr = M[f]; Object.defineProperty(M, f, { enumerable: true, get: () => T(fr) }); }); });
  C.ORDRE = ['amortie48', 'mpc', 'ppo', 'lqr', 'cascade', 'guidage'];
  C.BATT = tableT({
    N: 'N, nominal (vu)', V: 'V, conditions vues', 'U-etats': 'U-états, départs plus durs (non vu)', 'U-vent': 'U-vent, vent fort (non vu)',
    'U-modele': 'U-modèle, modèle faux (non vu)', 'U-capteurs': 'U-capteurs, sans télémètre (non vu)', 'U-tout': 'U-tout, tout combiné (non vu)'
  });
  C.BATT_COURT = tableT({ N: 'N', V: 'V', 'U-etats': 'U-états', 'U-vent': 'U-vent', 'U-modele': 'U-modèle', 'U-capteurs': 'U-capteurs', 'U-tout': 'U-tout' });
  C.CLASSES = tableT({
    succes: 'posé', perte_de_controle: 'perte de contrôle', ecrase: 'écrasé', bascule: 'basculé au toucher', delai: 'pas posé à temps',
    hors_cible: 'posé hors de la cible', trop_dur: 'toucher trop dur', incline_ou_rotation: 'trop incliné ou en rotation'
  });

  // issue courte d'un vol (étiquettes 3D) : posé, ou la raison de l'échec
  C.RAISON = tableT({ perte_de_controle: 'perte de contrôle', ecrase: 'trop vite', bascule: 'basculé', delai: 'pas posé à temps',
    hors_cible: 'hors cible', trop_dur: 'trop vite', incline_ou_rotation: 'incliné' });
  C.issueCourte = function (tr) {
    if (tr.s) return { ok: true, texte: T('✓ posé') + (tr.to ? ', ' + C.fr(tr.to.xy, 2) + ' m' : '') };
    let t = '✗ ' + (C.RAISON[tr.classe] || C.CLASSES[tr.classe] || T('raté'));
    if (tr.to && tr.classe === 'hors_cible') t += ' (' + C.fr(tr.to.xy, 1) + ' m)';
    else if (tr.to && (tr.classe === 'trop_dur' || tr.classe === 'ecrase')) t += ' (' + C.fr(Math.abs(tr.to.vz), 1) + ' m/s)';
    else if (tr.to && tr.classe === 'incline_ou_rotation') t += ' (' + C.fr(tr.to.incl, 0) + '°)';
    return { ok: false, texte: t };
  };
  // échantillon SVG du style de traînée (légendes)
  C.echantillon = function (m, clair) {
    const M = C.METH[m], t = M.trait || {}, col = clair ? C.kv(M.c) : M.c3, w = Math.min(4, (t.l || 3) * 0.85);
    const da = t.tirets ? 'stroke-dasharray="' + t.tirets.map(x => Math.max(2, x * 22).toFixed(1)).join(' ') + '"' : '';
    return '<svg class="echantillon" viewBox="0 0 34 10" width="34" height="10" aria-hidden="true">' +
      (t.halo ? '<line x1="2" y1="5" x2="32" y2="5" style="stroke:' + col + '" stroke-opacity=".3" stroke-width="' + (w + 5) + '" stroke-linecap="round"/>' : '') +
      '<line x1="2" y1="5" x2="32" y2="5" style="stroke:' + col + '" stroke-width="' + w + '" stroke-linecap="round" ' + da + '/></svg>';
  };

  // ---------------------------------------------------------------- thème clair / sombre (DESIGN.md, passe 4)
  // Le thème est posé sur <html data-theme="clair|sombre"> par le petit script du <head> (choix mémorisé, sinon
  // prefers-color-scheme) avant le premier affichage. Les couleurs de données (graphiques SVG, schéma, légendes) sont écrites
  // en clair dans le code ; C.peindre les remplace par var(--k-xxxxxx, #xxxxxx), et le mode sombre définit ces variables
  // (table C.SOMBRE ci-dessous, injectée en CSS) : un seul tableau de correspondances pour le SVG, le HTML, le canvas et three.js.
  C.SOMBRE = {
    '1c2541': '#E3E8F1',   // encre (traits, points mesurés, intervalles)
    '2156f2': '#7C9DFF',   // PLA bleu : MPC
    'b07a1f': '#E2A944',   // laiton : politique apprise
    '6a47c2': '#B49BFF',   // LiPo : PPO
    '5f6878': '#B4BCCB',   // LQR
    '717a8c': '#A3ACBD',   // ardoise
    '2b8a80': '#5CCBBC',   // PID
    'a3547f': '#E592C0',   // ZEM/ZEV
    '2e9e6a': '#72D6A0',   // MPC état vrai
    'c8423b': '#FF8C82',   // rouge butée
    '3fb52a': '#6BE04F',   // vert des vis (schéma)
    'f7f9fb': '#1B2340',   // papier des marqueurs creux, tuiles
    'fbfcfd': '#202A48',   // blocs du schéma
    'f4f6f9': '#2B3656',   // fenêtres, pivots du schéma
    'eef1f5': '#172038',   // fond du schéma
    '69728a': '#9AA4BC',   // texte tertiaire
    '3b4560': '#C3CAD8',   // texte des graphiques
    '4a5470': '#AAB3C8',   // texte secondaire
    '7a5a1a': '#CDA45C',   // politique + mesure brute
    '8e79d6': '#A893F0', 'd7a54a': '#E0B45E', '5db3b0': '#6DCBC6', 'cbd2db': '#56617E',   // décomposition des échecs
    '5f86f0': '#6E8FF0', '9db5f4': '#435CA6', 'd5ddf0': '#2E3B62', 'ebd9c4': '#4C4234', 'e8c4c0': '#5C3836',   // grille
    'ffffff': '#131A30',   // texte blanc sur barre claire -> encre sombre sur barre claire
    '9aa2b1': '#7F889B', 'd9b06a': '#9A8458', '8fa8ee': '#6684DA', '9db4f5': '#5470C4', 'dce5fd': '#25345F', 'b9cbfb': '#34488C',
    '2a2d36': '#3D4354', '3b4152': '#4E5568', '15171c': '#0D1020'
  };
  C.theme = () => (document.documentElement.getAttribute('data-theme') === 'sombre' ? 'sombre' : 'clair');
  C.sombre = () => C.theme() === 'sombre';
  // couleur effective (canvas, three.js) : la même table que le SVG
  C.coul = hex => (C.sombre() && C.SOMBRE[String(hex).replace('#', '').toLowerCase()]) || hex;
  const HEX = /#([0-9a-fA-F]{6})\b/g;
  C.kv = s => String(s).replace(HEX, (m, h) => 'var(--k-' + h.toLowerCase() + ', ' + m + ')');
  // texte en clair : certaines couleurs de méthode sont trop pâles pour du texte sur fond aluminium (AA 4,5:1) ;
  // le texte prend alors une variante foncée de la même teinte (les barres et traits gardent la couleur d'origine)
  const TEXTE_CLAIR = { b07a1f: '#8A5E12', '2b8a80': '#1E6F66', '2e9e6a': '#1F7A50', '717a8c': '#5F6878', c8423b: '#A8352F', '59d93b': '#2C7A1C', '3fb52a': '#2C7A1C' };
  C.kvTexte = s => String(s).replace(HEX, (m, h) => { h = h.toLowerCase(); return 'var(--k-' + h + ', ' + (TEXTE_CLAIR[h] || m) + ')'; });
  // attributs d'un élément SVG : couleurs -> variables (le thème change sans redessiner)
  const PEINT = { fill: 1, stroke: 1, 'stop-color': 1, color: 1 };
  C.peindre = function (e, a) {
    const kv = /^(text|tspan)$/.test(e.tagName) ? C.kvTexte : C.kv;
    if (a && a.style !== undefined) e.setAttribute('style', kv(a.style));
    for (const k in a || {}) {
      if (k === 'style') continue;
      const v = a[k];
      if (PEINT[k] && typeof v === 'string' && v.indexOf('#') === 0 && v.length === 7) e.style.setProperty(k, kv(v));
      else e.setAttribute(k, v);
    }
    return e;
  };
  (function feuilleSombre() {
    const s = document.createElement('style');
    s.id = 'couleurs-sombres';
    s.textContent = ':root[data-theme="sombre"]{' + Object.keys(C.SOMBRE).map(k => '--k-' + k + ':' + C.SOMBRE[k]).join(';') + '}';
    document.head.appendChild(s);
  })();
  const abonnes = [];
  C.surTheme = fn => { abonnes.push(fn); };
  C.definirTheme = function (t, memoriser) {
    t = t === 'sombre' ? 'sombre' : 'clair';
    document.documentElement.setAttribute('data-theme', t);
    if (memoriser) { try { localStorage.setItem('fusee-theme', t); } catch (e) { /* stockage refusé : choix non mémorisé */ } }
    abonnes.forEach(fn => { try { fn(t); } catch (e) { console.error(e); } });
  };
  // suivre le système tant qu'aucun choix n'est mémorisé
  if (window.matchMedia) {
    const mq = window.matchMedia('(prefers-color-scheme: dark)');
    const suivre = () => { let m = null; try { m = localStorage.getItem('fusee-theme'); } catch (e) { /* idem */ } if (!m) C.definirTheme(mq.matches ? 'sombre' : 'clair', false); };
    if (mq.addEventListener) mq.addEventListener('change', suivre);
  }

  // ---------------------------------------------------------------- format des nombres selon la langue
  // français : 1 234,5 (espace fine) et « 92,3 % » ; anglais : 1,234.5 et « 92.3% ». Le signe moins est toujours « − ».
  C.fr = function (x, nd) {
    if (x === null || x === undefined || !isFinite(x)) return '–';
    nd = nd === undefined ? 1 : nd;
    let s = Math.abs(x).toFixed(nd);
    let [e, d] = s.split('.');
    e = e.replace(/\B(?=(\d{3})+(?!\d))/g, C.EN ? ',' : ' ');
    return (x < 0 && Number(s) !== 0 ? '−' : '') + e + (d ? (C.EN ? '.' : ',') + d : '');
  };
  C.PCT = C.EN ? '%' : ' %';                 // à coller après un nombre : C.fr(x, 1) + C.PCT
  C.pct = (x, nd) => C.fr(100 * x, nd === undefined ? 1 : nd) + C.PCT;
  // chaîne numérique écrite « à l'anglaise » dans les données (98.9 [98.0-99.4]) -> écriture de la langue
  C.nombreTexte = s => (C.EN ? String(s) : String(s).replace(/(\d)\.(\d)/g, '$1,$2'));
  // notation scientifique : 1,557·10⁻⁶ (fr) ou 1.557·10⁻⁶ (en), nd décimales de la mantisse
  const SUP = { '-': '⁻', '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴', '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹' };
  C.sci = function (x, nd) {
    if (x === null || x === undefined || !isFinite(x)) return '–';
    const [m, e] = Number(x).toExponential(nd).split('e');
    const ex = parseInt(e, 10);
    return C.fr(parseFloat(m), nd) + (ex ? '·10' + String(ex).split('').map(c => SUP[c] || c).join('') : '');
  };
  // provenance d'un chiffre ou d'une trace : jamais un chemin de fichier à l'écran. Les sources connues reçoivent une description
  // en clair dans la langue ; sinon tout jeton qui ressemble à un chemin ou à un nom de fichier est retiré et la ponctuation nettoyée.
  const dateFr = (a, m, j) => j + '/' + m + '/' + a, dateEn = (a, m, j) => a + '-' + m + '-' + j;
  const PROVENANCES = [
    [/^(?:donnees\/)?pendule\/(\d{4})(\d{2})(\d{2})_\d{6}_.*\.csv(?:\.gz)?$/, m => T('journal du pendule, essai du {d}', { d: dateFr(m[1], m[2], m[3]) }), m => 'pendulum log, test of ' + dateEn(m[1], m[2], m[3])],
    [/^(?:donnees\/)?pendule_lachers\/(\d{4})(\d{2})(\d{2})_.*$/, m => T('lâcher libre du pendule, essai du {d}', { d: dateFr(m[1], m[2], m[3]) }), m => 'pendulum free drop, test of ' + dateEn(m[1], m[2], m[3])],
    [/^(?:donnees\/)?moteur\/paliers_pwm_(\d{4})-(\d{2})-(\d{2})\.csv$/, m => T('paliers de poussée mesurés le {d}', { d: dateFr(m[1], m[2], m[3]) }), m => 'thrust steps measured on ' + dateEn(m[1], m[2], m[3])],
    [/^(?:donnees\/)?moteur\/(\d{4})(\d{2})(\d{2})_.*$/, m => T('mesures brutes du banc de poussée, {d}', { d: dateFr(m[1], m[2], m[3]) }), m => 'raw thrust-bench measurements, ' + dateEn(m[1], m[2], m[3])],
    [/^(?:donnees\/)?servo\/(\d{4})(\d{2})(\d{2})_.*$/, m => T('mesures brutes du servo, essai du {d}', { d: dateFr(m[1], m[2], m[3]) }), m => 'raw servo measurements, test of ' + dateEn(m[1], m[2], m[3])],
    [/^donnees\/moteur\/?$/, () => T('mesures brutes du banc de poussée'), () => 'raw thrust-bench measurements'],
    [/^donnees\/pendule\/?$/, () => T('journaux du banc à pendule'), () => 'pendulum bench logs'],
    [/^donnees\/servo\/?$/, () => T('mesures brutes du servo'), () => 'raw servo measurements'],
    [/^experiences\/resultats_site\/batteries_([\w-]+)\.json(?:\.gz)?$/, m => T('traces enregistrées du simulateur, batterie {b}', { b: m[1] }), m => 'recorded simulator traces, battery ' + m[1]],
    [/^experiences\/resultats_site\/?/, () => T('traces enregistrées du simulateur'), () => 'recorded simulator traces'],
    [/^params\/fusee_params(?:_provisoire)?\.json$/, () => T('fiche de paramètres de la fusée'), () => 'rocket parameter sheet'],
    [/^params\/masses_cad\.json$/, () => T('masses et inerties calculées depuis la CAO'), () => 'masses and inertias computed from the CAD'],
    [/^params\/aero\.json$/, () => T('coefficients aérodynamiques'), () => 'aerodynamic coefficients'],
    [/^params\/etage_callisto\.json$/, () => T('fiche de paramètres de l\'étage'), () => 'stage parameter sheet'],
    [/^params\/construire_params\.py$/, () => T('script de construction des paramètres'), () => 'parameter-building script'],
    [/^docs\/modele\.md$/, () => T('documentation du modèle'), () => 'model documentation'],
    [/\.FCStd\b.*pendule.*copie du (\d{4})-(\d{2})-(\d{2})/i, m => T('assemblage FreeCAD du banc, copie du {d}', { d: dateFr(m[1], m[2], m[3]) }), m => 'FreeCAD assembly of the bench, copy of ' + dateEn(m[1], m[2], m[3])],
    [/\.FCStd\b.*copie du (\d{4})-(\d{2})-(\d{2})/i, m => T('assemblage FreeCAD de la fusée, copie du {d}', { d: dateFr(m[1], m[2], m[3]) }), m => 'FreeCAD assembly of the rocket, copy of ' + dateEn(m[1], m[2], m[3])]
  ];
  const EXT = /\.(py|json|npz|gz|csv|h|FCStd|md|js|glb|html|txt|cff|yml|yaml|sh)$/i;
  const DOSSIER = /^(donnees|experiences|params|fusee_rl|resultats|docs|site|cao|tests|outils|affiche|esp32_bench|scripts)\//;
  // jeton « chemin » : dossier connu, extension de fichier, ou deux segments de mots de part et d'autre d'une barre (cad/assemblages) ;
  // les unités (m/s, tr/min/V) et les dates (28/10) ne sont pas des chemins
  C.chemin = tok => { const t = String(tok).replace(/^[(«"']+|[)»"',;:.]+$/g, ''); return DOSSIER.test(t) || EXT.test(t) || /[A-Za-z_\-]{3,}\/[A-Za-z_\-]{3,}/.test(t); };
  C.provenance = function (s) {
    if (s === null || s === undefined) return '';
    s = String(s).trim();
    if (!s) return '';
    for (const [re, fr, en] of PROVENANCES) { const m = s.match(re); if (m) return C.EN ? en(m) : fr(m); }
    if (!/[\/.]/.test(s)) return T(s);
    let t = s.split(/\s+/).filter(tok => !C.chemin(tok)).join(' ');
    t = t.replace(/\(\s*\)/g, '').replace(/\s+([,;:.)])/g, '$1').replace(/\(\s*[,;:]\s*/g, '(').replace(/[,;:]\s*(?=[,;:])/g, '')
      .replace(/^[\s,;:.\-–—]+|[\s,;:\-–—]+$/g, '').replace(/\s{2,}/g, ' ');
    return t ? T(t) : '';
  };
  C.$ = (s, r) => (r || document).querySelector(s);
  C.$$ = (s, r) => Array.from((r || document).querySelectorAll(s));
  C.el = function (tag, attrs, enfants) {
    const e = document.createElement(tag);
    for (const k in attrs || {}) {
      if (k === 'texte') e.textContent = attrs[k];
      else if (k === 'html') e.innerHTML = attrs[k];
      else if (k.startsWith('on')) e.addEventListener(k.slice(2), attrs[k]);
      else if (k === 'style') e.setAttribute(k, C.kv(attrs[k]));
      else e.setAttribute(k, attrs[k]);
    }
    (enfants || []).forEach(c => e.appendChild(typeof c === 'string' ? document.createTextNode(c) : c));
    return e;
  };

  // ---------------------------------------------------------------- chargement par <script> (http et file://)
  const attente = {};
  C.charger = function (nom, dossier) {
    window.SITE = window.SITE || {};
    if (window.SITE[nom]) return Promise.resolve(window.SITE[nom]);
    if (attente[nom]) return attente[nom];
    attente[nom] = new Promise((ok, ko) => {
      const s = document.createElement('script');
      s.src = (dossier || 'donnees/') + nom + '.js';
      s.onload = () => (window.SITE[nom] ? ok(window.SITE[nom]) : ko(new Error(T('données absentes : {nom}', { nom }))));
      s.onerror = () => ko(new Error(T('données introuvables : {nom}', { nom })));
      document.head.appendChild(s);
    });
    return attente[nom];
  };
  const attenteGLB = {};
  C.chargerGLB = function (nom) {
    if (attenteGLB[nom]) return attenteGLB[nom];
    attenteGLB[nom] = new Promise((ok, ko) => {
      const fin = () => {
        const b64 = window.GLB && window.GLB[nom];
        if (!b64) return ko(new Error(T('modèle absent : {nom}', { nom })));
        const bin = atob(b64), buf = new Uint8Array(bin.length);
        for (let i = 0; i < bin.length; i++) buf[i] = bin.charCodeAt(i);
        const L = new THREE.GLTFLoader();
        L.setMeshoptDecoder(THREE.MeshoptDecoder);
        L.parse(buf.buffer, '', g => ok(g), e => ko(e));
      };
      if (window.GLB && window.GLB[nom]) return fin();
      const s = document.createElement('script');
      s.src = 'modeles/' + nom + '.glb.js';
      s.onload = fin;
      s.onerror = () => ko(new Error(T('modèle introuvable : {nom}', { nom })));
      document.head.appendChild(s);
    });
    return attenteGLB[nom];
  };

  // script quelconque (vendor/…) chargé une fois par <script> : marche aussi en file://
  const attenteScript = {};
  C.script = function (src) {
    if (attenteScript[src]) return attenteScript[src];
    attenteScript[src] = new Promise((ok, ko) => {
      const s = document.createElement('script');
      s.src = src; s.onload = () => ok(); s.onerror = () => ko(new Error(T('composant introuvable : {nom}', { nom: String(src).split('/').pop().replace(/\..*$/, '') })));
      document.head.appendChild(s);
    });
    return attenteScript[src];
  };
  // formules : KaTeX local (vendor/katex), chargé à l'approche des sections qui en contiennent ; le texte TeX reste lisible sans JS
  let katexPret = null;
  C.formules = function (racine) {
    const els = C.$$('.formule:not([data-rendu]), .m:not([data-rendu])', racine);
    if (!els.length) return Promise.resolve();
    if (!katexPret) {
      const l = document.createElement('link'); l.rel = 'stylesheet'; l.href = 'vendor/katex/katex.css'; document.head.appendChild(l);
      katexPret = C.script('vendor/katex/katex.min.js');
    }
    return katexPret.then(() => {
      const opts = { throwOnError: false, strict: 'ignore', trust: c => c.command === '\\htmlClass', macros: { '\\id': '\\htmlClass{ident}{#1}' } };
      els.forEach(e => {
        const tex = e.textContent;
        try { window.katex.render(tex, e, Object.assign({ displayMode: e.classList.contains('formule') }, opts)); e.setAttribute('data-rendu', ''); }
        catch (er) { console.error('formule', tex, er); }
      });
    });
  };

  // ---------------------------------------------------------------- traces 3D (forme compacte de construire.py)
  // p : CdG en cm (repère monde : z vers le haut) ; q : quaternion corps -> monde ×10⁴ (w, x, y, z) ; d : cardan ×10 (°) ;
  // g : gaz ×10³ (haut, bas) ; T : poussée ×10 (N) ; v : vent ×10 (m/s). Pas de 0,05 s, premier point à t = 0,05 s.
  C.DT = 0.05;
  C.decoder = function (c) {
    if (c._dec) return c._dec;
    const n = c.n, f = (a, k) => a ? Float32Array.from(a, x => x / k) : new Float32Array(n * 2);
    const tr = { n, dt: c.dt || C.DT, s: c.s, classe: c.c, tc: c.tc, to: c.to, ok: c.ok, p: f(c.p, 100), q: f(c.q, c.qk || 1e4), d: f(c.d, 10), g: f(c.g, 1e3),
      T: f(c.T, 10), v: f(c.v, 10) };
    tr.duree = n * tr.dt;
    c._dec = tr;
    return tr;
  };
  // état interpolé à l'instant t (s) ; o : objet réutilisé
  C.etat = function (tr, t, o) {
    o = o || {};
    const dt = tr.dt || C.DT;
    let f = t / dt - 1;
    if (f < 0) f = 0;
    if (f > tr.n - 1) f = tr.n - 1;
    const i = Math.min(Math.floor(f), tr.n - 2 < 0 ? 0 : tr.n - 2), a = tr.n > 1 ? f - i : 0, j = Math.min(i + 1, tr.n - 1);
    const L = (A, k, m) => A[i * m + k] * (1 - a) + A[j * m + k] * a;
    o.x = L(tr.p, 0, 3); o.y = L(tr.p, 1, 3); o.z = L(tr.p, 2, 3);
    let qw = L(tr.q, 0, 4), qx = L(tr.q, 1, 4), qy = L(tr.q, 2, 4), qz = L(tr.q, 3, 4);
    const nq = Math.hypot(qw, qx, qy, qz) || 1;
    o.qw = qw / nq; o.qx = qx / nq; o.qy = qy / nq; o.qz = qz / nq;
    o.dx = L(tr.d, 0, 2); o.dy = L(tr.d, 1, 2);
    o.gh = L(tr.g, 0, 2); o.gb = L(tr.g, 1, 2);
    o.T = L(tr.T, 0, 1);
    o.wx = L(tr.v, 0, 2); o.wy = L(tr.v, 1, 2);
    const i2 = Math.min(j, tr.n - 1), i1 = Math.max(0, i2 - 1);
    o.vz = tr.n > 1 ? (tr.p[i2 * 3 + 2] - tr.p[i1 * 3 + 2]) / dt : 0;
    o.vh = tr.n > 1 ? Math.hypot(tr.p[i2 * 3] - tr.p[i1 * 3], tr.p[i2 * 3 + 1] - tr.p[i1 * 3 + 1]) / dt : 0;
    o.incl = Math.acos(Math.max(-1, Math.min(1, 1 - 2 * (o.qx * o.qx + o.qy * o.qy)))) * 180 / Math.PI;
    o.t = t;
    return o;
  };
  // verdict d'un vol ; o.bas : en minuscule et « échec, » ; o.nu : sans le mot « Échec » devant la raison
  C.verdict = function (tr, o) {
    o = o || {};
    if (tr.s) {
      const p = o.bas ? T('posé') : T('Posé');
      return tr.to ? T('{p} à {d} m de la cible, {v} m/s, {i}°', { p, d: C.fr(tr.to.xy, 2), v: C.fr(Math.abs(tr.to.vz), 2), i: C.fr(tr.to.incl, 1) }) : p;
    }
    let s = (o.nu ? '' : o.bas ? T('échec, ') : T('Échec : ')) + (C.CLASSES[tr.classe] || tr.classe);
    if (tr.to && (tr.classe === 'hors_cible')) s += ' (' + C.fr(tr.to.xy, 2) + ' m)';
    if (tr.to && (tr.classe === 'trop_dur')) s += ' (' + C.fr(Math.abs(tr.to.vz), 2) + ' m/s)';
    return s;
  };

  // ---------------------------------------------------------------- infobulle partagée
  let bulle = null;
  C.bulle = function (html, ev) {
    if (!bulle) { bulle = C.el('div', { class: 'infobulle', role: 'status' }); document.body.appendChild(bulle); }
    if (!html) { bulle.style.display = 'none'; return; }
    bulle.innerHTML = html;
    bulle.style.display = 'block';
    const w = bulle.offsetWidth, h = bulle.offsetHeight;
    let x = ev.clientX + 14, y = ev.clientY + 14;
    if (x + w > innerWidth - 8) x = ev.clientX - w - 14;
    if (y + h > innerHeight - 8) y = ev.clientY - h - 14;
    bulle.style.left = x + 'px'; bulle.style.top = y + 'px';
  };

  // exécuter quand l'élément approche de l'écran (une fois)
  C.quandVisible = function (el, fn, marge) {
    if (!('IntersectionObserver' in window)) return fn();
    const io = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) { io.disconnect(); fn(); } }, { rootMargin: marge || '300px' });
    io.observe(el);
  };
  // suivre la visibilité (pour suspendre le rendu hors écran)
  C.suivreVisibilite = function (el, fn) {
    if (!('IntersectionObserver' in window)) return fn(true);
    const io = new IntersectionObserver(es => fn(es[es.length - 1].isIntersecting), { rootMargin: '80px' });
    io.observe(el);
  };
})();
