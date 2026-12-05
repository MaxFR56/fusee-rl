/* Cas d'étude : noms lisibles, panneau de détails (ce qui varie, plages chiffrées, vu ou non vu, pourquoi ce cas) et liste
   accessible maison (combobox + listbox, clavier, survol, toucher) qui remplace les <select> natifs (pas de survol possible).
   Plages : I.cas, mesurées par construire.py sur 4 000 tirages des fonctions de tirage du code (jamais recopiées à la main). */
(function () {
  'use strict';
  const C = window.COMMUN, I = C.I || {}, M = C.METH;
  const CAS = I.cas || {};
  const T = (s, p) => window.T(s, p);

  // ---------------------------------------------------------------- noms lisibles et raison d'être de chaque cas
  const DEMO = {
    N: { titre: 'Cas nominal', court: 'Nominal', resume: 'les départs de V, mais modèle exact, sans vent ni paramètre tiré au hasard.',
      pourquoi: 'Cas limite déterministe : un contrôleur qui rate ici a un défaut de conception, pas un problème de robustesse.' },
    V: { titre: 'Conditions vues', court: 'Vu', resume: 'la distribution sur laquelle le MPC a été réglé et la politique entraînée (autres graines).',
      pourquoi: 'La performance « à domicile » : départs, vent léger et paramètres de l\'engin tirés dans les plages de la fiche.' },
    'U-etats': { titre: 'Départs plus durs', court: 'Départs durs', resume: 'plus loin, plus haut ou trop bas, plus vite, plus incliné, souvent en s\'éloignant de la cible.',
      pourquoi: 'Il faut anticiper le freinage longtemps à l\'avance : c\'est là que l\'horizon du MPC compte. Certains départs sont physiquement impossibles (preuve par calcul de freinage).' },
    'U-vent': { titre: 'Vent fort et rafale', court: 'Vent fort', resume: 'vent moyen au-delà du plus fort vu, turbulence plus forte et une rafale en échelon.',
      pourquoi: 'La poussée latérale disponible (cardan ±15°) suffit à peine à tenir la position : il faudrait connaître les rafales à venir.' },
    'U-modele': { titre: 'Modèle faux', court: 'Modèle faux', resume: 'le système réel diffère du modèle interne : masse, poussée, retards, servo plus lent, batterie basse.',
      pourquoi: 'Mesure ce qui arrivera sur le vrai engin, dont le modèle ne sera jamais exact (écart simulation-réalité).' },
    'U-capteurs': { titre: 'Sans télémètre', court: 'Sans télémètre', resume: 'télémètre absent, GPS trois fois plus bruité, baromètre qui dérive, biais d\'IMU triplés.',
      pourquoi: 'L\'altitude estimée dérive près du sol : ce n\'est plus le contrôleur qui manque, c\'est l\'information.' },
    'U-tout': { titre: 'Tout à la fois', court: 'Tout combiné', resume: 'départs durs, vent fort, modèle faux et capteurs dégradés en même temps.',
      pourquoi: 'Le pire cas réaliste. Il dit surtout combien de départs restent posables, même pour un contrôleur idéal.' }
  };
  const ETAGE = {
    benchmark: { titre: 'Cas publié de Lee et Lee (2023)', court: 'Cas publié', resume: 'un départ unique, publié, rejoué en boucle fermée sur le modèle plan de l\'étage.',
      pourquoi: 'Ancre la comparaison sur un résultat de la littérature (247,4 kg d\'ergols publiés en boucle ouverte).' },
    vu: { titre: 'Conditions vues', court: 'Vu', resume: 'la distribution de réglage et d\'entraînement, dérivée du « cas complet » de Carradori (2024).',
      pourquoi: 'La performance « à domicile » de l\'étage.' },
    'U-cardan': { titre: 'Cardan plus lent', court: 'Cardan lent', resume: 'cardan limité à 10 °/s et constante de temps allongée de 50 ms.',
      pourquoi: 'L\'actionneur lent est le cœur du problème : le contrôleur doit anticiper davantage.' },
    'U-vent': { titre: 'Vent fort et rafale', court: 'Vent fort', resume: 'vent moyen de 10 à 15 m/s et rafale de 5 m/s.', pourquoi: 'Perturbation hors de tout ce qui a été vu.' },
    'U-etats': { titre: 'Départs plus durs', court: 'Départs durs', resume: 'allumage plus haut ou plus bas, plus rapide, plus loin, plus incliné, masse extrême.',
      pourquoi: 'Le « hoverslam » ne pardonne pas : la poussée minimale dépasse le poids, impossible d\'attendre.' },
    'U-poussee': { titre: 'Moteur affaibli', court: 'Moteur affaibli', resume: 'poussée réelle 5 % sous la poussée commandée.',
      pourquoi: 'Un biais de 5 % suffit à faire échouer le guidage publié : bon test du modèle faux.' },
    'U-modele': { titre: 'Modèle faux', court: 'Modèle faux', resume: 'bras de levier, inertie et aérodynamique hors des plages vues.', pourquoi: 'Écart entre le modèle et l\'étage réel.' },
    'U-tout': { titre: 'Tout à la fois', court: 'Tout combiné', resume: 'tous les facteurs non vus en même temps.', pourquoi: 'Le pire cas réaliste de l\'étage.' }
  };
  // tous les libellés des cas (titre, court, resume, pourquoi) sont traduits à la lecture (identité en français)
  const traduire = tab => { Object.keys(tab).forEach(k => { const D = tab[k]; Object.keys(D).forEach(f => { const fr = D[f]; Object.defineProperty(D, f, { enumerable: true, get: () => T(fr) }); }); }); return tab; };
  traduire(DEMO); traduire(ETAGE);
  C.CAS_DEMO = DEMO; C.CAS_ETAGE = ETAGE;
  C.nomCas = (b, etage) => ((etage ? ETAGE : DEMO)[b] || { titre: b }).titre;

  // ---------------------------------------------------------------- mise en forme des plages
  const f = C.fr;
  const egal = (a, b) => JSON.stringify(a) === JSON.stringify(b);
  function plage(p, u, nd, signe) {
    if (!p) return '–';
    const s = v => (signe && v > 0 ? '+' : '') + f(v, nd);
    if (p[0] === p[1]) return s(p[0]) + (u ? ' ' + u : '');
    if (signe && p[0] === -p[1]) return '±' + f(p[1], nd) + (u ? ' ' + u : '');
    return s(p[0]) + T(' à ') + s(p[1]) + (u ? ' ' + u : '');
  }
  const pc = x => f(100 * x, 0) + C.PCT;
  // lignes du démonstrateur : [groupe, nom, texte(d), clés comparées à V]
  // groupe et nom passent par T à l'affichage ; les textes sont des gabarits T('… {x} …')
  const LIGNES = [
    ['Départ', 'distance à la cible', d => plage(d.r, 'm', 0), ['r']],
    ['Départ', 'altitude', d => plage(d.z, 'm', 0) + (d.z_bas ? T(', ou {z} (bouton tardif, {p} des départs)', { z: plage(d.z_bas, 'm', 0), p: pc(d.part_bas) }) : ''), ['z', 'z_bas']],
    ['Départ', 'vitesse horizontale', d => T('{v}, dont {p} en s\'éloignant de la cible', { v: plage(d.vh, 'm/s', 0), p: pc(d.part_loin) }), ['vh', 'part_loin']],
    ['Départ', 'vitesse verticale', d => plage(d.vz, 'm/s', 0) + (d.vz_mont ? T(', ou en montée {v} ({p})', { v: plage(d.vz_mont, 'm/s', 0), p: pc(d.part_mont) }) : ''), ['vz', 'vz_mont']],
    ['Départ', 'inclinaison', d => plage(d.incl, '°', 0), ['incl']],
    ['Vent', 'vent moyen', d => (d.vent && d.vent[1] === 0 ? T('aucun') : T('{v}, turbulence σ jusqu\'à {s} m/s', { v: plage(d.vent, 'm/s', 0), s: f(d.sigma[1], 1) }) + (d.rafale && d.rafale[1] > 0 ? T(', rafale de {r} m/s', { r: f(d.rafale[1], 0) }) : '')), ['vent', 'sigma', 'rafale']],
    ['Engin', 'masse', d => (d.masse[0] === 0 && d.masse[1] === 0 ? T('exacte') : plage(d.masse, '%', 0, true)), ['masse']],
    ['Engin', 'poussée par tour²', d => (d.kT[1] === 0 && d.kT[0] === 0 ? T('exacte') : plage(d.kT, '%', 0, true)), ['kT']],
    ['Engin', 'perte du moteur coaxial', d => plage(d.coax, '%', 0, true), ['coax']],
    ['Engin', 'centre de gravité décalé', d => T('{l} sur le côté, {z} en hauteur', { l: plage(d.cdg_lat, 'mm', 0), z: plage(d.cdg_z, 'mm', 0, true) }), ['cdg_lat', 'cdg_z']],
    ['Engin', 'inertie', d => plage(d.inertie, '%', 0, true), ['inertie']],
    ['Engin', 'moteur : constante de temps', d => T('{t}, retard {r}', { t: plage(d.tau, 'ms', 0), r: plage(d.retard_moteur, 'ms', 0) }), ['tau', 'retard_moteur']],
    ['Engin', 'servo du cardan', d => T('retard {r}, vitesse {v}', { r: plage(d.servo_retard, 'ms', 0), v: plage(d.servo_vitesse, '%', 0, true) }), ['servo_retard', 'servo_vitesse']],
    ['Engin', 'charge de la batterie', d => plage(d.soc, '%', 0), ['soc']],
    ['Capteurs', 'GPS (écart type horizontal)', d => plage(d.gps, 'm', 1), ['gps']],
    ['Capteurs', 'baromètre (dérive)', d => plage(d.baro, 'm', 1), ['baro']],
    ['Capteurs', 'télémètre laser', d => (d.telemetre && d.telemetre[1] === 0 ? T('absent') : T('portée {p}', { p: plage(d.telemetre, 'm', 0) })), ['telemetre']],
    ['Capteurs', 'biais du gyroscope et de l\'accéléromètre', d => '× ' + plage(d.biais, '', 0), ['biais']]
  ];
  const LIGNES_ETAGE = [
    ['Départ', 'altitude à l\'allumage', d => plage(d.z, 'm', 0), ['z']],
    ['Départ', 'vitesse verticale', d => plage(d.vz, 'm/s', 0), ['vz']],
    ['Départ', 'déport horizontal', d => plage(d.x, 'm', 0), ['x']],
    ['Départ', 'vitesse horizontale', d => plage(d.vx, 'm/s', 0), ['vx']],
    ['Départ', 'inclinaison', d => plage(d.theta, '°', 0), ['theta']],
    ['Départ', 'vitesse de tangage', d => plage(d.omega, '°/s', 1), ['omega']],
    ['Départ', 'masse', d => plage(d.masse, 'kg', 0), ['masse']],
    ['Moteur', 'poussée réelle / commandée', d => plage(d.kT, '%', 0), ['kT']],
    ['Moteur', 'vitesse max du cardan', d => (d.cardan && d.cardan[0] !== d.cardan[1] && d.cardan[1] === 15 && d.cardan[0] === 10 ? T('10 ou 15 °/s') : plage(d.cardan, '°/s', 1)), ['cardan']],
    ['Moteur', 'constante de temps du cardan', d => plage(d.tau, 'ms', 0), ['tau']],
    ['Vent', 'vent moyen', d => plage(d.vent, 'm/s', 0) + (d.rafale && d.rafale[1] > 0 ? T(', rafale de {r} m/s', { r: f(d.rafale[1], 0) }) : T(', sans rafale')), ['vent', 'rafale']],
    ['Modèle', 'bras de levier', d => plage(d.bras, '%', 0, true), ['bras']],
    ['Modèle', 'inertie', d => plage(d.inertie, '%', 0, true), ['inertie']],
    ['Modèle', 'aérodynamique', d => '× ' + plage(d.aero, '', 2), ['aero']]
  ];

  // tableau des grandeurs : celles qui changent par rapport aux conditions vues sont marquées, avec la valeur vue en regard
  function tableau(d, ref, lignes, toutes) {
    const out = [];
    let groupe = null;
    lignes.forEach(([g, nom, txt, cles]) => {
      if (cles.some(k => d[k] === undefined)) return;
      const change = ref && d !== ref && cles.some(k => !egal(d[k], ref[k]));
      if (!toutes && !change) return;
      if (g !== groupe) { out.push('<tr class="lc-g"><th colspan="2">' + T(g) + '</th></tr>'); groupe = g; }
      out.push('<tr' + (change ? ' class="change"' : '') + '><td>' + T(nom) + '</td><td>' + txt(d) + (change ? '<small>' + T('vu : ') + txt(ref) + '</small>' : '') + '</td></tr>');
    });
    return out.length ? '<table class="lc-tab">' + out.join('') + '</table>' : '';
  }
  function badge(vu, publie) {
    return publie ? '<span class="lc-badge publie">' + T('cas publié, hors entraînement') + '</span>'
      : vu ? '<span class="lc-badge vu">' + T('vu à l\'entraînement') + '</span>' : '<span class="lc-badge non-vu">' + T('jamais vu : ni entraînement, ni réglage') + '</span>';
  }
  function resultatsDemo(b) {
    const st = I.stats && I.stats[b];
    if (!st) return '';
    const ms = ['amortie48', 'mpc', 'lqr', 'cascade'].filter(m => st.taux[m]);
    let h = '<p class="lc-res">' + T('Posés sur {n} vols : ', { n: f(st.n[ms[0]], 0) }) + ms.map(m => '<span style="' + C.kvTexte('color:' + M[m].c) + '">' + M[m].court + ' ' + C.pct(st.taux[m][0]) + '</span>').join(', ');
    const B = I.borne && I.borne.borne && I.borne.borne[b];
    if (B) h += T('. Départs prouvés posables : ') + C.pct(B.faisables / (B.faisables + B.impossibles + B.indetermines)) + (B.impossibles ? T(', prouvés impossibles : ') + C.pct(B.impossibles / (B.faisables + B.impossibles + B.indetermines)) : '');
    const best = I.borne && I.borne.meilleur && I.borne.meilleur[b];
    if (best && b !== 'N' && b !== 'V') h += T(' ; meilleur des contrôleurs testés : ') + C.pct(best.taux);
    return h + '.</p>';
  }
  function resultatsEtage(b) {
    const E = I.etage; if (!E || !E.batteries) return '';
    const i = E.batteries.indexOf(b); if (i < 0) return '';
    const ms = E.methodes.filter(m => m.succes[i]);
    return '<p class="lc-res">' + T('Posés sur 1 000 vols : ') + ms.map(m => T(m.nom).split(' (')[0] + ' ' + f(m.succes[i][0], 1) + C.PCT).join(', ') +
      (E.faisable && E.faisable[i] !== null && E.faisable[i] !== undefined ? T(' ; prouvés posables : ') + f(E.faisable[i], 1) + C.PCT : '') + '.</p>';
  }
  function entete(D, code, vu, publie) {
    return '<p class="lc-titre-d"><b>' + D.titre + '</b> <code class="lc-code">' + code + '</code></p>' + badge(vu, publie) + '<p class="lc-resume">' + D.resume[0].toUpperCase() + D.resume.slice(1) + '</p>';
  }
  // détails d'une batterie du démonstrateur ; e (optionnel) : épisode rejoué
  C.detailsBatterie = function (b, e) {
    const D = DEMO[b] || { titre: b, resume: '', pourquoi: '' }, d = (CAS.demonstrateur || {})[b], ref = (CAS.demonstrateur || {}).V;
    let h = entete(D, b, d ? d.vu : ['N', 'V'].includes(b));
    if (e) h += detailsEpisode(e);
    if (d) {
      const t = tableau(d, ref, LIGNES, b === 'V');
      h += t ? (b === 'V' ? '' : '<p class="lc-sous">' + T('Ce qui change par rapport aux conditions vues :') + '</p>') + t : '';
      if (b !== 'V') h += '<p class="lc-sous discret">' + T('Tout le reste est tiré comme dans les conditions vues.') + '</p>';
    }
    h += '<p class="lc-pourquoi"><b>' + T('Pourquoi ce cas :') + '</b> ' + D.pourquoi + '</p>' + resultatsDemo(b);
    return h;
  };
  function detailsEpisode(e) {
    const p = e.dep.pos, v = e.dep.vel, vm = e.vm ? Math.hypot(e.vm[0], e.vm[1]) : null;
    const ms = C.ORDRE.filter(m => e.me[m]);
    return '<div class="lc-ep"><p>' + T('<b>Ce vol (épisode {i})</b> : départ à {z} m d\'altitude, {d} m de la cible, {vh} m/s à l\'horizontale et {vz} m/s à la verticale',
      { i: e.i, z: f(p[2], 1), d: f(Math.hypot(p[0], p[1]), 1), vh: f(Math.hypot(v[0], v[1]), 1), vz: f(v[2], 1) }) + (vm !== null ? T(', vent moyen {w} m/s', { w: f(vm, 1) }) : '') + '.</p>' +
      '<p class="lc-issues">' + ms.map(m => { const tr = C.decoder(e.me[m]); return '<span class="' + (tr.s ? 'ok' : 'ko') + '">' + M[m].court + (tr.s ? ' ✓' : ' ✗') + '</span>'; }).join(' ') + '</p></div>';
  }
  C.detailsEtage = function (b, ep) {
    const D = ETAGE[b] || { titre: b, resume: '', pourquoi: '' }, d = (CAS.etage || {})[b], ref = (CAS.etage || {}).vu;
    let h = entete(D, b === 'benchmark' ? 'Lee & Lee' : b, d ? d.vu : b === 'vu', d && d.publie);
    if (ep) h += '<div class="lc-ep"><p>' + ep + '</p></div>';
    if (d) {
      if (d.publie) h += '<table class="lc-tab"><tr><td>' + T('départ') + '</td><td>' + T('{z} m d\'altitude, {x} m de déport, {vz} m/s à la verticale, {vx} m/s à l\'horizontale', { z: f(d.z[0], 0), x: f(d.x[0], 1), vz: f(d.vz[0], 0), vx: f(d.vx[0], 1) }) + '</td></tr><tr><td>' + T('masse, vent') + '</td><td>' + T('{m} kg, sans vent, paramètres nominaux', { m: f(d.masse[0], 0) }) + '</td></tr></table>';
      else {
        const t = tableau(d, ref, LIGNES_ETAGE, b === 'vu');
        h += (b === 'vu' ? '' : '<p class="lc-sous">' + T('Ce qui change par rapport aux conditions vues :') + '</p>') + t;
      }
    }
    h += '<p class="lc-pourquoi"><b>' + T('Pourquoi ce cas :') + '</b> ' + D.pourquoi + '</p>' + resultatsEtage(b);
    return h;
  };

  // ---------------------------------------------------------------- liste accessible maison : combobox « sélection seule »
  // (modèle WAI-ARIA APG) + panneau de détails à côté. Le focus reste sur le bouton ; aria-activedescendant suit l'option
  // active. Survol = aperçu ; clic = choix ; toucher : premier toucher = aperçu, second toucher (ou « Choisir ») = choix.
  // Clavier : ↑ ↓ Début Fin Page↑ Page↓, lettres (recherche), Entrée / Espace = choisir, Échap = fermer, Tab = choisir et quitter.
  let numero = 0;
  C.listeCas = function (hote, o) {
    const id = 'lc' + (++numero);
    hote.classList.add('liste-cas');
    hote.innerHTML = '';
    const lab = C.el('span', { class: 'lc-etiquette', id: id + '-l', texte: o.etiquette || T('Cas') });
    const bouton = C.el('button', { type: 'button', class: 'lc-bouton', id: id + '-b', role: 'combobox', 'aria-haspopup': 'listbox', 'aria-expanded': 'false',
      'aria-controls': id + '-lb', 'aria-labelledby': id + '-l ' + id + '-b' });
    bouton.innerHTML = '<span class="lc-val"></span><svg class="lc-chevron" viewBox="0 0 12 8" width="12" height="8" aria-hidden="true"><path d="M1 1.5l5 5 5-5" fill="none" stroke="currentColor" stroke-width="1.6"/></svg>';
    const pop = C.el('div', { class: 'lc-pop', hidden: '' });
    const lb = C.el('div', { class: 'lc-liste', role: 'listbox', id: id + '-lb', 'aria-labelledby': id + '-l', tabindex: '-1' });
    const det = C.el('div', { class: 'lc-details', 'aria-live': 'polite' });
    pop.append(lb, det);
    if (o.etiquette !== false) hote.appendChild(lab);
    hote.append(bouton, pop);
    let opts = [], valeur = null, actif = -1, ouvert = false, tactile = false, cherche = '', tCherche = 0;

    function remplir(liste, v) {
      opts = liste; lb.innerHTML = '';
      let groupe = null, conteneur = lb;
      opts.forEach((op, i) => {
        if (op.groupe !== undefined && op.groupe !== groupe) {
          groupe = op.groupe;
          const gid = id + '-g' + i;
          conteneur = C.el('div', { role: 'group', 'aria-labelledby': gid, class: 'lc-groupe' });
          conteneur.appendChild(C.el('div', { class: 'lc-groupe-titre', id: gid, role: 'presentation', html: op.groupe }));
          lb.appendChild(conteneur);
        }
        const el = C.el('div', { role: 'option', id: id + '-o' + i, class: 'lc-option', 'aria-selected': 'false', 'data-v': String(op.v) });
        const code = op.code && op.groupe === undefined;   // dans un groupe, le code est déjà dans le titre du groupe
        el.innerHTML = '<span class="lc-o-titre"></span>' + (code ? '<code class="lc-code"></code>' : '') + (op.note ? '<span class="lc-o-note"></span>' : '');
        el.querySelector('.lc-o-titre').textContent = op.titre;
        if (code) el.querySelector('code').textContent = op.code;
        if (op.note) el.querySelector('.lc-o-note').innerHTML = op.note;
        el.addEventListener('pointerenter', ev => { if (ev.pointerType !== 'touch') activer(i, false); });
        el.addEventListener('pointerdown', ev => { tactile = ev.pointerType === 'touch'; });
        el.addEventListener('click', ev => {
          ev.preventDefault();
          if (tactile && actif !== i) { activer(i, true); return; }   // toucher : d'abord l'aperçu
          choisir(i, true);
        });
        op.el = el;
        conteneur.appendChild(el);
      });
      definir(v === undefined ? (opts[0] && opts[0].v) : v, true);
    }
    function index(v) { return opts.findIndex(op => String(op.v) === String(v)); }
    function afficherValeur() {
      const op = opts[index(valeur)];
      const sv = bouton.querySelector('.lc-val');
      sv.innerHTML = '';
      if (!op) return;
      sv.appendChild(C.el('span', { class: 'lc-v-titre', texte: op.court || op.titre }));
      if (op.code) sv.appendChild(C.el('code', { class: 'lc-code', texte: op.code }));
      opts.forEach(x => x.el.setAttribute('aria-selected', String(x === op)));
    }
    function definir(v, silencieux) {
      if (index(v) < 0) return;
      valeur = v; afficherValeur();
      if (!silencieux && o.onChange) o.onChange(v);
    }
    function activer(i, defiler) {
      if (i < 0 || i >= opts.length) return;
      actif = i;
      opts.forEach((op, k) => op.el.classList.toggle('actif', k === i));
      bouton.setAttribute('aria-activedescendant', opts[i].el.id);
      const op = opts[i];
      det.innerHTML = o.details ? o.details(op.v) : '';
      const ch = C.el('button', { type: 'button', class: 'lc-choisir', texte: String(op.v) === String(valeur) ? T('Cas affiché') : T('Choisir ce cas') });
      ch.addEventListener('click', () => choisir(i, true));
      det.appendChild(ch);
      if (defiler) { const e = op.el, top = e.offsetTop - lb.offsetTop; if (top < lb.scrollTop) lb.scrollTop = top - 4; else if (top + e.offsetHeight > lb.scrollTop + lb.clientHeight) lb.scrollTop = top + e.offsetHeight - lb.clientHeight + 4; }
    }
    function placer() {
      pop.classList.remove('lc-haut');
      if (window.innerWidth <= 760) return;   // téléphone : feuille fixée en bas de l'écran (CSS)
      const r = bouton.getBoundingClientRect(), h = pop.offsetHeight;
      if (r.bottom + h + 12 > window.innerHeight && r.top - h - 12 > 0) pop.classList.add('lc-haut');
      else if (r.bottom + h + 12 > window.innerHeight && r.top > window.innerHeight - r.bottom) pop.classList.add('lc-haut');
      // ne pas déborder à droite
      pop.style.left = ''; const pr = pop.getBoundingClientRect();
      if (pr.right > window.innerWidth - 8) pop.style.left = Math.min(0, window.innerWidth - 8 - pr.right) + 'px';
    }
    function ouvrir() {
      if (ouvert) return;
      ouvert = true; pop.hidden = false; bouton.setAttribute('aria-expanded', 'true'); hote.classList.add('ouvert');
      activer(Math.max(0, index(valeur)), true); placer();
      document.addEventListener('pointerdown', dehors, true);
    }
    function fermer(rendreFocus) {
      if (!ouvert) return;
      ouvert = false; pop.hidden = true; bouton.setAttribute('aria-expanded', 'false'); bouton.removeAttribute('aria-activedescendant'); hote.classList.remove('ouvert');
      document.removeEventListener('pointerdown', dehors, true);
      if (rendreFocus) bouton.focus();
    }
    function choisir(i, rendreFocus) { const v = opts[i].v, change = String(v) !== String(valeur); fermer(rendreFocus); if (change) definir(v); }
    function dehors(ev) { if (!hote.contains(ev.target)) fermer(false); }
    bouton.addEventListener('click', () => (ouvert ? fermer(false) : ouvrir()));
    bouton.addEventListener('keydown', ev => {
      const k = ev.key, n = opts.length;
      if (!ouvert) {
        if (['ArrowDown', 'ArrowUp', 'Enter', ' ', 'Home', 'End'].includes(k)) { ev.preventDefault(); ouvrir(); if (k === 'Home') activer(0, true); if (k === 'End') activer(n - 1, true); }
        return;
      }
      if (k === 'ArrowDown') { ev.preventDefault(); activer(Math.min(n - 1, actif + 1), true); }
      else if (k === 'ArrowUp') { ev.preventDefault(); activer(Math.max(0, actif - 1), true); }
      else if (k === 'Home') { ev.preventDefault(); activer(0, true); }
      else if (k === 'End') { ev.preventDefault(); activer(n - 1, true); }
      else if (k === 'PageDown') { ev.preventDefault(); activer(Math.min(n - 1, actif + 8), true); }
      else if (k === 'PageUp') { ev.preventDefault(); activer(Math.max(0, actif - 8), true); }
      else if (k === 'Enter' || k === ' ') { ev.preventDefault(); choisir(actif, true); }
      else if (k === 'Escape') { ev.preventDefault(); fermer(true); }
      else if (k === 'Tab') { choisir(actif, false); }
      else if (k.length === 1 && /\S/.test(k)) {   // recherche par lettres
        const t = performance.now(); cherche = (t - tCherche < 700 ? cherche : '') + k.toLowerCase(); tCherche = t;
        const j = opts.findIndex((op, q) => q !== actif && op.titre.toLowerCase().startsWith(cherche));
        if (j >= 0) activer(j, true);
      }
    });
    window.addEventListener('resize', () => { if (ouvert) placer(); });
    remplir(o.options || [], o.valeur);
    return {
      valeur: () => valeur,
      definir: (v, silencieux) => definir(v, silencieux),
      options: (liste, v) => remplir(liste, v),
      ouvrir, fermer, bouton, liste: lb, details: det
    };
  };
})();
