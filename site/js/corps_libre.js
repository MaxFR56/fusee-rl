/* Figure de corps libre de la fusée (section « La dynamique complète »), en SVG fait main.
   Silhouette du profil extérieur de la CAO (params/profil_ext.json, mêmes sommets que js/schema.js), à l'échelle, inclinée de θ ;
   bloc moteur braqué de δ autour du pivot P ; repères 𝒲 (sol) et ℬ (fusée) ; forces appliquées là où le simulateur les applique
   (fusee_rl/dynamique.py) : poussée T a(δ) au pivot, poids m g au CdG, air ingéré au point z_ram, aérodynamique répartie
   (résultante dessinée), sol aux patins (au contact seulement) ; couple de roulis autour de l'axe ; vent w et vitesse v.
   Couleurs : la table du thème (C.peindre) ; aucun mouvement. */
(function () {
  'use strict';
  const C = window.COMMUN, NS = 'http://www.w3.org/2000/svg', T = (s, p) => window.T(s, p);
  const ENCRE = '#1C2541', ENCRE2 = '#4A5470', PLA = '#2156F2', LAITON = '#B07A1F', ARDOISE = '#717A8C', BUTEE = '#C8423B';
  const SERIF = '"Source Serif 4", Georgia, serif', SANS = 'Archivo, "Helvetica Neue", Arial, sans-serif';
  const PROFIL = [[82.6, -88], [82.6, 86.5], [80.4, 98.5], [74.4, 110.5], [65.1, 122.5], [55.7, 134.5], [46.3, 146.5], [37.0, 158.5],
    [32.7, 170.5], [32.7, 338.5], [32.6, 350.5], [32.4, 362.5], [31.9, 374.5], [31.1, 386.5], [30.2, 398.5], [29.0, 410.5],
    [27.5, 422.5], [25.9, 434.5], [23.9, 446.5], [21.8, 458.5], [19.4, 470.5], [11.9, 482.5], [0, 487]];
  const AILERON = [[82.6, -15], [88.1, -21.5], [103.4, -33.5], [118.7, -45.5], [150.7, -57.5], [154.0, -69.5], [154.5, -81.5],
    [154.5, -93.5], [152.7, -103], [146, -103], [118, -88], [82.6, -79]];
  const Z_CDG = 141.5, Z_RAM = 50, Z_AERO = 230;

  function S(tag, a, parent, texte) {
    const e = document.createElementNS(NS, tag);
    C.peindre(e, a);
    if (texte !== undefined) e.textContent = texte;
    if (parent) parent.appendChild(e);
    return e;
  }
  // texte mathématique : segments [texte, style] ; 'v' variable (serif italique), 'b' vecteur (serif gras droit), 'i' indice
  // (TX : texte SVG ; T : traduction, js/i18n.js)
  function TX(parent, x, y, segs, a) {
    const t = S('text', Object.assign({ x, y, 'font-family': SANS, 'font-size': 17, fill: ENCRE }, a || {}), parent);
    segs.forEach(sg => {
      if (typeof sg === 'string') sg = [sg, 'r'];
      const [txt, st] = sg, sp = S('tspan', {}, t, txt);
      if (st === 'v') { sp.setAttribute('font-family', SERIF); sp.setAttribute('font-style', 'italic'); }
      if (st === 'b') { sp.setAttribute('font-family', SERIF); sp.setAttribute('font-weight', '700'); }
      if (st === 'i') { sp.setAttribute('font-family', SERIF); sp.setAttribute('font-size', '.72em'); sp.setAttribute('baseline-shift', 'sub'); }
      if (st === 'c') { sp.setAttribute('font-family', SERIF); sp.setAttribute('font-style', 'italic'); sp.setAttribute('font-size', '1.08em'); }
    });
    return t;
  }
  const fl = (p) => p[0].toFixed(1) + ',' + p[1].toFixed(1);

  function marqueurs(defs) {
    [['cl-fl', ENCRE], ['cl-fl-pla', PLA], ['cl-fl-ard', ARDOISE], ['cl-fl-lai', LAITON], ['cl-fl-but', BUTEE]].forEach(([id, c]) => {
      const m = S('marker', { id, viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 9, markerHeight: 9, orient: 'auto-start-reverse', markerUnits: 'userSpaceOnUse' }, defs);
      S('path', { d: 'M0,0.5L10,5L0,9.5z', fill: c }, m);
    });
  }
  function fleche(g, a, b, coul, id, l, tirets) {
    return S('line', { x1: a[0], y1: a[1], x2: b[0], y2: b[1], stroke: coul, 'stroke-width': l || 2.6, 'marker-end': 'url(#' + id + ')',
      'stroke-dasharray': tirets || 'none', 'stroke-linecap': 'round' }, g);
  }

  function dessiner(hote) {
    const L = hote.clientWidth || 560, etroit = L < 520, f = etroit ? 1.3 : 1;
    hote.innerHTML = '';
    const W = 640, H = 600;
    const svg = S('svg', { viewBox: '0 110 ' + W + ' ' + (H - 110), class: 'corps-libre', role: 'img',
      'aria-label': T('Figure de corps libre : fusée inclinée de thêta, poussée T a orientée par le cardan au pivot P, poids m g au centre de gravité G, aérodynamique, air ingéré, sol aux patins, couple de roulis, vent ; repères du sol et de la fusée.') }, hote);
    const defs = S('defs', {}, svg); marqueurs(defs);
    const th = 11 * Math.PI / 180, dl = -14 * Math.PI / 180, s = 0.62, P0 = [330, 470];
    const E = (x, y) => [P0[0] + s * (x * Math.cos(th) + y * Math.sin(th)), P0[1] + s * (x * Math.sin(th) - y * Math.cos(th))];
    const dirB = (x, y) => [x * Math.cos(th) + y * Math.sin(th), x * Math.sin(th) - y * Math.cos(th)];
    const add = (p, d, k) => [p[0] + d[0] * k, p[1] + d[1] * k];
    const fsz = v => v * f;
    // étiquette avec halo (lisible sur la fusée) et, si demandé, trait de rappel vers le point visé
    const halo = { stroke: '#F7F9FB', 'stroke-width': 4, 'paint-order': 'stroke', 'stroke-linejoin': 'round' };
    const etiq = (x, y, segs, a, vise) => {
      if (vise) S('line', { x1: vise[0][0], y1: vise[0][1], x2: vise[1][0], y2: vise[1][1], stroke: ENCRE2, 'stroke-width': 0.8, opacity: 0.7 }, svg);
      const o = Object.assign({}, halo, a || {}); o['font-size'] = fsz(o['font-size'] || 16);
      return TX(svg, x, y, segs, o);
    };
    // sol, cible
    const ySol = 575;
    S('line', { x1: 20, x2: W - 20, y1: ySol, y2: ySol, stroke: ENCRE2, 'stroke-width': 1.2 }, svg);
    for (let x = 30; x < W - 20; x += 16) S('line', { x1: x, x2: x - 9, y1: ySol, y2: ySol + 9, stroke: ENCRE2, 'stroke-width': 0.8, opacity: 0.5 }, svg);
    S('line', { x1: 110, x2: 200, y1: ySol - 1, y2: ySol - 1, stroke: '#3FB52A', 'stroke-width': 4 }, svg);
    // repère du sol W
    const O = [46, 540];
    fleche(svg, O, [O[0] + 58, O[1]], ENCRE, 'cl-fl', 1.8); fleche(svg, O, [O[0], O[1] - 58], ENCRE, 'cl-fl', 1.8);
    etiq(O[0] + 62, O[1] + 6, [['e', 'b'], ['x', 'i']]); etiq(O[0] + 8, O[1] - 52, [['e', 'b'], ['z', 'i']]);
    etiq(O[0] - 22, O[1] - 76, [T('sol : '), ['W', 'v']], { 'font-size': 13, fill: ENCRE2 });
    // vent
    [0, 1, 2].forEach(k => fleche(svg, [24, 160 + 30 * k], [96, 160 + 30 * k], ARDOISE, 'cl-fl-ard', 1.8));
    etiq(24, 146, [['w', 'b'], ' ' + T('vent')], { fill: ARDOISE, 'font-size': 15 });
    // verticale au pivot
    S('line', { x1: P0[0], y1: P0[1] + 16, x2: P0[0], y2: P0[1] - 175, stroke: ENCRE2, 'stroke-width': 1, 'stroke-dasharray': '4 4' }, svg);
    // ---- la fusée
    const g = S('g', { transform: 'translate(' + P0[0] + ',' + P0[1] + ') rotate(' + (th * 180 / Math.PI).toFixed(2) + ') scale(' + s + ',' + (-s) + ')' }, svg);
    const ail = sg => 'M' + AILERON.map(p => fl([sg * p[0], p[1]])).join('L') + 'Z';
    [1, -1].forEach(sg => S('path', { d: ail(sg), fill: '#B9CBFB', stroke: PLA, 'stroke-width': 1.3 / s }, g));
    [-1, 1].forEach(sg => S('rect', { x: sg > 0 ? 138 : -162, y: -106, width: 24, height: 6, rx: 2, fill: PLA }, g));
    const corps = PROFIL.map(fl).concat(PROFIL.slice().reverse().map(p => fl([-p[0], p[1]])));
    S('path', { d: 'M' + corps.join('L') + 'Z', fill: '#DCE5FD', stroke: PLA, 'stroke-width': 1.5 / s }, g);
    [[-80, -20], [-6, 40], [52, 80]].forEach(([z0, z1]) => [-71, -36, 0, 36].forEach(x0 => S('rect', { x: x0 + 3, y: z0, width: 29, height: z1 - z0, rx: 3, fill: '#F4F6F9' }, g)));
    const bloc = S('g', { transform: 'rotate(' + (-dl * 180 / Math.PI).toFixed(2) + ')' }, g);
    S('rect', { x: -15, y: 8, width: 30, height: 30, rx: 4, fill: '#2A2D36' }, bloc);
    S('rect', { x: -15, y: -38, width: 30, height: 30, rx: 4, fill: '#2A2D36' }, bloc);
    [49.6, -49.6].forEach(z => S('ellipse', { cx: 0, cy: z, rx: 64.7, ry: 3.2, fill: '#15171C', opacity: 0.85 }, bloc));
    const Pp = E(0, 0), G = E(0, Z_CDG), nez = E(0, 560);
    S('line', { x1: Pp[0], y1: Pp[1], x2: nez[0], y2: nez[1], stroke: ENCRE2, 'stroke-width': 1, 'stroke-dasharray': '7 4 2 4' }, svg);
    // ---- angles θ et δ au pivot
    const arc = (c, r, a0, a1, coul) => {
      const p0 = [c[0] + r * Math.sin(a0), c[1] - r * Math.cos(a0)], p1 = [c[0] + r * Math.sin(a1), c[1] - r * Math.cos(a1)];
      return S('path', { d: 'M' + fl(p0) + 'A' + r + ',' + r + ' 0 0 ' + (a1 > a0 ? 1 : 0) + ' ' + fl(p1), fill: 'none', stroke: coul, 'stroke-width': 1.6 }, svg);
    };
    arc(Pp, 175, 0, th, ENCRE); etiq(Pp[0] + 8, Pp[1] - 180, [['θ', 'v']], { 'font-size': 19 });
    const ang = th + dl, ua = [Math.sin(ang), -Math.cos(ang)];
    arc(Pp, 128, ang, th, BUTEE);
    etiq(Pp[0] + 128 * Math.sin(th) + 6, Pp[1] - 128 * Math.cos(th) + 4, [['δ', 'v']], { 'font-size': 19, fill: BUTEE });
    // ---- poussée au pivot
    const tip = add(Pp, ua, 118);
    fleche(svg, Pp, tip, PLA, 'cl-fl-pla', 4);
    etiq(214, 350, [['T', 'v'], ' ', ['a', 'b'], '(', ['δ', 'v'], ')'], { fill: PLA, 'font-size': 18, 'font-weight': 600 }, [[270, 352], add(tip, ua, -14)]);
    etiq(214, 368, [T('poussée, au pivot')], { fill: PLA, 'font-size': 12.5 });
    // ---- poids au CdG
    S('circle', { cx: G[0], cy: G[1], r: 8, fill: '#FBFCFD', stroke: ENCRE, 'stroke-width': 1.6 }, svg);
    S('path', { d: 'M' + G[0] + ',' + (G[1] - 8) + 'A8,8 0 0 1 ' + (G[0] + 8) + ',' + G[1] + 'L' + G[0] + ',' + G[1] + 'Z', fill: ENCRE }, svg);
    S('path', { d: 'M' + G[0] + ',' + (G[1] + 8) + 'A8,8 0 0 1 ' + (G[0] - 8) + ',' + G[1] + 'L' + G[0] + ',' + G[1] + 'Z', fill: ENCRE }, svg);
    const gb = [G[0], G[1] + 74];
    fleche(svg, [G[0], G[1] + 9], gb, ENCRE, 'cl-fl', 3);
    etiq(452, 412, ['−', ['m', 'v'], ' ', ['g', 'v'], ' ', ['e', 'b'], ['z', 'i'], T(' : poids')], { 'font-size': 15 }, [[448, 408], [G[0] + 3, G[1] + 50]]);
    etiq(452, 380, [['G', 'v'], T(' : CdG')], { 'font-size': 15, 'font-weight': 600 }, [[448, 376], [G[0] + 9, G[1] - 3]]);
    // ---- bras de levier r_P = −c
    const rm = [(G[0] + Pp[0]) / 2 + 4, (G[1] + Pp[1]) / 2];
    etiq(452, 444, [['r', 'b'], ['P', 'i'], ' = −', ['c', 'b']], { fill: LAITON, 'font-size': 15 }, [[448, 440], rm]);
    // pivot P et repère B
    S('circle', { cx: Pp[0], cy: Pp[1], r: 6, fill: '#F4F6F9', stroke: ENCRE, 'stroke-width': 1.4 }, svg);
    etiq(452, 476, [['P', 'v'], T(' : pivot')], { 'font-size': 15, 'font-weight': 600 }, [[448, 472], [Pp[0] + 7, Pp[1]]]);
    const bxe = add(Pp, dirB(1, 0), 62);
    fleche(svg, Pp, bxe, ENCRE, 'cl-fl', 1.6);
    etiq(bxe[0] - 6, bxe[1] + 22, [['b', 'b'], ['x', 'i']], { 'font-size': 15 });
    const bze = E(0, 500);
    etiq(452, 176, [['b', 'b'], ['z', 'i'], T(' : axe')], { 'font-size': 15 }, [[448, 172], bze]);
    etiq(452, 156, [T('repère '), ['B', 'v'], T(' de la fusée')], { 'font-size': 13, fill: ENCRE2 });
    // ---- air ingéré
    const pr = E(-70, Z_RAM), dperp = dirB(-1, 0), pre = add(pr, dperp, 56);
    fleche(svg, pr, pre, ARDOISE, 'cl-fl-ard', 2.4);
    etiq(130, 470, [['F', 'b'], ['ram', 'i'], T(' : air ingéré')], { fill: ARDOISE, 'font-size': 15 }, [[230, 462], pre]);
    // ---- aérodynamique (résultante)
    const pa = E(-30, Z_AERO), daero = [-0.62, -0.78], pae = add(pa, daero, 80);
    fleche(svg, pa, pae, ARDOISE, 'cl-fl-ard', 2.6);
    etiq(110, 248, [['F', 'b'], [T('aéro'), 'i']], { fill: ARDOISE, 'font-size': 16 }, [[166, 246], add(pae, daero, -10)]);
    etiq(110, 272, [T('24 bandes, portance,')], { fill: ARDOISE, 'font-size': 12.5 });
    etiq(110, 287, [T('traînée axiale, ailerons')], { fill: ARDOISE, 'font-size': 12.5 });
    // ---- hélices
    const ph = E(-60, -49.6);
    etiq(110, 420, [['Ω', 'v'], ['h', 'i'], ', ', ['Ω', 'v'], ['b', 'i'], T(' : hélices coaxiales')], { 'font-size': 14 }, [[236, 422], ph]);
    // ---- couple de roulis près du nez
    const pn = E(0, 400), rx = 34, ry = 9, rot = th * 180 / Math.PI;
    const gr = S('g', { transform: 'translate(' + fl(pn) + ') rotate(' + rot.toFixed(2) + ')' }, svg);
    S('path', { d: 'M' + (-rx) + ',0 A' + rx + ',' + ry + ' 0 1 0 ' + (rx * 0.7) + ',' + (-ry * 0.72), fill: 'none', stroke: LAITON, 'stroke-width': 2.2, 'marker-end': 'url(#cl-fl-lai)' }, gr);
    etiq(452, 226, [['M', 'b'], [T('roulis'), 'i']], { fill: LAITON, 'font-size': 16 }, [[448, 222], [pn[0] + rx, pn[1]]]);
    etiq(452, 252, [T('différence de régime')], { fill: LAITON, 'font-size': 12.5 });
    // ---- sol aux patins
    const pd = E(150, -106);
    fleche(svg, [pd[0], ySol - 2], [pd[0], ySol - 34], ENCRE2, 'cl-fl', 1.6, '4 3');
    etiq(pd[0] + 10, ySol - 18, [['F', 'b'], [T('sol'), 'i'], T(' au contact')], { fill: ENCRE2, 'font-size': 13 });
  }

  function init() {
    const hote = document.getElementById('corps-libre');
    if (!hote) return;
    dessiner(hote);
    let lg = hote.clientWidth;
    new ResizeObserver(() => { if (Math.abs(hote.clientWidth - lg) > 40) { lg = hote.clientWidth; dessiner(hote); } }).observe(hote);
  }
  window.CORPS_LIBRE = { init };
})();
