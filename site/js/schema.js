/* Schéma du système en boucle fermée, dessiné sur la fusée (section « Le problème »).
   Silhouette à l'échelle tirée du profil de la CAO (params/profil_ext.json) ; signaux x, z, x̂, u ; contraintes dures en rouge
   à l'endroit où elles agissent. Deux mises en page (large, étroite). Au survol ou au toucher, les signaux circulent
   (SMIL, rien ne bouge sans action ; prefers-reduced-motion : jamais). */
(function () {
  'use strict';
  const C = window.COMMUN, NS = 'http://www.w3.org/2000/svg', T = (s, p) => window.T(s, p);
  const ENCRE = '#1C2541', ENCRE2 = '#4A5470', PLA = '#2156F2', BUTEE = '#C8423B', ARDOISE = '#717A8C', VIS = '#3FB52A';
  const SERIF = '"Source Serif 4", Georgia, serif', SANS = 'Archivo, "Helvetica Neue", Arial, sans-serif';

  function S(tag, a, parent, texte) {
    const e = document.createElementNS(NS, tag);
    C.peindre(e, a);
    if (texte !== undefined) e.textContent = texte;
    if (parent) parent.appendChild(e);
    return e;
  }
  // texte avec variables mathématiques : segments [texte, style] ; style 'v' = variable (serif italique), 'i' = indice, 'r' = romain
  // (TX : texte SVG ; T : traduction, js/i18n.js)
  function TX(parent, x, y, segs, a) {
    const t = S('text', Object.assign({ x, y, 'font-family': SANS, 'font-size': 13, fill: ENCRE }, a || {}), parent);
    segs.forEach(sg => {
      if (typeof sg === 'string') sg = [sg, 'r'];
      const [txt, st] = sg;
      const sp = S('tspan', {}, t, txt);
      if (st === 'v') { sp.setAttribute('font-family', SERIF); sp.setAttribute('font-style', 'italic'); sp.setAttribute('font-size', '1.18em'); }
      if (st === 'V') { sp.setAttribute('font-family', SERIF); sp.setAttribute('font-style', 'italic'); sp.setAttribute('font-size', '1.18em'); sp.setAttribute('font-weight', '600'); }
      if (st === 'i') { sp.setAttribute('font-family', SERIF); sp.setAttribute('font-style', 'italic'); sp.setAttribute('font-size', '.78em'); sp.setAttribute('baseline-shift', 'sub'); }
      if (st === 'b') sp.setAttribute('font-weight', '650');
    });
    return t;
  }
  const fl = (x, y) => x.toFixed(1) + ',' + y.toFixed(1);

  // ------------------------------------------------------------------ la fusée (repère local en mm : x radial, y axial vers le nez)
  // profil extérieur : params/profil_ext.json (r_max par tranche de 4 mm), simplifié en ses sommets
  const PROFIL = [[82.6, -88], [82.6, 86.5], [80.4, 98.5], [74.4, 110.5], [65.1, 122.5], [55.7, 134.5], [46.3, 146.5], [37.0, 158.5],
    [32.7, 170.5], [32.7, 338.5], [32.6, 350.5], [32.4, 362.5], [31.9, 374.5], [31.1, 386.5], [30.2, 398.5], [29.0, 410.5],
    [27.5, 422.5], [25.9, 434.5], [23.9, 446.5], [21.8, 458.5], [19.4, 470.5], [11.9, 482.5], [0, 487]];
  const AILERON = [[82.6, -15], [88.1, -21.5], [103.4, -33.5], [118.7, -45.5], [150.7, -57.5], [154.0, -69.5], [154.5, -81.5],
    [154.5, -93.5], [152.7, -103], [146, -103], [118, -88], [82.6, -79]];
  function fusee(g, delta) {
    const corps = PROFIL.map(p => fl(p[0], p[1])).concat(PROFIL.slice().reverse().map(p => fl(-p[0], p[1])));
    // ailerons (deux de profil, le troisième de face, plus clair) et patins
    const ail = s => 'M' + AILERON.map(p => fl(s * p[0], p[1])).join('L') + 'Z';
    S('path', { d: ail(1), fill: '#B9CBFB', stroke: PLA, 'stroke-width': 1.4, 'vector-effect': 'non-scaling-stroke' }, g);
    S('path', { d: ail(-1), fill: '#B9CBFB', stroke: PLA, 'stroke-width': 1.4, 'vector-effect': 'non-scaling-stroke' }, g);
    [-1, 1].forEach(s => S('rect', { x: s > 0 ? 138 : -162, y: -106, width: 24, height: 5, rx: 2, fill: PLA }, g));
    // corps : partie haute pleine, cage d'admission et jupe ajourées
    S('path', { d: 'M' + corps.join('L') + 'Z', fill: '#DCE5FD', stroke: PLA, 'stroke-width': 1.6, 'vector-effect': 'non-scaling-stroke' }, g);
    const fenetres = S('g', { fill: '#F4F6F9' }, g);
    [[-80, -20], [-6, 40], [52, 80]].forEach(([z0, z1]) => [-71, -36, 0, 36].forEach(x0 => S('rect', { x: x0 + 3, y: z0, width: 29, height: z1 - z0, rx: 3 }, fenetres)));
    // bloc moteur coaxial vu à travers la cage, sur le cardan (tourne de δ autour du pivot)
    const bloc = S('g', { class: 'cardan-bloc' }, g);
    bloc.setAttribute('transform', 'rotate(' + delta.toFixed(2) + ')');
    S('rect', { x: -15, y: 8, width: 30, height: 30, rx: 4, fill: '#2A2D36' }, bloc);
    S('rect', { x: -15, y: -38, width: 30, height: 30, rx: 4, fill: '#2A2D36' }, bloc);
    S('rect', { x: -6, y: -8, width: 12, height: 16, fill: '#3B4152' }, bloc);
    [49.6, -49.6].forEach(z => S('ellipse', { cx: 0, cy: z, rx: 64.7, ry: 3.2, fill: '#15171C', opacity: 0.85 }, bloc));
    S('line', { x1: 0, y1: -95, x2: 0, y2: 95, stroke: ENCRE, 'stroke-width': 0.8, 'stroke-dasharray': '3 3', 'vector-effect': 'non-scaling-stroke', opacity: 0.6 }, bloc);
    // pivot du cardan
    S('circle', { cx: 0, cy: 0, r: 7, fill: '#F4F6F9', stroke: ENCRE, 'stroke-width': 1.2, 'vector-effect': 'non-scaling-stroke' }, g);
    S('circle', { cx: 0, cy: 0, r: 2.2, fill: ENCRE }, g);
    return bloc;
  }

  // ------------------------------------------------------------------ éléments du schéma
  function bloc(g, x, y, l, h, titre, sous, coul) {
    const b = S('g', { class: 'schema-bloc' }, g);
    S('rect', { x, y, width: l, height: h, fill: '#FBFCFD', stroke: coul || ENCRE, 'stroke-width': 1.4 }, b);
    S('rect', { x, y, width: 4, height: h, fill: coul || ENCRE }, b);
    TX(b, x + 16, y + h / 2 - (sous ? 4 : -5), titre, { 'font-size': 15, 'font-weight': 650 });
    if (sous) TX(b, x + 16, y + h / 2 + 15, [sous], { 'font-size': 12, fill: ENCRE2 });
    return b;
  }
  function fleche(defs) {
    const m = S('marker', { id: 'sch-fl', viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 8, markerHeight: 8, orient: 'auto-start-reverse', markerUnits: 'userSpaceOnUse' }, defs);
    S('path', { d: 'M0,1L10,5L0,9z', fill: ENCRE }, m);
    const m2 = S('marker', { id: 'sch-fl-u', viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 9, markerHeight: 9, orient: 'auto-start-reverse', markerUnits: 'userSpaceOnUse' }, defs);
    S('path', { d: 'M0,1L10,5L0,9z', fill: PLA }, m2);
    const m3 = S('marker', { id: 'sch-fl-w', viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 8, markerHeight: 8, orient: 'auto', markerUnits: 'userSpaceOnUse' }, defs);
    S('path', { d: 'M0,1L10,5L0,9z', fill: ARDOISE }, m3);
    const m4 = S('marker', { id: 'sch-fl-t', viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 11, markerHeight: 11, orient: 'auto', markerUnits: 'userSpaceOnUse' }, defs);
    S('path', { d: 'M0,0L10,5L0,10z', fill: ENCRE }, m4);
  }
  // glyphes de schéma-bloc : saturation, retard
  function glypheSat(g, x, y, t) {
    S('rect', { x: x - t / 2, y: y - t / 2, width: t, height: t, fill: '#FBFCFD', stroke: BUTEE, 'stroke-width': 1.4 }, g);
    const k = t * 0.32;
    S('path', { d: 'M' + fl(x - k * 1.25, y + k * 0.7) + 'L' + fl(x - k * 0.6, y + k * 0.7) + 'L' + fl(x + k * 0.6, y - k * 0.7) + 'L' + fl(x + k * 1.25, y - k * 0.7), fill: 'none', stroke: BUTEE, 'stroke-width': 1.6 }, g);
    S('line', { x1: x - k * 1.3, x2: x + k * 1.3, y1: y, y2: y, stroke: BUTEE, 'stroke-width': 0.6, opacity: 0.5 }, g);
    S('line', { x1: x, x2: x, y1: y - k * 1.3, y2: y + k * 1.3, stroke: BUTEE, 'stroke-width': 0.6, opacity: 0.5 }, g);
  }
  function glypheRetard(g, x, y, t) {
    S('rect', { x: x - t / 2, y: y - t / 2, width: t, height: t, fill: '#FBFCFD', stroke: ENCRE, 'stroke-width': 1.4 }, g);
    TX(g, x, y + 5, [['e', 'v'], ['−s t', 'r']], { 'text-anchor': 'middle', 'font-size': 11 });
    const tt = g.lastChild; tt.childNodes[1].setAttribute('baseline-shift', 'super'); tt.childNodes[1].setAttribute('font-size', '.8em');
    tt.childNodes[1].setAttribute('font-family', SERIF); tt.childNodes[1].setAttribute('font-style', 'italic');
  }
  function vent(g, x, y, l, n, ecart) {
    for (let k = 0; k < n; k++) {
      const yy = y + k * ecart, d = 'M' + fl(x, yy) + ' q' + (l / 6) + ',-7 ' + (l / 3) + ',0 t' + (l / 3) + ',0 t' + (l / 3 - 6) + ',0';
      S('path', { d, fill: 'none', stroke: ARDOISE, 'stroke-width': 1.6, 'marker-end': 'url(#sch-fl-w)', 'stroke-linecap': 'round' }, g);
    }
  }
  function impulsions(g, chemin, coul, n, duree) {
    const id = 'sch-ch-' + Math.random().toString(36).slice(2, 8);
    chemin.setAttribute('id', id);
    const anims = [];
    for (let k = 0; k < n; k++) {
      const c = S('circle', { r: 4, fill: coul, opacity: 0, class: 'impulsion' }, g);
      const am = S('animateMotion', { dur: duree + 's', begin: 'indefinite', repeatCount: 'indefinite', rotate: 'auto' }, c);
      S('mpath', { href: '#' + id }, am);
      const op = S('animate', { attributeName: 'opacity', values: '0;1;1;0', keyTimes: '0;0.08;0.9;1', dur: duree + 's', begin: 'indefinite', repeatCount: 'indefinite' }, c);
      anims.push({ am, op, decal: k * duree / n });
    }
    return anims;
  }

  // ------------------------------------------------------------------ mise en page
  function dessiner(el) {
    const larg = el.clientWidth || 900, etroit = larg < 700;
    const W = etroit ? 400 : 1180, H = etroit ? 680 : 612;
    el.innerHTML = '';
    const svg = S('svg', { viewBox: '0 0 ' + W + ' ' + H, role: 'img', class: 'schema-svg', 'aria-label': T('Schéma : la fusée et ses perturbations, les capteurs, le filtre de Kalman, le contrôleur et la commande, avec les contraintes dures') }, el);
    const defs = S('defs', {}, svg);
    fleche(defs);
    const g = S('g', { 'font-family': SANS }, svg);
    const L = etroit ? {
      eq: [20, 34], piv: [200, 470], s: 0.36, theta: 9, delta: 7, sol: 600,
      kal: [16, 96, 172, 56], pi: [212, 96, 172, 56], bus: [150, 362],
      vent: [20, 410, 70, 3, 22]
    } : {
      eq: [44, 58], piv: [372, 396], s: 0.62, theta: 10, delta: 8, sol: 566,
      kal: [790, 222, 200, 60], pi: [790, 394, 280, 62], bus: [520, 252],
      vent: [56, 300, 130, 3, 30]
    };
    const [px, py] = L.piv, s = L.s, th = L.theta * Math.PI / 180;
    const axe = [Math.sin(th), -Math.cos(th)];                       // direction du nez dans le SVG
    // P(r, z) : point du repère de la fusée (mm) -> SVG ; r selon l'horizontale de la fusée, z selon son axe
    const Pt = (r, z) => [px + s * (r * Math.cos(th) - z * -Math.sin(th)), py + s * (r * Math.sin(th) - z * Math.cos(th))];

    // --- équation du système
    TX(g, L.eq[0], L.eq[1], [['x', 'V'], ['t+1', 'i'], '  =  ', ['f', 'v'], ' (', ['x', 'v'], ['t', 'i'], ', ', ['u', 'v'], ['t', 'i'], ', ', ['w', 'v'], ['t', 'i'], ')'], { 'font-size': etroit ? 19 : 24, 'font-weight': 500 });
    TX(g, L.eq[0], L.eq[1] + (etroit ? 20 : 24), [T('fusée à 6 degrés de liberté, 20 états, Runge-Kutta 4 à 500 Hz')], { 'font-size': etroit ? 11.5 : 13, fill: ENCRE2 });

    // --- sol, cible, toucher
    const solX0 = etroit ? 14 : 40, solX1 = etroit ? 386 : 640, cx = Pt(0, -106)[0] + (etroit ? 6 : 10);
    S('line', { x1: solX0, x2: solX1, y1: L.sol, y2: L.sol, stroke: ENCRE, 'stroke-width': 1.4 }, g);
    for (let x = solX0; x < solX1; x += 12) S('line', { x1: x, x2: x - 8, y1: L.sol, y2: L.sol + 8, stroke: ENCRE2, 'stroke-width': 0.8, opacity: 0.6 }, g);
    const rc = 500 * s * (etroit ? 0.22 : 0.18);                       // ±0,5 m (pas à l'échelle de la fusée : repère)
    S('ellipse', { cx, cy: L.sol, rx: rc, ry: rc * 0.18, fill: 'rgba(89,217,59,.18)', stroke: VIS, 'stroke-width': 2 }, g);
    const yTo = L.sol + (etroit ? 30 : 32);
    const toucher = etroit
      ? [[T('posé si : ≤ 0,5 m de la cible, |'), 'r'], ['v', 'v'], ['z', 'i'], [T('| ≤ 1 m/s,'), 'r']]
      : [[T('toucher : ≤ 0,5 m de la cible, |'), 'r'], ['v', 'v'], ['z', 'i'], [T('| ≤ 1 m/s, inclinaison ≤ 5°, ‖'), 'r'], ['ω', 'v'], [T('‖ ≤ 0,5 rad/s, sans basculer'), 'r']];
    TX(g, cx, yTo, toucher, { 'text-anchor': 'middle', fill: BUTEE, 'font-size': etroit ? 12 : 13, 'font-weight': 600 });
    if (etroit) TX(g, cx, yTo + 17, [[T('inclinaison ≤ 5°, ‖'), 'r'], ['ω', 'v'], [T('‖ ≤ 0,5 rad/s'), 'r']], { 'text-anchor': 'middle', fill: BUTEE, 'font-size': 12, 'font-weight': 600 });

    // --- perturbations
    const [vx, vy, vl, vn, ve] = L.vent;
    vent(g, vx, vy, vl, vn, ve);
    TX(g, vx, vy - 22, [['w', 'V'], ['t', 'i'], '  ' + T('perturbations')], { 'font-size': 14, 'font-weight': 650, fill: ARDOISE });
    if (!etroit) {
      [T('vent moyen, turbulence'), T('de Dryden, rafales ; masse,'), T('CdG, poussée et retards'), T('tirés à chaque épisode')].forEach((l, k) =>
        TX(g, vx, vy + vn * ve + 2 + 16 * k, [l], { 'font-size': 12, fill: ENCRE2 }));
    }

    // --- jet sous la fusée et vecteur poussée
    const ang = th - L.delta * Math.PI / 180;                          // direction de la poussée (cardan braqué de δ)
    const ax = [Math.sin(ang), -Math.cos(ang)];
    const jet = S('g', { opacity: 0.55 }, g);
    for (let k = -2; k <= 2; k++) {
      const o = [px + k * 9 * Math.cos(ang), py + k * 9 * Math.sin(ang)];
      const d0 = 100 * s, d1 = (etroit ? 210 : 230) * s;
      S('line', { x1: o[0] - ax[0] * d0, y1: o[1] - ax[1] * d0, x2: o[0] - ax[0] * (d1 - Math.abs(k) * 12 * s), y2: o[1] - ax[1] * (d1 - Math.abs(k) * 12 * s), stroke: '#9DB4F5', 'stroke-width': 2, 'stroke-dasharray': '6 5', 'stroke-linecap': 'round' }, jet);
    }
    // --- la fusée
    const gf = S('g', { transform: 'translate(' + fl(px, py) + ') rotate(' + L.theta + ') scale(' + s + ',' + (-s) + ')' }, g);
    const blocCardan = fusee(gf, L.delta);
    // poussée T (s'exerce au pivot, selon l'axe du bloc moteur)
    const Lt = etroit ? 70 : 88;
    const t0 = [px - ax[0] * (Lt + 60 * s), py - ax[1] * (Lt + 60 * s)], t1 = [px - ax[0] * 62 * s, py - ax[1] * 62 * s];
    S('line', { x1: t0[0], y1: t0[1], x2: t1[0], y2: t1[1], stroke: ENCRE, 'stroke-width': 3, 'marker-end': 'url(#sch-fl-t)' }, g);
    TX(g, t0[0] - 6, t0[1] + 4, [['T', 'V']], { 'font-size': 16, 'text-anchor': 'end' });
    // contrainte de poussée
    TX(g, t0[0] + (etroit ? 16 : 22), t0[1] + (etroit ? 2 : 2), [['0 ≤ ', 'r'], ['T', 'v'], [etroit ? ' ≤ 25 N' : T(' ≤ 25 N   (poids 12,7 N)'), 'r']], { fill: BUTEE, 'font-size': 12.5, 'font-weight': 600 });
    // contrainte du cardan : ±15° commandés (tirets), butée à 19° (traits pleins), sous le pivot
    const coin = (deg, r) => { const an = th + deg * Math.PI / 180; return [px - Math.sin(an) * r, py + Math.cos(an) * r]; };
    const rr = (etroit ? 92 : 110);
    [15, -15].forEach(dg => { const q = coin(dg, rr); S('line', { x1: px, y1: py, x2: q[0], y2: q[1], stroke: BUTEE, 'stroke-width': 1.3, 'stroke-dasharray': '5 4' }, g); });
    [19, -19].forEach(dg => { const q0 = coin(dg, rr * 0.86), q1 = coin(dg, rr * 1.04); S('line', { x1: q0[0], y1: q0[1], x2: q1[0], y2: q1[1], stroke: BUTEE, 'stroke-width': 2.6 }, g); });
    const qa = coin(15, rr), qb = coin(-15, rr);
    S('path', { d: 'M' + fl(qa[0], qa[1]) + 'A' + rr + ',' + rr + ' 0 0 0 ' + fl(qb[0], qb[1]), fill: 'none', stroke: BUTEE, 'stroke-width': 1.3 }, g);
    const qc = coin(-19, rr * 1.04);
    if (etroit) {
      TX(g, 14, py + 72, [['|', 'r'], ['δ', 'v'], [T('| ≤ 15°, butée 19°'), 'r']], { fill: BUTEE, 'font-size': 12, 'font-weight': 600 });
      TX(g, 14, py + 88, [T('vitesse ≤ 364 °/s')], { fill: BUTEE, 'font-size': 12, 'font-weight': 600 });
    } else {
      const qd = [px - 32, L.sol - 42];
      TX(g, qd[0], qd[1], [[T('cardan : |'), 'r'], ['δ', 'v'], [T('| ≤ 15° commandé, butée à 19°'), 'r']], { fill: BUTEE, 'font-size': 12.5, 'font-weight': 600, 'text-anchor': 'end' });
      TX(g, qd[0], qd[1] + 16, [T('vitesse du cardan ≤ 364 °/s, retard 15 ms')], { fill: BUTEE, 'font-size': 12.5, 'font-weight': 600, 'text-anchor': 'end' });
    }
    // contrainte d'inclinaison : arc entre la verticale et l'axe, vers le nez
    const rn = (etroit ? 150 : 236);
    S('line', { x1: px, y1: py, x2: px, y2: py - rn - 16, stroke: ENCRE2, 'stroke-width': 1, 'stroke-dasharray': '2 4' }, g);
    const na = [px + Math.sin(th) * rn, py - Math.cos(th) * rn];
    S('path', { d: 'M' + fl(px, py - rn) + 'A' + rn + ',' + rn + ' 0 0 1 ' + fl(na[0], na[1]), fill: 'none', stroke: BUTEE, 'stroke-width': 1.6 }, g);
    TX(g, px - 8, py - rn - 4, [['θ', 'v'], [T(' ≤ 35° en vol'), 'r']], { fill: BUTEE, 'font-size': 12.5, 'font-weight': 600, 'text-anchor': 'end' });
    // repère de l'angle du cardan
    TX(g, px - ax[0] * 80 * s + (etroit ? -24 : -30), py - ax[1] * 80 * s + 4, [['δ', 'v']], { 'font-size': 15, fill: ENCRE });

    // --- capteurs sur la fusée, regroupés vers le bus z
    const capteurs = [[0, 250, 'centrale inertielle'], [0, 300, 'baromètre'], [0, 335, 'GPS'], [40, 70, 'régimes, codeurs'], [0, -88, 'télémètre']];
    const [bx, by] = L.bus;
    capteurs.forEach(([r, z]) => {
      const q = Pt(r, z);
      S('line', { x1: q[0], y1: q[1], x2: bx, y2: by, stroke: ENCRE, 'stroke-width': 0.8, opacity: 0.45 }, g);
      S('circle', { cx: q[0], cy: q[1], r: 3.4, fill: ENCRE, stroke: '#F4F6F9', 'stroke-width': 1.2 }, g);
    });
    // faisceau du télémètre vers le sol
    const qt = Pt(0, -88);
    S('line', { x1: qt[0], y1: qt[1], x2: qt[0] + (L.sol - qt[1]) * Math.tan(th) * 0.0, y2: L.sol, stroke: BUTEE, 'stroke-width': 1, 'stroke-dasharray': '1 4', opacity: 0.8 }, g);
    S('circle', { cx: bx, cy: by, r: 4, fill: ENCRE }, g);

    // --- chaîne d'information : mesures z -> Kalman -> x̂ -> contrôleur -> u -> cardan et moteurs
    const [kx, ky, kl, kh] = L.kal, [qx, qy, ql, qh] = L.pi;
    bloc(g, kx, ky, kl, kh, [T('Filtre de Kalman')], T('estimateur commun'), ENCRE);
    bloc(g, qx, qy, ql, qh, [['π', 'V'], '(', ['x̂', 'v'], ['t', 'i'], ')  ' + T('contrôleur')], etroit ? T('MPC, politique, LQR, PID') : T('MPC, politique apprise, LQR ou PID'), PLA);
    const sig = S('g', { fill: 'none' }, g);
    let cz, cxh, cu;
    if (!etroit) {
      cz = S('path', { d: 'M' + fl(bx, by) + 'L' + fl(kx - 2, by), stroke: ENCRE, 'stroke-width': 1.8, 'marker-end': 'url(#sch-fl)' }, sig);
      TX(g, bx + 18, by - 12, [['z', 'V'], ['t', 'i'], '  ' + T('mesures bruitées et retardées')], { 'font-size': 13, 'font-weight': 600 });
      TX(g, bx + 18, by + 22, [T('centrale inertielle, baromètre (20 ms),')], { 'font-size': 11.5, fill: ENCRE2 });
      TX(g, bx + 18, by + 37, [T('GPS (100 ms, 10 Hz), télémètre (≤ 8 m),')], { 'font-size': 11.5, fill: ENCRE2 });
      TX(g, bx + 18, by + 52, [T('flux optique, régimes, codeurs du cardan')], { 'font-size': 11.5, fill: ENCRE2 });
      const xr = kx + 140;
      cxh = S('path', { d: 'M' + fl(xr, ky + kh) + 'L' + fl(xr, qy - 2), stroke: ENCRE, 'stroke-width': 1.8, 'marker-end': 'url(#sch-fl)' }, sig);
      TX(g, xr + 12, ky + kh + 52, [['x̂', 'V'], ['t', 'i'], '  ' + T('état estimé, 100 Hz')], { 'font-size': 13, 'font-weight': 600 });
      // u : vers la gauche, saturations et retard, jusqu'au cardan
      const yu = qy + qh / 2, xe = Pt(82.6, 0)[0] + 4, ye = Pt(82.6, 0)[1];
      cu = S('path', { d: 'M' + fl(qx, yu) + 'L' + fl(xe + 40, yu) + 'L' + fl(xe, ye), stroke: PLA, 'stroke-width': 2.2, 'marker-end': 'url(#sch-fl-u)' }, sig);
      const xg1 = qx - 80, xg2 = qx - 170;
      glypheRetard(g, xg1, yu, 34); glypheSat(g, xg2, yu, 34);
      TX(g, xg1, yu + 34, [T('retard 15 ms (servos),')], { 'text-anchor': 'middle', 'font-size': 11.5, fill: ENCRE2 });
      TX(g, xg1, yu + 49, [T('10 ms (moteurs)')], { 'text-anchor': 'middle', 'font-size': 11.5, fill: ENCRE2 });
      TX(g, xg2, yu + 34, [T('saturations')], { 'text-anchor': 'middle', 'font-size': 11.5, fill: BUTEE, 'font-weight': 600 });
      TX(g, xe + 44, yu - 42, [['u', 'V'], ['t', 'i'], ' = (', ['δ', 'v'], ['x,c', 'i'], ', ', ['δ', 'v'], ['y,c', 'i'], ', ', ['g', 'v'], ['h', 'i'], ', ', ['g', 'v'], ['b', 'i'], ')'], { 'font-size': 14, 'font-weight': 600, fill: PLA });
      TX(g, xe + 44, yu - 25, [T('consignes du cardan, gaz des deux moteurs')], { 'font-size': 11.5, fill: ENCRE2 });
      TX(g, qx + 16, qy + qh + 22, [T('mêmes capteurs, estimateur et contraintes pour toutes les méthodes')], { 'font-size': 11.5, fill: ENCRE2 });
      const xv = px - 50;
      TX(g, xv, 236, [['x', 'V'], ['t', 'i'], '  ' + T('état vrai')], { 'font-size': 13, 'font-weight': 600, 'text-anchor': 'end' });
      TX(g, xv, 252, [T('position, vitesse, attitude, rotation,')], { 'font-size': 11.5, fill: ENCRE2, 'text-anchor': 'end' });
      TX(g, xv, 267, [T('cardan, régimes, charge de la batterie')], { 'font-size': 11.5, fill: ENCRE2, 'text-anchor': 'end' });
    } else {
      cz = S('path', { d: 'M' + fl(bx, by) + 'L' + fl(bx - 50, by - 60) + 'L' + fl(kx + 56, ky + kh + 2), stroke: ENCRE, 'stroke-width': 1.8, 'marker-end': 'url(#sch-fl)' }, sig);
      TX(g, 104, 196, [['z', 'V'], ['t', 'i'], '  ' + T('mesures bruitées,')], { 'font-size': 13, 'font-weight': 600 });
      TX(g, 104, 212, [T('retardées : baromètre 20 ms,')], { 'font-size': 11.5, fill: ENCRE2 });
      TX(g, 104, 227, [T('GPS 100 ms, télémètre ≤ 8 m')], { 'font-size': 11.5, fill: ENCRE2 });
      cxh = S('path', { d: 'M' + fl(kx + kl, ky + kh / 2) + 'L' + fl(qx - 2, qy + qh / 2), stroke: ENCRE, 'stroke-width': 1.8, 'marker-end': 'url(#sch-fl)' }, sig);
      TX(g, kx + kl + 12, ky - 10, [['x̂', 'V'], ['t', 'i'], '  ' + T('état estimé')], { 'font-size': 13, 'font-weight': 600, 'text-anchor': 'middle' });
      const xu = qx + ql - 30, xe = Pt(82.6, 30)[0] + 4, ye = Pt(82.6, 30)[1];
      cu = S('path', { d: 'M' + fl(xu, qy + qh) + 'L' + fl(xu, ye - 36) + 'L' + fl(xe, ye), stroke: PLA, 'stroke-width': 2.2, 'marker-end': 'url(#sch-fl-u)' }, sig);
      glypheSat(g, xu, 200, 28); glypheRetard(g, xu, 252, 28);
      TX(g, xu - 22, 204, [T('saturations')], { 'font-size': 11, fill: BUTEE, 'font-weight': 600, 'text-anchor': 'end' });
      TX(g, xu - 22, 256, [T('retard 15 ms')], { 'font-size': 11, fill: ENCRE2, 'text-anchor': 'end' });
      TX(g, xu - 10, 310, [['u', 'V'], ['t', 'i'], ' = (', ['δ', 'v'], ['c', 'i'], ', ', ['g', 'v'], ')'], { 'font-size': 13, 'font-weight': 600, fill: PLA, 'text-anchor': 'end' });
      TX(g, xu - 10, 325, [T('cardan, gaz')], { 'font-size': 11, fill: ENCRE2, 'text-anchor': 'end' });
    }

    // --- animation au survol : les signaux circulent, le cardan répond
    const anims = [].concat(impulsions(g, cz, ENCRE, 3, 2.4), impulsions(g, cxh, ENCRE, 2, 2.0), impulsions(g, cu, PLA, 3, 2.4));
    const rot = S('animateTransform', { attributeName: 'transform', type: 'rotate', values: L.delta + ';' + (-L.delta - 4) + ';' + (L.delta + 6) + ';' + L.delta, keyTimes: '0;0.3;0.7;1', dur: '2.4s', begin: 'indefinite', repeatCount: 'indefinite', additive: 'replace' }, blocCardan);
    let actif = false;
    const marche = on => {
      if (C.reduit || on === actif) return;
      actif = on;
      el.classList.toggle('actif', on);
      anims.forEach(x => {
        if (on) { x.am.beginElementAt(x.decal); x.op.beginElementAt(x.decal); } else { x.am.endElement(); x.op.endElement(); }
      });
      if (on) rot.beginElement(); else rot.endElement();
    };
    el.onpointerenter = () => marche(true);
    el.onpointerleave = () => marche(false);
    el.onfocus = () => marche(true);
    el.onblur = () => marche(false);
    el.onclick = () => marche(!actif);
    return svg;
  }

  window.SCHEMA = { dessiner };
})();
