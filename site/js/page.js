/* Assemblage de la page : héros 3D, vols rejoués, graphiques, vues de côté, CAO, banc. Données : donnees/*.js. */
(function () {
  'use strict';
  const C = window.COMMUN, I = C.I, G = window.GRAPHES, V2 = window.VUE2D, $ = C.$, $$ = C.$$, T = (s, p) => window.T(s, p);
  if (!I) { console.error('donnees/index.js absent'); return; }
  const M = C.METH, VITESSES = [1, 0.5, 0.25, 2];

  function erreur(el, e) { if (el) el.textContent = T('Erreur de chargement : ') + (e && e.message ? e.message : e); console.error(e); }
  // 1, 0,5, 0,25, 2 (fr) ; 1, 0.5, 0.25, 2 (en)
  const vitesseTexte = v => C.fr(v, v < 1 ? 2 : 0).replace(/[.,]00$/, '').replace(/([.,])50$/, '$15');
  function boutonVitesse(b, cible) {
    let k = 0;
    b.addEventListener('click', () => { k = (k + 1) % VITESSES.length; cible.vitesse = VITESSES[k]; b.textContent = T('Vitesse {v}×', { v: vitesseTexte(VITESSES[k]) }); });
  }
  function descrDepart(dep) {
    const p = dep.pos, v = dep.vel;
    return T('départ à {z} m d\'altitude, {d} m de la cible, {v} m/s', { z: C.fr(p[2], 1), d: C.fr(Math.hypot(p[0], p[1]), 1), v: C.fr(Math.hypot(v[0], v[1], v[2]), 1) });
  }

  // ================================================================ légende des contrôleurs (héros, vols) : survol = isoler, clic = suivre
  function legende3d(el, meths, o) {
    el.innerHTML = '';
    const items = {};
    meths.forEach(m => {
      const b = C.el('button', { type: 'button', class: 'item', 'aria-pressed': String(m === o.principal), 'data-m': m });
      b.innerHTML = C.echantillon(m, o.clair) + '<b></b><span class="phrase"></span>';
      b.querySelector('b').textContent = M[m].nom;
      b.querySelector('.phrase').textContent = M[m].phrase;
      b.style.setProperty('--c', o.clair ? C.kv(M[m].c) : M[m].c3); if (o.clair) b.style.setProperty('--ct', C.kvTexte(M[m].c));
      b.addEventListener('pointerenter', () => o.survol(m));
      b.addEventListener('pointerleave', () => o.survol(null));
      b.addEventListener('focus', () => o.survol(m));
      b.addEventListener('blur', () => o.survol(null));
      b.addEventListener('click', () => o.choisir(m));
      el.appendChild(b); items[m] = b;
    });
    return {
      principal(m) { Object.keys(items).forEach(k => items[k].setAttribute('aria-pressed', String(k === m))); },
      survol(m) { Object.keys(items).forEach(k => items[k].classList.toggle('estompe', !!m && k !== m)); },
      absents(liste) { Object.keys(items).forEach(k => { items[k].disabled = liste.includes(k); }); }
    };
  }

  // ================================================================ héros
  async function heros() {
    const canvas = $('#heros-scene');
    const hud = {}; $$('#heros-hud [data-h]').forEach(e => { hud[e.dataset.h] = e; });
    const scene = new window.SceneVol(canvas, { hud, verdict: hud.verdict, boucle: !C.reduit, decalage: 0.17, fov: 44 });
    window._heros = scene;
    const choix = [];
    for (const bat of ['V', 'N', 'U-vent', 'U-modele']) {
      let d;
      try { d = await C.charger('v3_' + bat); } catch (e) { continue; }
      d.episodes.forEach((e, k) => choix.push({ bat, k, e }));
    }
    if (!choix.length) { erreur($('#heros-source'), 'traces 3D absentes'); return; }
    // vol par défaut : batterie V, politique et MPC posés, le plus loin de la cible au départ
    const okV = choix.filter(c => c.bat === 'V' && c.e.me.amortie48 && c.e.me.amortie48.s && c.e.me.mpc.s && c.e.me.lqr && c.e.me.lqr.s);
    const defaut = (okV.length ? okV : choix).slice().sort((a, b) => Math.hypot(b.e.dep.pos[0], b.e.dep.pos[1]) - Math.hypot(a.e.dep.pos[0], a.e.dep.pos[1]))[0];
    // liste des vols, groupés par cas d'étude ; survol d'une option = panneau de détails (js/cas.js)
    const optsVol = choix.map((c, i) => ({ v: i, groupe: '<b>' + C.nomCas(c.bat) + '</b> <code class="lc-code">' + c.bat + '</code>' + (['N', 'V'].includes(c.bat) ? '' : ' <span class="lc-nv">' + T('non vu') + '</span>'),
      titre: T('Épisode {i}, départ à {d} m de la cible', { i: c.e.i, d: C.fr(Math.hypot(c.e.dep.pos[0], c.e.dep.pos[1]), 1) }),
      court: C.nomCas(c.bat) + T(', épisode {i}', { i: c.e.i }), code: c.bat }));
    const sel = C.listeCas($('#heros-vol'), { etiquette: T('Vol rejoué'), options: optsVol, valeur: choix.indexOf(defaut),
      details: v => C.detailsBatterie(choix[+v].bat, choix[+v].e), onChange: () => lancer() });
    const meths = ['amortie48', 'mpc', 'lqr', 'cascade'];
    let principal = 'amortie48';
    const fant = $('#heros-fantomes');
    const leg = legende3d($('#heros-methodes'), meths, {
      principal, clair: false,
      survol: m => { scene.surligner(m); leg.survol(m); },
      choisir: m => suivre(m)
    });
    // en-tête du panneau des grandeurs : de quelle fusée s'agit-il (couleur + nom)
    function majHud(m) {
      const q = $('#heros-hud .hud-qui');
      q.innerHTML = C.echantillon(m, false) + '<b></b>';
      q.querySelector('b').textContent = M[m].nom;
      q.style.setProperty('--c', M[m].c3);
    }
    function suivre(m) { principal = m; leg.principal(m); majHud(m); lancer(true); }
    majHud(principal);
    scene.o.onSurvol = m => leg.survol(m);
    scene.o.onChoix = m => suivre(m);
    async function lancer(garder) {
      const c = choix[+sel.valeur()];
      const vols = meths.filter(m => c.e.me[m] && (m === principal || fant.checked)).map(m => ({ cle: m, trace: c.e.me[m], couleur: M[m].c3, principal: m === principal }));
      await scene.charger(vols, { garder: garder === true });
      $('#heros-source').textContent = T('Trace réelle du simulateur : {cas} ({code}), épisode {i}, {dep}.', { cas: C.nomCas(c.bat).toLowerCase(), code: c.bat, i: c.e.i, dep: descrDepart(c.e.dep) });
      if (garder === true) return;
      if (C.reduit) { scene.t = scene.duree; scene.fini = true; scene.demander(); }
      else scene.rejouer();
    }
    fant.addEventListener('change', () => lancer(true));
    $('#heros-rejouer').addEventListener('click', () => scene.rejouer());
    boutonVitesse($('#heros-vitesse'), scene);
    await lancer();
  }

  // ================================================================ schéma du système (js/schema.js)
  function schema() {
    const el = $('#schema-systeme');
    let l0 = 0;
    const faire = () => { const l = el.clientWidth; if (Math.abs(l - l0) < 2) return; l0 = l; window.SCHEMA.dessiner(el); };
    faire();
    new ResizeObserver(faire).observe(el);
  }

  // ================================================================ vols rejoués (section)
  async function vols() {
    const bats = Object.keys(I.vols3d || {});
    if (!bats.length) return;
    const sp = $('#vols-principal');
    // listes de cas maison (survol = détails) ; js/cas.js
    const sb = C.listeCas($('#vols-bat'), { etiquette: T('Cas d\'étude'), valeur: bats.includes('V') ? 'V' : bats[0],
      options: bats.map(b => ({ v: b, titre: C.nomCas(b), code: b, note: ['N', 'V'].includes(b) ? T('vu') : T('non vu') })),
      details: b => C.detailsBatterie(b), onChange: () => batterie() });
    const se = C.listeCas($('#vols-ep'), { etiquette: T('Épisode'), options: [], details: k => d ? C.detailsBatterie(sb.valeur(), d.episodes[+k]) : '', onChange: () => episode() });
    C.ORDRE.forEach(m => sp.appendChild(C.el('option', { value: m, texte: M[m].nom })));
    sp.value = 'amortie48';
    const canvas = $('#vols-scene');
    let courbes = null;
    const scene = new window.SceneVol(canvas, { boucle: false, proche: 4.5, ampleur: 0.8, onImage: t => courbes && courbes.curseur(t) });
    boutonVitesse($('#vols-vitesse'), scene);
    const choisir = m => { sp.value = m; leg.principal(m); episode(true); };
    const leg = legende3d($('#vols-legende'), C.ORDRE, { principal: 'amortie48', clair: true,
      survol: m => { scene.surligner(m); leg.survol(m); }, choisir });
    scene.o.onSurvol = m => leg.survol(m);
    scene.o.onChoix = choisir;
    let d = null;
    async function batterie() {
      d = await C.charger('v3_' + sb.valeur());
      se.options(d.episodes.map((e, k) => {
        const n = C.ORDRE.filter(m => e.me[m] && e.me[m].s).length;
        return { v: k, titre: T('Épisode {i}, départ à {d} m de la cible', { i: e.i, d: C.fr(Math.hypot(e.dep.pos[0], e.dep.pos[1]), 1) }), court: T('Épisode {i}', { i: e.i }), note: T('{n} posés sur {t}', { n, t: C.ORDRE.filter(m => e.me[m]).length }) };
      }), 0);
      await episode();
    }
    async function episode(garder) {
      const e = d.episodes[+se.valeur() || 0];
      const vs = C.ORDRE.filter(m => e.me[m]).map(m => ({ cle: m, trace: e.me[m], couleur: M[m].c3, principal: m === sp.value }));
      leg.absents(C.ORDRE.filter(m => !e.me[m]));
      await scene.charger(vs, { garder: garder === true });
      if (garder === true) return;
      $('#vols-info').textContent = T('{cas} ({code}), épisode {i} : {dep}, vent moyen {w} m/s', { cas: C.nomCas(sb.valeur()), code: sb.valeur(), i: e.i, dep: descrDepart(e.dep), w: C.fr(Math.hypot(e.vm[0], e.vm[1]), 1) });
      courbes = courbesVol($('#vols-courbes'), e);
      tuiles(e);
      // provenance en clair, jamais un chemin de fichier
      $('#vols-source').textContent = T('Source : traces enregistrées du simulateur, batterie {b} (graine de test {g} + indice) ; taux : 1 000 épisodes appariés de la batterie.', { b: sb.valeur(), g: I.graine_test });
      if (C.reduit) { scene.t = scene.duree; scene.fini = true; scene.demander(); } else scene.rejouer();
    }
    function tuiles(e) {
      const Tu = $('#vols-tuiles'); Tu.innerHTML = '';
      const st = I.stats[sb.valeur()];
      C.ORDRE.forEach(m => {
        if (!st || !st.taux[m]) return;
        const tr = e.me[m] ? C.decoder(e.me[m]) : null;
        const t = C.el('div', { class: 'tuile', style: 'border-left-color:' + M[m].c }, [
          C.el('span', { texte: M[m].nom }), C.el('b', { texte: C.pct(st.taux[m][0]) }),
          C.el('span', { texte: T('IC 95 % {a}-{b}', { a: C.fr(100 * st.taux[m][1], 1), b: C.fr(100 * st.taux[m][2], 1) }) })]);
        if (tr) t.appendChild(C.el('span', { class: 'issue ' + (tr.s ? '' : 'c-butee'), texte: T('Ce vol : ') + C.verdict(tr, { bas: true }) }));
        Tu.appendChild(t);
      });
    }
    sp.addEventListener('change', () => { leg.principal(sp.value); episode(true); });
    $('#vols-jouer').addEventListener('click', () => scene.rejouer());
    await batterie();
  }
  // trois petites courbes synchronisées avec la scène : altitude, angle du cardan, poussée
  function courbesVol(el, e) {
    el.innerHTML = '';
    const grille = C.el('div', { style: 'display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px' });
    el.appendChild(grille);
    const tm = Math.max(...C.ORDRE.filter(m => e.me[m]).map(m => C.decoder(e.me[m]).duree));
    const defs = [
      { titre: T('altitude du CdG (m)'), f: (tr, k) => tr.p[3 * k + 2], min: 0 },
      { titre: T('angle du cardan (°)'), f: (tr, k) => Math.hypot(tr.d[2 * k], tr.d[2 * k + 1]), min: 0, max: 20, lim: [15, T('course commandée')] },
      { titre: T('poussée totale (N)'), f: (tr, k) => tr.T[k], min: 0, lim: [9.81 * (e.m || 1.3), T('poids')] }];
    const cadres = defs.map(df => {
      const div = C.el('div', { class: 'panneau', style: 'padding:10px 12px' }); grille.appendChild(div);
      let ymax = df.max || 0;
      if (!df.max) C.ORDRE.forEach(m => { if (!e.me[m]) return; const tr = C.decoder(e.me[m]); for (let k = 0; k < tr.n; k++) ymax = Math.max(ymax, df.f(tr, k)); });
      const c = new G.Cadre(div, { l: 360, h: 170, m: [34, 10, 26, 40], x: { min: 0, max: tm, n: 5, format: v => C.fr(v, 0) + ' s' }, y: { min: 0, max: ymax * 1.08 || 1, n: 3, titre: df.titre } }).axes();
      if (df.lim && df.lim[0] < ymax * 1.08) { c.ligne([[0, df.lim[0]], [tm, df.lim[0]]], { stroke: '#C8423B', 'stroke-width': 1, 'stroke-dasharray': '3 3' }); c.texte(c.x1 - 2, c.Y(df.lim[0]) - 4, df.lim[1], { 'text-anchor': 'end', style: 'font-size:11px;fill:#C8423B' }); }
      C.ORDRE.slice().reverse().forEach(m => {
        if (!e.me[m]) return;
        const tr = C.decoder(e.me[m]), pts = [];
        for (let k = 0; k < tr.n; k++) pts.push([(k + 1) * tr.dt, df.f(tr, k)]);
        c.ligne(pts, { stroke: M[m].c, 'stroke-width': m === 'amortie48' || m === 'mpc' ? 2 : 1.3, opacity: 0.9 });
      });
      c.cur = G.S('line', { x1: c.x0, x2: c.x0, y1: c.y1, y2: c.y0, stroke: '#1C2541', 'stroke-width': 1 }, c.gHaut);
      return c;
    });
    const leg = C.el('div', { class: 'legende' });
    C.ORDRE.forEach(m => { if (e.me[m]) leg.appendChild(C.el('span', {}, [C.el('i', { style: 'background:' + M[m].c }), M[m].nom])); });
    el.appendChild(leg);
    return { curseur: t => cadres.forEach(c => { const x = c.X(Math.min(t, tm)); c.cur.setAttribute('x1', x); c.cur.setAttribute('x2', x); }) };
  }

  // ================================================================ résultats par batterie
  function resultats() {
    const el = $('#g-resultats'), bats = Object.keys(I.stats), meths = C.ORDRE;
    let g = 'taux';
    function dessiner() {
      const l = Math.max(340, Math.min(1180, el.clientWidth || 900)), etroit = (el.clientWidth || 900) < 640;
      const conf = {
        taux: { titre: T('succès (%)'), min: 0, max: 100, v: (b, m) => I.stats[b].taux[m] && [100 * I.stats[b].taux[m][0], 100 * I.stats[b].taux[m][1], 100 * I.stats[b].taux[m][2]] },
        cout: { titre: T('coût J moyen (échelle log)'), min: 10, max: 1000, log: true, v: (b, m) => I.stats[b].cout[m] && I.stats[b].cout[m] },
        violation: { titre: T('vols avec ≥ 1 violation (%)'), min: 0, max: 100, v: (b, m) => I.stats[b].violation[m] !== undefined && [100 * I.stats[b].violation[m]] }
      }[g];
      const c = new G.Cadre(el, { l, h: etroit ? 360 : 340, m: [34, 8, 46, 48], x: { bandes: true, min: 0, max: 1 }, y: { min: conf.min, max: conf.max, log: conf.log, titre: conf.titre, n: 5 } }).axes();
      const lb = (c.x1 - c.x0) / bats.length, lbar = lb * 0.84 / meths.length;
      bats.forEach((b, i) => {
        const x0 = c.x0 + i * lb + lb * 0.08;
        c.texte(c.x0 + (i + 0.5) * lb, c.y0 + 18, C.BATT_COURT[b], { 'text-anchor': 'middle', style: 'font-weight:600' });
        c.texte(c.x0 + (i + 0.5) * lb, c.y0 + 34, ['N', 'V'].includes(b) ? T('vu') : T('non vu'), { 'text-anchor': 'middle', style: 'font-size:11px;fill:#69728A' });
        meths.forEach((m, j) => {
          const v = conf.v(b, m); if (!v) return;
          const vv = Math.max(v[0], conf.min || 0.0001), x = x0 + j * lbar;
          const r = c.rect(x + 1, c.Y(vv), lbar - 2, c.y0 - c.Y(vv), { fill: M[m].c, rx: 1.5 });
          if (v.length === 3 && g === 'taux') G.S('line', { x1: x + lbar / 2, x2: x + lbar / 2, y1: c.Y(v[1]), y2: c.Y(v[2]), stroke: '#1C2541', 'stroke-width': 1.2 }, c.g);
          const n = I.stats[b].n[m];
          c.survol(r, '<b>' + M[m].nom + '</b>, ' + C.BATT_COURT[b] + '<br>' + (g === 'taux' ? T('{p} % [{a}-{b}], N = {n}', { p: C.fr(v[0], 1), a: C.fr(v[1], 1), b: C.fr(v[2], 1), n }) : g === 'cout' ? T('J moyen {j}', { j: C.fr(v[0], 1) }) : T('{p} % des vols', { p: C.fr(v[0], 1) })));
        });
      });
    }
    $$('#resultats [data-g]').forEach(b => b.addEventListener('click', () => { g = b.dataset.g; $$('#resultats [data-g]').forEach(x => x.setAttribute('aria-pressed', String(x === b))); dessiner(); }));
    const leg = $('#leg-resultats');
    meths.forEach(m => leg.appendChild(C.el('span', {}, [C.el('i', { style: 'background:' + M[m].c + ';height:10px;width:10px' }), M[m].nom])));
    dessiner();
    new ResizeObserver(() => dessiner()).observe(el);
    // tableau final
    const Tb = I.tableau, tb = $('#tableau-final');
    let h = '<table><thead><tr>' + Tb.colonnes.map((c, i) => '<th' + (i ? ' class="n"' : '') + '>' + T(c) + '</th>').join('') + '</tr></thead><tbody>';
    Tb.lignes.forEach(r => { h += '<tr>' + r.map((c, i) => '<td' + (i ? ' class="n"' : '') + '>' + (i ? C.nombreTexte(c) : T(c)).replace(/\*\*/g, '') + '</td>').join('') + '</tr>'; });
    tb.innerHTML = h + '</tbody></table>';
  }

  // ================================================================ horizon
  async function horizon() {
    const H = I.horizon, pts = H.points, curseur = $('#hz-curseur');
    curseur.max = pts.length - 1;
    const k20 = pts.findIndex(p => p.N === 20); curseur.value = k20 >= 0 ? k20 : 0;
    const vue = new V2.VueCote($('#hz-vue'), { echelles: 'egales' });
    let d = null;
    try { d = await C.charger('v3_horizon'); } catch (e) { erreur($('#hz-info'), e); }
    function graphe(sel) {
      const el = $('#g-horizon');
      const c = new G.Cadre(el, { l: 300, h: 330, m: [30, 10, 40, 44], x: { min: 0.2, max: 2.6, ticks: pts.map(p => p.horizon_s), format: v => C.fr(v, 1) }, y: { min: 0, max: 100, titre: T('succès sur V (%)') } }).axes();
      c.texte(c.x1, c.y0 + 34, T('horizon (s)'), { 'text-anchor': 'end', style: 'font-weight:600' });
      [['amortie48', T('politique')], ['lqr', 'LQR']].forEach(([m, nom]) => {
        const r = H.references[m]; if (!r) return;
        c.ligne([[0.2, 100 * r.taux], [2.6, 100 * r.taux]], { stroke: M[m].c, 'stroke-width': 1.4, 'stroke-dasharray': '5 4' });
        c.texte(c.X(2.55), c.Y(100 * r.taux) - 5, nom + ' ' + C.fr(100 * r.taux, 1) + C.PCT, { 'text-anchor': 'end', style: 'font-size:11px;fill:' + M[m].c });
      });
      c.ligne(pts.map(p => [p.horizon_s, 100 * p.taux]), { stroke: M.mpc.c, 'stroke-width': 2.2 });
      pts.forEach((p, i) => {
        G.S('line', { x1: c.X(p.horizon_s), x2: c.X(p.horizon_s), y1: c.Y(100 * p.ic[0]), y2: c.Y(100 * p.ic[1]), stroke: M.mpc.c, 'stroke-width': 1.2 }, c.g);
        const o = c.cercle(c.X(p.horizon_s), c.Y(100 * p.taux), i === sel ? 7 : 4.5, { fill: i === sel ? M.mpc.c : '#F7F9FB', stroke: M.mpc.c, 'stroke-width': 2 });
        c.survol(o, T('N = {N} pas ({h} s) : {p} % [{a}-{b}], {k}/{n}', { N: p.N, h: C.fr(p.horizon_s, 1), p: C.fr(100 * p.taux, 1), a: C.fr(100 * p.ic[0], 1), b: C.fr(100 * p.ic[1], 1), k: p.k, n: p.n }));
        if (i === sel) c.texte(c.X(p.horizon_s) + (i > 2 ? -10 : 10), c.Y(100 * p.taux) + (i > 2 ? -10 : 18), C.fr(100 * p.taux, 1) + C.PCT, { 'text-anchor': i > 2 ? 'end' : 'start', style: 'font-weight:700;font-size:14px;fill:#2156F2' });
      });
    }
    function majour(jouer) {
      const i = +curseur.value, p = pts[i];
      $('#hz-val').textContent = C.fr(p.horizon_s, 1) + ' s';
      graphe(i);
      if (!d) return;
      const vols = d.episodes.map(e => e.me[String(p.N)]).filter(Boolean).map(c => { const tr = C.decoder(c); return { a: V2.adapterFusee(tr), couleur: tr.s ? '#8FB0FF' : '#FF8E85' }; });
      vue.definir([{ titre: T('MPC, horizon {h} s : six vols de V', { h: C.fr(p.horizon_s, 1) }), vols }]);
      const ok = vols.filter(v => v.a.s).length;
      $('#hz-info').textContent = T('{ok} vols posés sur {n} (bleu : posé ; rouge : échec)', { ok, n: vols.length });
      if (jouer && !C.reduit) vue.jouer(); else vue.montrerFin();
    }
    curseur.addEventListener('input', () => majour(true));
    $('#hz-jouer').addEventListener('click', () => vue.jouer());
    majour(false);
  }

  // ================================================================ grille cardan × vent
  async function grille() {
    let d;
    try { d = await C.charger('v3_grille'); } catch (e) { erreur($('#gr-info'), e); return; }
    const sv = $('#gr-v'), sw = $('#gr-w');
    sv.max = d.vitesses.length - 1; sw.max = d.vents.length - 1;
    sv.value = d.vitesses.length - 1; sw.value = Math.min(1, d.vents.length - 1);
    const vue = new V2.VueCote($('#gr-vue'), { echelles: 'egales' });
    const meths = ['amortie48', 'mpc', 'lqr'];
    function cases(iv, iw) { return d.cases.filter(c => c.v === d.vitesses[iv] && c.w === d.vents[iw]); }
    function carte() {
      const el = $('#g-grille'); el.innerHTML = '';
      const rang = C.el('div', { style: 'display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:14px' }); el.appendChild(rang);
      meths.forEach(m => {
        const div = C.el('div', { class: 'panneau', style: 'padding:10px' }); rang.appendChild(div);
        const c = new G.Cadre(div, { l: 320, h: 260, m: [34, 8, 44, 58], x: { min: 0, max: d.vents.length, bandes: true }, y: { min: 0, max: d.vitesses.length, ticks: [] } });
        c.texte(c.x0, 16, M[m].nom, { style: 'font-weight:650;fill:' + M[m].c });
        const lx = (c.x1 - c.x0) / d.vents.length, ly = (c.y0 - c.y1) / d.vitesses.length;
        d.vents.forEach((w, iw) => c.texte(c.x0 + (iw + 0.5) * lx, c.y0 + 16, C.fr(w, 1), { 'text-anchor': 'middle' }));
        c.texte(c.x1, c.y0 + 34, T('vent moyen (m/s)'), { 'text-anchor': 'end', style: 'font-weight:600' });
        d.vitesses.forEach((v, iv) => c.texte(c.x0 - 6, c.y0 - (iv + 0.5) * ly + 4, C.fr(v, 0) + ' °/s', { 'text-anchor': 'end' }));
        d.vitesses.forEach((v, iv) => d.vents.forEach((w, iw) => {
          const cs = cases(iv, iw), tot = d.comptes ? d.n_episodes : cs.length;
          const n = d.comptes ? d.comptes[m][iv][iw] : cs.filter(c2 => c2.me[m] && c2.me[m].s).length;
          const fr = n / Math.max(tot, 1);
          const fond = fr >= 0.95 ? '#5F86F0' : fr >= 0.7 ? '#9DB5F4' : fr >= 0.4 ? '#D5DDF0' : fr > 0 ? '#EBD9C4' : '#E8C4C0';
          const actif = iv === +sv.value && iw === +sw.value;
          const r = c.rect(c.x0 + iw * lx + 1.5, c.y0 - (iv + 1) * ly + 1.5, lx - 3, ly - 3, { fill: fond, rx: 3, stroke: actif ? '#1C2541' : 'none', 'stroke-width': 2.5, tabindex: 0, role: 'button', 'aria-label': T('{m}, {v} °/s, vent {w} m/s : {n} sur {t}', { m: M[m].nom, v: C.fr(v, 0), w: C.fr(w, 1), n, t: tot }) });
          r.style.cursor = 'pointer';
          c.texte(c.x0 + (iw + 0.5) * lx, c.y0 - (iv + 0.5) * ly + 4, String(n), { 'text-anchor': 'middle', style: 'font-weight:650;font-size:11px;pointer-events:none;fill:' + (fr >= 0.95 ? '#fff' : '#1C2541') });
          const choisir = () => { sv.value = iv; sw.value = iw; majour(true); };
          r.addEventListener('click', choisir);
          r.addEventListener('keydown', ev => { if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); choisir(); } });
        }));
      });
    }
    function majour(jouer) {
      const iv = +sv.value, iw = +sw.value;
      $('#gr-v-val').textContent = C.fr(d.vitesses[iv], 0) + ' °/s';
      $('#gr-w-val').textContent = C.fr(d.vents[iw], 1) + ' m/s';
      const cs = cases(iv, iw).sort((a, b) => a.e - b.e);
      vue.definir(cs.map(c => ({ titre: T('départ {n}', { n: c.e + 1 }), vols: meths.filter(m => c.me[m]).map(m => ({ a: V2.adapterFusee(C.decoder(c.me[m])), couleur: M[m].c3 })) })));
      $('#gr-info').textContent = meths.map(m => M[m].court + ' ' + cs.filter(c => c.me[m] && c.me[m].s).length + '/' + cs.length).join(', ') + T(' posés');
      carte();
      if (jouer && !C.reduit) vue.jouer(); else vue.montrerFin();
    }
    sv.addEventListener('input', () => majour(true)); sw.addEventListener('input', () => majour(true));
    $('#gr-jouer').addEventListener('click', () => vue.jouer());
    majour(false);
  }

  // ================================================================ calcul embarqué
  function calcul() {
    const B = I.budget; if (!B) return;
    let bat = 'V';
    const cur = $('#lat-curseur');
    function dessiner() {
      const L = B.latence[bat], p = L.points, i = Math.min(+cur.value, p.length - 1);
      cur.max = p.length - 1;
      $('#lat-val').textContent = p[i].ms + ' ms';
      const el = $('#g-latence');
      const etroit = (el.clientWidth || 900) < 700;
      el.innerHTML = '';
      const rang = C.el('div', { style: 'display:grid;grid-template-columns:' + (etroit ? '1fr' : '1.1fr 1fr') + ';gap:18px' }); el.appendChild(rang);
      const d1 = C.el('div'), d2 = C.el('div'); rang.append(d1, d2);
      const c = new G.Cadre(d1, { l: 520, h: 300, m: [34, 14, 40, 46], x: { min: 0, max: 330, ticks: p.map(q => q.ms), format: v => v + ' ms' }, y: { min: 0, max: 100, titre: T('succès du MPC complet (%)') } }).axes();
      const pol = L.politique;
      c.rect(c.x0, c.Y(100 * pol[2]), c.x1 - c.x0, c.Y(100 * pol[1]) - c.Y(100 * pol[2]), { fill: M.amortie48.c, opacity: 0.16 });
      c.ligne([[0, 100 * pol[0]], [330, 100 * pol[0]]], { stroke: M.amortie48.c, 'stroke-width': 1.6, 'stroke-dasharray': '6 4' });
      c.texte(c.x1, c.Y(100 * pol[0]) - 6, T('politique apprise {p} %', { p: C.fr(100 * pol[0], 1) }), { 'text-anchor': 'end', style: 'font-size:12px;fill:' + M.amortie48.c + ';font-weight:600' });
      [['comp', T('compensé'), M.mpc.c, ''], ['brut', T('non compensé'), M.mpc.c, '4 4']].forEach(([k, nom, col, da]) => {
        c.ligne(p.map(q => [q.ms, 100 * q[k][0]]), { stroke: col, 'stroke-width': 2, 'stroke-dasharray': da });
        p.forEach((q, j) => {
          G.S('line', { x1: c.X(q.ms), x2: c.X(q.ms), y1: c.Y(100 * q[k][1]), y2: c.Y(100 * q[k][2]), stroke: col, 'stroke-width': 1 }, c.g);
          const o = c.cercle(c.X(q.ms), c.Y(100 * q[k][0]), j === i ? 6.5 : 4, { fill: j === i ? col : '#F7F9FB', stroke: col, 'stroke-width': 2 });
          c.survol(o, T('MPC {nom}, retard {ms} ms : {p} %', { nom, ms: q.ms, p: C.fr(100 * q[k][0], 1) }));
        });
        const q = p[p.length - 1];
        c.texte(c.X(q.ms) - 8, c.Y(100 * q[k][0]) + (k === 'brut' ? -8 : 16), nom, { 'text-anchor': 'end', style: 'font-size:12px;fill:' + col });
      });
      c.texte(c.x1, c.y0 + 34, T('retard de calcul'), { 'text-anchor': 'end', style: 'font-weight:600' });
      // variantes embarquables
      const vs = B.variantes;
      const c2 = new G.Cadre(d2, { l: 480, h: 300, m: [34, 50, 40, 10], x: { min: 0, max: 100, n: 4, format: v => v + C.PCT }, y: { min: 0, max: vs.length + 1, ticks: [] } }).axes();
      c2.texte(c2.x0, 16, T('Sur {b}, ce qui tient sur la carte', { b: bat === 'V' ? 'V' : T('U-modèle') }), { style: 'font-weight:650' });
      const lignes = vs.map(v => ({ nom: T(v.nom), val: v[bat], p: v['p_' + bat], ms: v.esp32_ms, c: M.mpc.c })).concat([{ nom: T('politique apprise ({ms} ms)', { ms: C.fr(B.politique.esp32_ms, 2) }), val: L.politique, c: M.amortie48.c }]);
      const hl = (c2.y0 - c2.y1) / lignes.length;
      lignes.forEach((l, j) => {
        const y = c2.y1 + j * hl;
        c2.texte(c2.x0, y + 14, l.nom, { style: 'font-size:11.5px' });
        const r = c2.rect(c2.x0, y + 20, c2.X(100 * l.val[0]) - c2.x0, hl - 28, { fill: l.c, rx: 2, opacity: 0.9 });
        G.S('line', { x1: c2.X(100 * l.val[1]), x2: c2.X(100 * l.val[2]), y1: y + 20 + (hl - 28) / 2, y2: y + 20 + (hl - 28) / 2, stroke: '#1C2541', 'stroke-width': 1.2 }, c2.g);
        c2.texte(c2.X(100 * Math.max(l.val[0], l.val[2] || 0)) + 6, y + 20 + (hl - 28) / 2 + 4, C.fr(100 * l.val[0], 1) + C.PCT, { style: 'font-weight:650;font-size:12px' });
        c2.survol(r, l.nom + '<br>' + C.fr(100 * l.val[0], 1) + C.PCT + (l.p !== undefined && l.p !== null ? T(', McNemar contre la politique : p = ') + (l.p < 0.001 ? l.p.toExponential(1) : C.fr(l.p, 3)) : ''));
      });
    }
    cur.addEventListener('input', dessiner);
    $$('#calcul [data-lb]').forEach(b => b.addEventListener('click', () => { bat = b.dataset.lb; $$('#calcul [data-lb]').forEach(x => x.setAttribute('aria-pressed', String(x === b))); dessiner(); }));
    dessiner();
    new ResizeObserver(() => dessiner()).observe($('#g-latence'));
  }

  // ================================================================ pourquoi pas 100 %
  function borne() {
    const Bo = I.borne; if (!Bo || !Bo.decomposition) return;
    const parts = [['succes', T('posé par le MPC'), '#2156F2'], ['estimation', T('raté : état exact inconnu (capteurs)'), '#8E79D6'], ['modele', T('raté : modèle ou perturbation inconnus'), '#D7A54A'],
      ['structure', T('raté : rafales futures, structure'), '#5DB3B0'], ['indetermine', T('indéterminé'), '#CBD2DB'], ['impossible', T('impossible (preuve physique)'), '#C8423B']];
    const bats = ['V', 'U-etats', 'U-modele', 'U-vent', 'U-capteurs', 'U-tout'].filter(b => Bo.decomposition[b + '__mpc']);
    const el = $('#g-borne');
    const dessiner = () => {
      const l = Math.max(340, Math.min(1180, el.clientWidth || 900));
      const c = new G.Cadre(el, { l, h: 46 * bats.length + 50, m: [8, 14, 34, 96], x: { min: 0, max: 100, n: 5, format: v => v + C.PCT }, y: { min: 0, max: 1, ticks: [] } }).axes();
      const hl = (c.y0 - c.y1) / bats.length;
      bats.forEach((b, i) => {
        const D = Bo.decomposition[b + '__mpc'], y = c.y1 + i * hl + 6;
        c.texte(c.x0 - 10, y + hl / 2, C.BATT_COURT[b], { 'text-anchor': 'end', style: 'font-weight:600' });
        let x = 0;
        parts.forEach(([k, nom, col]) => {
          const v = 100 * (D[k] || 0); if (v <= 0) return;
          const r = c.rect(c.X(x), y, c.X(x + v) - c.X(x), hl - 12, { fill: col });
          if (v > 6) c.texte(c.X(x + v / 2), y + (hl - 12) / 2 + 4, C.fr(v, 0), { 'text-anchor': 'middle', style: 'font-size:12px;font-weight:650;fill:' + (k === 'indetermine' ? '#1C2541' : '#fff') + ';pointer-events:none' });
          c.survol(r, T('<b>{b}</b> : {nom}, {p} % des 1 000 épisodes', { b: C.BATT_COURT[b], nom, p: C.fr(v, 1) }));
          x += v;
        });
      });
    };
    dessiner();
    new ResizeObserver(dessiner).observe(el);
    const leg = $('#leg-borne');
    parts.forEach(([k, nom, col]) => leg.appendChild(C.el('span', {}, [C.el('i', { style: 'background:' + col + ';height:10px;width:10px' }), nom])));
  }
  async function echecs() {
    let d;
    try { d = await C.charger('v3_echecs'); } catch (e) { erreur($('#echecs-info'), e); return; }
    const scene = new window.SceneVol($('#echecs-scene'), { boucle: false, proche: 4.5, ampleur: 0.8 });
    const cats = [['impossible', T('Trop bas, trop rapide')], ['estimation', T('Capteurs dégradés')], ['modele', T('Modèle faux')], ['anticipation', T('Rafale')]];
    const textes = {
      impossible: T('U-états, épisode {i} : {dep}. Même à pleine poussée, le freinage vertical ne suffit pas avant le sol : c\'est prouvé par un calcul de freinage, aucun contrôleur ne peut réussir. Le MPC (bleu), le même MPC avec l\'état vrai (vert) et la politique (laiton) touchent tous trop vite.'),
      estimation: T('U-capteurs, épisode {i} : {dep}. Sans télémètre, l\'estimation de l\'altitude dérive : le MPC (bleu) rate. Le même MPC à qui l\'on donne l\'état vrai (vert) se pose. Ce n\'est pas le contrôleur qui manque, c\'est l\'information.'),
      modele: T('U-modèle, épisode {i} : {dep}. Masse, poussée et retards réels diffèrent du modèle du MPC : il rate, même avec l\'état vrai (vert). Un MPC qui connaît les paramètres vrais se pose sur ce même épisode : c\'est le modèle qui manque.'),
      anticipation: T('U-vent, épisode {i} : {dep}, vent moyen {w} m/s. Le MPC rate même avec l\'état vrai (vert) et même en connaissant la perturbation présente : il faudrait connaître les rafales à venir. Les filets blancs montrent le vent enregistré dans la trace.')
    };
    const zone = $('#echecs-choix');
    async function montrer(cat) {
      const c = d.cas.find(x => x.cat === cat); if (!c) return;
      $$('button', zone).forEach(b => b.setAttribute('aria-pressed', String(b.dataset.cat === cat)));
      const vs = [['mpc', true], ['mpc_etat_vrai', false], ['amortie48', false]].filter(([m]) => c.me[m]).map(([m, p]) => ({ cle: m, trace: c.me[m], couleur: M[m].c3, principal: p }));
      await scene.charger(vs);
      $('#echecs-info').textContent = vs.map(v => T('{m} : {v}', { m: M[v.cle].court, v: C.verdict(C.decoder(v.trace), { nu: true }) })).join(T(' ; '));
      $('#echecs-texte').textContent = textes[cat].replace('{i}', c.i).replace('{dep}', descrDepart(c.dep)).replace('{w}', C.fr(Math.hypot(c.vm[0], c.vm[1]), 1));
      if (C.reduit) { scene.t = scene.duree; scene.fini = true; scene.demander(); } else scene.rejouer();
    }
    cats.forEach(([k, nom]) => { if (d.cas.some(c => c.cat === k)) { const b = C.el('button', { type: 'button', 'data-cat': k, 'aria-pressed': 'false', texte: nom }); b.addEventListener('click', () => montrer(k)); zone.appendChild(b); } });
    await montrer('estimation');
  }
  function information() {
    const Inf = I.information; if (!Inf) return;
    const el = $('#g-information');
    const dessiner = () => {
      const l = Math.max(340, Math.min(1180, el.clientWidth || 900));
      const c = new G.Cadre(el, { l, h: 300, m: [34, 10, 46, 46], x: { bandes: true, min: 0, max: 1 }, y: { min: 0, max: 100, titre: T('succès (%)') } }).axes();
      const gs = Inf.groupes, lg = (c.x1 - c.x0) / gs.length;
      const ser = [['mpc', 'MPC', M.mpc.c], ['amortie48', T('politique'), M.amortie48.c], ['enrichie', T('politique + mesure brute'), '#7A5A1A']];
      gs.forEach((g, i) => {
        c.texte(c.x0 + (i + 0.5) * lg, c.y0 + 20, T(g.nom), { 'text-anchor': 'middle', style: 'font-weight:600' });
        const lb = lg * 0.8 / (ser.length * 2);
        ser.forEach(([k, nom, col], j) => [0, 1].forEach(a => {
          const v = g[k] && g[k][a]; if (!v) return;
          const x = c.x0 + i * lg + lg * 0.1 + (j * 2 + a) * lb, val = v[0];
          const r = c.rect(x + 1, c.Y(val), lb - 2, c.y0 - c.Y(val), { fill: col, opacity: a ? 1 : 0.38, rx: 1.5 });
          if (v[1] !== undefined && k !== 'mpc') G.S('line', { x1: x + lb / 2, x2: x + lb / 2, y1: c.Y(val - v[1]), y2: c.Y(val + v[1]), stroke: '#1C2541', 'stroke-width': 1.2 }, c.g);
          c.survol(r, '<b>' + nom + '</b>, ' + T(g.nom) + (a ? T(', avec télémètre') : T(', sans télémètre')) + T(' : ') + C.fr(val, 1) + C.PCT + (k !== 'mpc' && v[1] !== undefined ? ' ± ' + C.fr(v[1], 1) : ''));
          if (a) c.texte(x + lb / 2, c.Y(val) - 5, C.fr(val, 0), { 'text-anchor': 'middle', style: 'font-size:11px' });
        }));
      });
      const leg = C.el('div', { class: 'legende' });
      ser.forEach(([k, nom, col]) => leg.appendChild(C.el('span', {}, [C.el('i', { style: 'background:' + col + ';height:10px;width:10px' }), nom])));
      leg.appendChild(C.el('span', { texte: T('clair : sans télémètre ; foncé : avec') }));
      el.appendChild(leg);
    };
    dessiner();
    new ResizeObserver(dessiner).observe(el);
  }

  // ================================================================ étage
  async function etage() {
    const E = I.etage;
    let d;
    try { d = await C.charger('v3_etage'); } catch (e) { erreur($('#et-info'), e); }
    // les traductions gardent la forme « nom (précision) » : le nom court est ce qui précède « ( »
    const NOMS = { convexe: [T('Guidage convexe + PD (référence publiée)'), '#C3CAD6'], cascade_E: [T('PID en cascade (CMA-ES)'), '#E6E9EF'], expert_v3: [T('Expert iLQR (MPC)'), '#6E95FF'] };
    const ret = d && d.meta.retenue;
    if (ret) NOMS[ret] = [T('Politique élargie (retenue)'), '#F0B445'];
    if (d) {
      // liste des cas de l'étage (groupés par cas d'étude), survol = détails (js/cas.js)
      const opE = [{ v: 'benchmark', groupe: '<b>' + C.nomCas('benchmark', true) + '</b>', titre: T('Départ publié : 600 m, −60 m/s'), court: T('Cas publié de Lee et Lee') }];
      Object.keys(d.batteries).forEach(bb => d.batteries[bb].indices.forEach((i, k) => opE.push({ v: bb + ':' + k,
        groupe: '<b>' + C.nomCas(bb, true) + '</b> <code class="lc-code">' + bb + '</code>' + (bb === 'vu' ? '' : ' <span class="lc-nv">' + T('non vu') + '</span>'),
        titre: T('Épisode {i}', { i }), court: (C.CAS_ETAGE[bb] ? C.CAS_ETAGE[bb].court : bb) + T(', épisode {i}', { i }), code: bb })));
      const epEtage = v => {
        if (v === 'benchmark') return '';
        const [bb, k] = v.split(':'), t = d.batteries[bb].methodes[Object.keys(d.batteries[bb].methodes)[0]][+k];
        return T('<b>Ce vol (épisode {i})</b> : allumage à {z} m d\'altitude, {x} m de déport horizontal.', { i: d.batteries[bb].indices[+k], z: C.fr(t.z[0], 0), x: C.fr(Math.abs(t.x[0]), 0) });
      };
      const sel = C.listeCas($('#et-cas'), { etiquette: T('Cas'), options: opE, valeur: 'benchmark',
        details: v => C.detailsEtage(v === 'benchmark' ? 'benchmark' : v.split(':')[0], epEtage(v)), onChange: () => majour(true) });
      const vue = new V2.VueCote($('#et-vue'), { echelles: 'libres', cible: 0, taille: 34 });
      const majour = jouer => {
        const v = sel.valeur();
        let traces;
        if (v === 'benchmark') traces = d.benchmark;
        else { const [b, k] = v.split(':'); traces = {}; Object.keys(d.batteries[b].methodes).forEach(m => { traces[m] = d.batteries[b].methodes[m][+k]; }); }
        const ms = Object.keys(traces).filter(m => NOMS[m]);
        vue.definir([{ titre: T('altitude (m) selon la distance horizontale (m) ; échelles différentes'), vols: ms.map(m => ({ a: V2.adapterEtage(traces[m]), couleur: NOMS[m][1], epais: m === ret ? 2.6 : 1.6 })) }]);
        $('#et-info').textContent = ms.map(m => T('{m} : {v}', { m: NOMS[m][0].split(' (')[0], v: (traces[m].succes ? T('posé') : T('échec')) + ', ' + C.fr(traces[m].ergols, 0) + ' kg' })).join(T(' ; '));
        if (jouer && !C.reduit) vue.jouer(); else vue.montrerFin();
      };
      $('#et-jouer').addEventListener('click', () => vue.jouer());
      const leg = $('#et-legende');
      Object.keys(NOMS).forEach(m => leg.appendChild(C.el('span', {}, [C.el('i', { style: 'background:' + NOMS[m][1] + ';outline:1px solid #9aa' }), NOMS[m][0]])));
      majour(false);
    }
    if (!E) return;
    const el = $('#g-etage');
    const dessiner = () => {
      const l = Math.max(340, Math.min(1180, el.clientWidth || 900));
      const c = new G.Cadre(el, { l, h: 300, m: [34, 10, 40, 46], x: { bandes: true, min: 0, max: 1 }, y: { min: 0, max: 100, titre: T('succès (%)') } }).axes();
      const bats = E.batteries, lg = (c.x1 - c.x0) / bats.length, ms = E.methodes;
      const col = { convexe: '#717A8C', cascade_E: '#9AA2B1', expert_v3: '#2156F2', amortie_E: '#D9B06A' };
      bats.forEach((b, i) => {
        c.texte(c.x0 + (i + 0.5) * lg, c.y0 + 20, b === 'vu' ? T('vu') : b, { 'text-anchor': 'middle', style: 'font-weight:600' });
        const fz = E.faisable[i];
        if (fz !== null && fz !== undefined) c.rect(c.x0 + i * lg + 3, c.Y(fz), lg - 6, c.y0 - c.Y(fz), { fill: '#59D93B', opacity: 0.13 });
        const lb = lg * 0.84 / ms.length;
        ms.forEach((m, j) => {
          const s = m.succes[i]; if (!s) return;
          const x = c.x0 + i * lg + lg * 0.08 + j * lb, cc = m.cle === E.retenue ? '#B07A1F' : (col[m.cle] || m.couleur);
          const r = c.rect(x + 1, c.Y(s[0]), lb - 2, c.y0 - c.Y(s[0]), { fill: cc, rx: 1.5 });
          if (s.length >= 3) G.S('line', { x1: x + lb / 2, x2: x + lb / 2, y1: c.Y(s[1]), y2: c.Y(s[2]), stroke: '#1C2541', 'stroke-width': 1 }, c.g);
          c.survol(r, '<b>' + T(m.nom) + '</b>, ' + (b === 'vu' ? T('vu') : b) + T(' : ') + C.fr(s[0], 1) + C.PCT + (fz ? '<br>' + T('prouvés possibles : ') + C.fr(fz, 1) + C.PCT : ''));
        });
      });
      const leg = C.el('div', { class: 'legende' });
      ms.forEach(m => leg.appendChild(C.el('span', {}, [C.el('i', { style: 'background:' + (m.cle === E.retenue ? '#B07A1F' : (col[m.cle] || m.couleur)) + ';height:10px;width:10px' }), T(m.nom)])));
      leg.appendChild(C.el('span', {}, [C.el('i', { style: 'background:#59D93B;opacity:.35;height:10px;width:10px' }), T('prouvés possibles')]));
      el.appendChild(leg);
    };
    dessiner();
    new ResizeObserver(dessiner).observe(el);
  }

  // ================================================================ CAO : fusée et pendule
  function manifeste(nom) { return (I.modeles && (I.modeles[nom] || (I.modeles.modeles && I.modeles.modeles[nom]))) || {}; }
  async function caoFusee() {
    const el = $('#cao-fusee');
    if (!I.modeles_fichiers || !I.modeles_fichiers.fusee) { $('#cao-fusee-info').textContent = T('Modèle 3D indisponible.'); return; }
    const v = new window.VisionneuseCAO(el, { info: $('#cao-fusee-info'), texteInfo: $('#cao-fusee-info').textContent, liste: $('#cao-fusee-pieces'), vue: [1, 0.35, 1.2] });
    try { await v.charger('fusee', manifeste('fusee')); } catch (e) { erreur($('#cao-fusee-info'), e); return; }
    $('#cao-fusee-eclate').addEventListener('input', ev => v.eclater(+ev.target.value));
    $('#cao-fusee-recentrer').addEventListener('click', () => v.cadrer());
    const br = $('#cao-fusee-realiste'), etat = $('#cao-fusee-rendu');
    br.addEventListener('click', async () => {
      const on = br.getAttribute('aria-pressed') !== 'true';
      br.disabled = true;
      const r = await v.realiste(on, t => { etat.textContent = t; }).catch(e => { console.error(e); etat.textContent = T('Rendu réaliste indisponible : ') + e.message; return false; });
      br.setAttribute('aria-pressed', String(!!r));
      br.disabled = false;
    });
    const mf = manifeste('fusee'), piv = mf.noeuds_animables || mf.pivots || {};
    const nx = v.noeud((piv.cardan_x && piv.cardan_x.noeud) || 'cardan_x') || v.noeud('cardan_mobile');
    const ny = v.noeud((piv.cardan_y && piv.cardan_y.noeud) || 'cardan_y');
    const bx = nx && nx.quaternion.clone(), by = ny && ny.quaternion.clone();
    $('#cao-fusee-cardan').addEventListener('click', () => {
      if (!nx) return;
      v.animer(t => {
        const a = 15 * Math.PI / 180, fin = t > 8;
        const ax = fin ? 0 : a * Math.sin(t * 1.9), ay = fin ? 0 : a * Math.sin(t * 1.3 + 1);
        nx.quaternion.copy(bx).multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), ax));
        if (ny && ny !== nx) ny.quaternion.copy(by).multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, -1), ay));
        return !fin;
      });
    });
  }
  async function caoPendule() {
    const el = $('#cao-pendule');
    const journaux = await C.charger('banc_pendule').catch(() => null);
    const sel = $('#pend-journal');
    if (journaux) {
      dessinerJournal(journaux, 'nmpc', 0);
      Object.keys(journaux).forEach(k => sel.appendChild(C.el('option', { value: k, texte: T(journaux[k].nom) })));
      sel.addEventListener('change', () => dessinerJournal(journaux, sel.value, 0));
    }
    if (!I.modeles_fichiers || !I.modeles_fichiers.pendule) { $('#cao-pendule-info').textContent = T('Modèle 3D indisponible.'); return; }
    const v = new window.VisionneuseCAO(el, { info: $('#cao-pendule-info'), texteInfo: $('#cao-pendule-info').textContent, liste: $('#cao-pendule-pieces'), vue: [1.1, 0.6, 1] });
    try { await v.charger('pendule', manifeste('pendule')); } catch (e) { erreur($('#cao-pendule-info'), e); return; }
    $('#cao-pendule-eclate').addEventListener('input', ev => v.eclater(+ev.target.value));
    if (!journaux) return;
    const mf = manifeste('pendule'), piv = mf.noeuds_animables || mf.pivots || {};
    const art = nom => {
      const p = piv[nom] || {};
      const n = v.noeud(p.noeud || nom);
      if (!n) return null;
      const axe = new THREE.Vector3().fromArray(p.axe_local || p.axe || [0, 0, 1]).normalize();
      return { n, base: n.quaternion.clone(), axe, zero: p.angle_cao_rad || 0, signe: p.signe || 1 };
    };
    const bras = art('bras'), tete = art('tete');
    // pose de la CAO : le bras pointe vers direction_bras_neutre ; journal : α = 0 pendant, π en haut, direction (0, −cos α, −sin α)
    const dn = mf.direction_bras_neutre;
    if (bras && dn) bras.zero = Math.atan2(-dn[2], -dn[1]);
    $('#pend-jouer').addEventListener('click', () => {
      const j = journaux[sel.value];
      if (!bras) return;
      v.animer(t => {
        const k = Math.min(j.alpha.length - 1, Math.floor(t / j.dt));
        const al = j.alpha[k] / 1e3, ph = j.phi[k] / 1e3;
        bras.n.quaternion.copy(bras.base).multiply(new THREE.Quaternion().setFromAxisAngle(bras.axe, bras.signe * (al - bras.zero)));
        if (tete) tete.n.quaternion.copy(tete.base).multiply(new THREE.Quaternion().setFromAxisAngle(tete.axe, tete.signe * (ph - tete.zero)));
        dessinerJournal(journaux, sel.value, k * j.dt);
        return k < j.alpha.length - 1;
      });
    });
  }
  // Journal réel du banc : trois bandes alignées sur le même temps (bras, tête, gaz), largeur réelle du conteneur.
  // Le bras est tracé DÉROULÉ (angle depuis la position pendante, tours compris) : rien n'est replié ni coupé à ±180°.
  let journalCadre = null;
  function dessinerJournal(J, cle, t) {
    const j = J[cle], el = $('#g-pendule-journal');
    const L = Math.max(320, Math.round(el.clientWidth || 760));
    if (!journalCadre || journalCadre.cle !== cle || Math.abs(journalCadre.L - L) > 8) {
      const n = j.alpha.length, tm = (n - 1) * j.dt, etroit = L < 560;
      el.innerHTML = '';
      el.appendChild(C.el('div', { class: 'legende jp-legende' }, [
        C.el('span', {}, [C.el('i', { style: 'background:' + '#1C2541' }), T('bras, mesuré par le codeur')]),
        C.el('span', {}, [C.el('i', { style: 'background:' + M.amortie48.c }), T('tête, orientée par le servo')]),
        C.el('span', {}, [C.el('i', { style: 'background:' + '#2156F2' }), T('gaz envoyé au moteur')])]));
      const mg = etroit ? 54 : 64, md = 10;
      const deg = v => v * 180 / Math.PI;
      const al = [], ph = [], gz = [];
      for (let k = 0; k < n; k++) { const tk = k * j.dt; al.push([tk, deg(j.alpha[k] / 1e3)]); ph.push([tk, deg(j.phi[k] / 1e3)]); gz.push([tk, j.gaz[k] / 10]); }
      const amin = Math.min(...al.map(p => p[1])), amax = Math.max(...al.map(p => p[1]));
      const lo = Math.floor((amin - 10) / 180) * 180, hi = Math.ceil((amax + 10) / 180) * 180;
      const tA = []; for (let v = lo; v <= hi; v += 180) tA.push(v);
      const pas = tm > 120 ? 20 : tm > 50 ? 10 : 5, tX = []; for (let v = 0; v <= tm + 1e-6; v += pas) tX.push(v);
      const bandes = [], idClip = 'jp' + Math.random().toString(36).slice(2, 7);
      const panneau = (h, y, titre, mb, xt, i) => {
        const d = el.appendChild(C.el('div', { class: 'jp-bande' }));
        const c = new G.Cadre(d, { l: L, h, m: [24, md, mb, mg], x: { min: 0, max: tm, ticks: xt, format: v => C.fr(v, 0) + ' s' }, y: Object.assign({ titre }, y) }).axes();
        const cp = G.S('clipPath', { id: idClip + i }, c.svg); G.S('rect', { x: c.x0, y: c.y1 - 2, width: Math.max(0, c.x1 - c.x0), height: Math.max(0, c.y0 - c.y1 + 4) }, cp);
        c.g.setAttribute('clip-path', 'url(#' + idClip + i + ')');
        c.cur = G.S('line', { x1: c.x0, x2: c.x0, y1: c.y1, y2: c.y0, stroke: '#C8423B', 'stroke-width': 1.4 }, c.gHaut);
        bandes.push(c); return c;
      };
      const hA = Math.max(160, Math.min(260, 32 * (tA.length - 1) + 50));
      const cA = panneau(hA, { min: lo, max: hi, ticks: tA, format: v => C.fr(v, 0) + '°' }, T('bras : angle depuis la position pendante, déroulé (°)'), 24, [], 0);
      // positions remarquables : en haut (180° + k·360°) en pointillés, avec leur nom à droite
      tA.forEach(v => {
        const haut = Math.abs(((v % 360) + 360) % 360 - 180) < 1;
        if (haut) G.S('line', { x1: cA.x0, x2: cA.x1, y1: cA.Y(v), y2: cA.Y(v), stroke: M.amortie48.c, 'stroke-width': 1, 'stroke-dasharray': '4 4', opacity: 0.8 }, cA.gGrille);
        cA.texte(cA.x0 - 8, cA.Y(v) + 15, haut ? T('en haut') : T('pendant'), { 'text-anchor': 'end', style: 'font-size:10.5px;fill:' + (haut ? M.amortie48.c : '#5F6878') }, cA.gAxe);
      });
      cA.ligne(al, { stroke: '#1C2541', 'stroke-width': 1.5 });
      const cB = panneau(etroit ? 120 : 110, { min: -95, max: 95, ticks: [-90, -45, 0, 45, 90], format: v => C.fr(v, 0) + '°' }, T('tête par rapport au bras (°)'), 10, [], 1);
      cB.ligne(ph, { stroke: M.amortie48.c, 'stroke-width': 1.4 });
      const gmax = Math.max(10, Math.ceil(Math.max(...gz.map(p => p[1])) / 10) * 10);
      const cC = panneau(etroit ? 110 : 100, { min: 0, max: gmax, ticks: [0, gmax / 2, gmax], format: v => C.fr(v, 0) + C.PCT }, T('gaz (%)'), 30, tX, 2);
      cC.ligne(gz, { stroke: '#2156F2', 'stroke-width': 1.4 });
      cC.texte(cC.x1, cC.y0 + 28, T('temps (s)'), { 'text-anchor': 'end', style: 'font-weight:600' }, cC.gAxe);
      // contrôle (testé par outils/tester_site.py) : toutes les données tiennent dans leurs axes, rien n'est coupé
      const phmax = Math.max(...ph.map(p => Math.abs(p[1]))), gzmax = Math.max(...gz.map(p => p[1]));
      el.dataset.dansLesAxes = String(amin >= lo && amax <= hi && phmax <= 95 && gzmax <= gmax);
      journalCadre = { cle, L, bandes, tm };
      const src = C.provenance(j.source);   // description en clair du journal, jamais un chemin
      el.appendChild(C.el('p', { class: 'cap', texte: T('Journal réel du banc ({nom}, {t} s, tracé à 50 Hz)', { nom: T(j.nom), t: C.fr(tm, 0) }) + (src ? T(' : ') + src : '') + T('. Bouton « Rejouer le journal » : le modèle 3D suit les angles mesurés, le trait rouge suit le temps.') }));
      if (!el.dataset.obs) { el.dataset.obs = '1'; new ResizeObserver(() => { const jc = journalCadre; if (jc && el.clientWidth > 0 && Math.abs(Math.max(320, Math.round(el.clientWidth)) - jc.L) > 8) dessinerJournal(J, jc.cle, jc.t || 0); }).observe(el); }
    }
    journalCadre.t = t;
    journalCadre.bandes.forEach(c => { const x = c.X(Math.min(t, journalCadre.tm)); c.cur.setAttribute('x1', x); c.cur.setAttribute('x2', x); c.cur.style.visibility = t > 0 ? 'visible' : 'hidden'; });
  }

  // ================================================================ banc : formules, mesures (points, encre) contre modèle (trait, bleu PLA)
  const MESURE = '#1C2541', MODELE = '#2156F2';
  function banc() {
    const B = I.banc; if (!B) return;
    C.formules($('#banc')).catch(e => console.error(e));
    // tableau : constantes recalculées depuis donnees/ contre le simulateur
    const tb = $('#tab-recalcul tbody');
    if (B.recalcul) B.recalcul.forEach(r => {
      const ms = r.unite === 's', fmt = v => ms ? C.fr(1e3 * v, 1) + ' ms' : (Math.abs(v) < 1e-3 ? C.sci(v, 3) : C.fr(v, 4));
      const ec = ms ? 1e3 * (r.mesure - r.sim) : 100 * r.ecart;
      const cl = ms ? (Math.abs(ec) <= 3 ? 'vert' : Math.abs(ec) <= 6 ? 'ocre' : 'rouge') : (Math.abs(ec) <= 10 ? 'vert' : Math.abs(ec) <= 20 ? 'ocre' : 'rouge');
      tb.appendChild(C.el('tr', {}, [C.el('td', { html: T(r.nom) }), C.el('td', { class: 'n', texte: fmt(r.sim) }), C.el('td', { class: 'n' }, [C.el('mark', { class: 'ident', texte: fmt(r.mesure) })]),
        C.el('td', { class: 'n' }, [C.el('span', { class: 'ecart ' + cl, texte: (ec > 0 ? '+' : '') + C.fr(ec, 1) + (ms ? ' ms' : C.PCT) })]), C.el('td', { texte: C.provenance(r.source) })]));
    });
    const larg = el => Math.max(300, Math.min(560, el.clientWidth || 420));
    const legende = (el, l) => el.appendChild(C.el('div', { class: 'legende' }, l.map(([t, c, k]) => { const sp = C.el('span', {}, [C.el('i', { class: k || '', style: 'background:' + c })]); sp.insertAdjacentHTML('beforeend', t); return sp; })));
    // poussée contre régime
    {
      const el = $('#g-poussee'), P = B.paliers, wmax = Math.max(...P.omega) * 1.05;
      const c = new G.Cadre(el, { l: larg(el), h: 280, m: [34, 10, 36, 48], x: { min: 0, max: wmax, n: 4, titre: T('régime Ω (rad/s)') }, y: { min: 0, max: Math.max(...P.T) * 1.12, titre: T('poussée T (N)'), nd: 1 } }).axes();
      const pts = []; for (let w = 0; w <= wmax; w += wmax / 60) pts.push([w, P.kT * w * w]);
      c.ligne(pts, { stroke: MODELE, 'stroke-width': 2.2 });
      P.omega.forEach((w, i) => c.survol(c.cercle(c.X(w), c.Y(P.T[i]), 3.8, { fill: MESURE }), T('gaz {g} % : Ω = {w} rad/s, T = {t} N', { g: C.fr(100 * P.u[i], 0), w: C.fr(w, 0), t: C.fr(P.T[i], 2) })));
      legende(el, [[T('39 paliers mesurés'), MESURE, 'pt'], [T('T = k<sub>T</sub> Ω², k<sub>T</sub> identifié'), MODELE]]);
    }
    // régime établi contre gaz, et couple contre régime
    if (B.regime) {
      const el = $('#g-regime'), R = B.regime;
      const c = new G.Cadre(el, { l: larg(el), h: 250, m: [34, 10, 36, 48], x: { min: 0, max: 1, n: 5, format: v => C.fr(100 * v, 0) + C.PCT, titre: T('gaz u') }, y: { min: 0, max: Math.max(...R.omega, ...R.omega_mod) * 1.08, titre: T('régime établi Ω (rad/s)') } }).axes();
      c.ligne(R.u_mod.map((u, i) => [u, R.omega_mod[i]]), { stroke: MODELE, 'stroke-width': 2.2 });
      R.u.forEach((u, i) => c.survol(c.cercle(c.X(u), c.Y(R.omega[i]), 3.8, R.limite[i] ? { fill: '#F7F9FB', stroke: MESURE, 'stroke-width': 1.4 } : { fill: MESURE }), T('gaz {g} % : Ω mesuré {w} rad/s', { g: C.fr(100 * u, 0), w: C.fr(R.omega[i], 0) }) + (R.limite[i] ? T(' (alimentation en limite de courant)') : '')));
      legende(el, [[T('mesuré, {v} V', { v: C.fr(R.V, 1) }), MESURE, 'pt'], [T('modèle électrique, constantes du simulateur'), MODELE]]);
    }
    if (B.couple) {
      const el = $('#g-couple'), Q = B.couple;
      const c = new G.Cadre(el, { l: larg(el), h: 220, m: [34, 10, 36, 48], x: { min: 0, max: Math.max(...Q.omega_mod), n: 4, titre: T('régime Ω (rad/s)') }, y: { min: 0, max: Math.max(...Q.Q, ...Q.Q_mod) * 1.1, titre: T('couple (mN·m)') } }).axes();
      c.ligne(Q.omega_mod.map((w, i) => [w, Q.Q_mod[i]]), { stroke: MODELE, 'stroke-width': 2.2 });
      Q.omega.forEach((w, i) => c.survol(c.cercle(c.X(w), c.Y(Q.Q[i]), 3.6, { fill: MESURE }), T('Ω = {w} rad/s : K<sub>t</sub> I/u = {q} mN·m', { w: C.fr(w, 0), q: C.fr(Q.Q[i], 1) })));
      legende(el, [[T('K<sub>t</sub> I<sub>alim</sub> / u mesuré'), MESURE, 'pt'], [T('Q<sub>0</sub> + k<sub>Q</sub> Ω² du simulateur'), MODELE]]);
    }
    if (B.echelon) {
      const el = $('#g-echelon'), E = B.echelon;
      const c = new G.Cadre(el, { l: larg(el), h: 250, m: [34, 10, 36, 48], x: { min: -0.15, max: 0.5, ticks: [-0.1, 0, 0.1, 0.2, 0.3, 0.4, 0.5], format: v => C.fr(1000 * v, 0), titre: T('temps depuis la commande (ms)') }, y: { min: Math.min(...E.omega) * 0.95, max: Math.max(...E.omega) * 1.03, titre: T('régime Ω (rad/s)') } }).axes();
      E.t.forEach((t, i) => c.cercle(c.X(t), c.Y(E.omega[i]), 2.4, { fill: MESURE, opacity: 0.75 }));
      c.ligne(E.t_fit.map((t, i) => [t, E.omega_fit[i]]), { stroke: MODELE, 'stroke-width': 2.2 });
      c.ligne([[0, c.o.y.min], [0, c.o.y.max]], { stroke: '#C8423B', 'stroke-width': 1, 'stroke-dasharray': '3 3' });
      c.texte(c.X(0.01), c.y1 + 12, T('commande'), { style: 'font-size:11px;fill:#C8423B' });
      c.texte(c.x1, c.y0 - 10, T('retard {d} ms, τ = {t} ms', { d: C.fr(E.td_ms, 1), t: C.fr(E.tau_ms, 1) }), { 'text-anchor': 'end', style: 'font-size:12px;font-weight:600;fill:' + MODELE });
    }
    if (B.echelons) {
      const el = $('#g-taus'), Ech = B.echelons, taus = Ech.tau_ms, vmax = Math.max(60, ...taus) * 1.05;
      const c = new G.Cadre(el, { l: larg(el), h: 110, m: [26, 10, 34, 48], x: { min: 0, max: vmax, n: 6, format: v => C.fr(v, 0) + ' ms', titre: 'τ' }, y: { min: 0, max: 1, ticks: [] } }).axes();
      taus.forEach((t, i) => c.survol(c.cercle(c.X(t), c.Y(0.3 + 0.4 * ((i * 0.618) % 1)), 3.6, { fill: MESURE, opacity: 0.8 }), T('échelon {a} → {b} % : τ = {t} ms, retard {d} ms', { a: C.fr(100 * Ech.u0[i], 0), b: C.fr(100 * Ech.u1[i], 0), t: C.fr(t, 1), d: C.fr(Ech.td_ms[i], 1) })));
      const xs = c.X(1e3 * Ech.tau_sim), xm = c.X(1e3 * Ech.tau_med);
      G.S('line', { x1: xs, x2: xs, y1: c.y1 - 4, y2: c.y0, stroke: MODELE, 'stroke-width': 2.4 }, c.g);
      c.texte(xs + 5, c.y1 + 4, T('simulateur {t} ms', { t: C.fr(1e3 * Ech.tau_sim, 0) }), { style: 'font-size:11px;font-weight:600;fill:' + MODELE });
      G.S('line', { x1: xm, x2: xm, y1: c.y1 + 10, y2: c.y0, stroke: MESURE, 'stroke-width': 1.2, 'stroke-dasharray': '3 3' }, c.g);
      c.texte(xm - 5, c.y1 + 4, T('médiane {t}', { t: C.fr(1e3 * Ech.tau_med, 1) }), { 'text-anchor': 'end', style: 'font-size:11px;fill:' + MESURE });
    }
    if (B.servo) {
      const el = $('#g-servo'), S = B.servo, tm = S.t[S.t.length - 1];
      const all = S.mesure.concat(S.consigne, S.modele, S.modele_sim || []);
      const c = new G.Cadre(el, { l: larg(el), h: 290, m: [34, 10, 36, 48], x: { min: 0, max: tm, n: 6, format: v => C.fr(v, 0) + ' s' }, y: { min: Math.min(...all) - 5, max: Math.max(...all) + 5, titre: T('angle de l\'arbre du servo (°)') } }).axes();
      c.ligne(S.t.map((t, i) => [t, S.consigne[i]]), { stroke: '#C8423B', 'stroke-width': 1.2, 'stroke-dasharray': '4 3' });
      S.t.forEach((t, i) => { if (i % 2 === 0) c.cercle(c.X(t), c.Y(S.mesure[i]), 1.7, { fill: MESURE, opacity: 0.8 }); });
      c.ligne(S.t.map((t, i) => [t, S.modele[i]]), { stroke: '#8FA8EE', 'stroke-width': 1.4 });
      if (S.modele_sim) c.ligne(S.t.map((t, i) => [t, S.modele_sim[i]]), { stroke: MODELE, 'stroke-width': 2 });
      legende(el, [[T('consigne'), '#C8423B'], [T('position lue (100 Hz)'), MESURE, 'pt'], [T('modèle identifié, {r}° rms', { r: C.fr(S.rms_deg, 2) }), '#8FA8EE'], [T('forme du simulateur, {r}° rms', { r: C.fr(S.rms_sim_deg, 2) }), MODELE]]);
    }
  }

  // ================================================================ volet validation : dynamique complète, origines des chiffres, mesuré contre simulé
  const ORIG = { CAO: ['CAO', 'cao'], banc: ['banc', 'banc'], fiche: ['fiche technique', 'fiche'], 'littérature': ['littérature', 'litt'], calcul: ['calcul', 'calcul'], estimation: ['estimation', 'estim'] };
  const ORIG_C = { CAO: '#2156F2', banc: '#1C2541', fiche: '#2B8A80', 'littérature': '#6A47C2', calcul: '#717A8C', estimation: '#B07A1F' };
  // libellés lisibles des origines et des constantes : js/sources.js (ORIGINES_LISIBLES, CONSTANTES_LISIBLES) s'il est chargé, sinon T()
  const origNom = k => { const O = window.ORIGINES_LISIBLES && window.ORIGINES_LISIBLES[k]; return (O && O[window.LANG]) || T((ORIG[k] || [k])[0]); };
  const constante = k => (window.CONSTANTES_LISIBLES && window.CONSTANTES_LISIBLES[k]) || null;
  const champ = (L, nom) => (L && L[nom + '_' + window.LANG]) || '';
  function dynamique() {
    C.formules($('#dynamique')).catch(e => console.error(e));
    if (window.CORPS_LIBRE) window.CORPS_LIBRE.init();
  }
  function origines() {
    const O = I.origines; if (!O) return;
    C.formules($('#origines')).catch(e => console.error(e));
    const ordre = Object.keys(ORIG).filter(k => O.comptes[k]);
    // barre empilée : une case par origine, largeur proportionnelle au nombre de constantes
    const el = $('#g-origines');
    const dessiner = () => {
      const L = Math.round(el.clientWidth || 700), etroit = L < 560, hb = 34;
      const c = new G.Cadre(el, { l: L, h: etroit ? 140 : 86, m: [6, 2, 4, 2], x: { min: 0, max: O.n }, y: { min: 0, max: 1, ticks: [] } });
      let x0 = 0;
      ordre.forEach((k, i) => {
        const n = O.comptes[k], xa = c.X(x0), xb = c.X(x0 + n);
        const r = c.rect(xa + 1, 6, xb - xa - 2, hb, { fill: ORIG_C[k], rx: 3 });
        c.survol(r, T('{o} : {n} constantes', { o: origNom(k), n }));
        if (!etroit && xb - xa > 70) {
          c.texte(xa + 6, 6 + hb + 18, origNom(k), { style: 'font-weight:600;font-size:12.5px;fill:' + ORIG_C[k] });
          c.texte(xa + 6, 6 + hb + 34, T('{n} constantes', { n }), { style: 'font-size:12px' });
        } else if (!etroit) c.texte(xa + 3, 6 + hb + 18, origNom(k).split(' ')[0], { style: 'font-weight:600;font-size:11px;fill:' + ORIG_C[k] });
        if (xb - xa > 26) c.texte((xa + xb) / 2, 6 + hb / 2 + 5, String(n), { 'text-anchor': 'middle', style: 'font-weight:700;font-size:13px;fill:#ffffff;pointer-events:none' });
        if (etroit) {   // téléphone : légende en deux colonnes sous la barre
          const col = i % 2, lig = Math.floor(i / 2), xl = 4 + col * (L / 2), yl = 6 + hb + 24 + lig * 22;
          c.rect(xl, yl - 10, 11, 11, { fill: ORIG_C[k], rx: 2 });
          c.texte(xl + 16, yl, origNom(k) + T(' : ') + n, { style: 'font-size:12.5px' });
        }
        x0 += n;
      });
    };
    dessiner();
    let lo = 0;
    new ResizeObserver(() => { if (Math.abs(el.clientWidth - lo) > 8) { lo = el.clientWidth; dessiner(); } }).observe(el);
    // filtres + tableau
    const tb = $('#tab-origines tbody'), filtres = $('#origines-filtres');
    let choix = 'tout';
    const depot = (I.url_depot || '').replace(/\/$/, '');
    const virgule = t => C.nombreTexte(t);
    // Constante : nom lisible (repli : identifiant) ; Source et Donnée : textes de js/sources.js, sinon provenance() (jamais un chemin) ;
    // le lien vers le dépôt reste sur la colonne Donnée, sans chemin visible
    const remplir = () => {
      tb.innerHTML = '';
      O.lignes.filter(l => choix === 'tout' || l.t === choix).forEach(l => {
        const o = ORIG[l.t] || [l.t, 'estim'], Lc = constante(l.k);
        const nom = champ(Lc, 'nom'), src = champ(Lc, 'source') || C.provenance(l.s), don = champ(Lc, 'donnee') || C.provenance(l.l);
        tb.appendChild(C.el('tr', {}, [C.el('td', {}, [nom ? C.el('span', { texte: nom }) : C.el('code', { texte: l.k })]), C.el('td', { class: 'n', texte: virgule(l.v) }), C.el('td', { texte: T(l.u || '') }),
          C.el('td', {}, [C.el('span', { class: 'src ' + o[1], texte: origNom(l.t) })]), C.el('td', { class: 'src-texte', texte: src }),
          C.el('td', { class: 'lien' }, don ? [C.el('a', { href: depot + '/blob/main/' + l.l, texte: don })] : [])]));
      });
    };
    [['tout', T('Toutes ({n})', { n: O.n })]].concat(ordre.map(k => [k, origNom(k) + ' (' + O.comptes[k] + ')'])).forEach(([k, t]) => {
      const b = C.el('button', { type: 'button', 'aria-pressed': String(k === choix), texte: t, 'data-orig': k });
      b.addEventListener('click', () => { choix = k; $$('button', filtres).forEach(x => x.setAttribute('aria-pressed', String(x === b))); remplir(); });
      filtres.appendChild(b);
    });
    remplir();
    const fl = $('#fil-liste');
    O.lignes.filter(l => l.t === 'banc').forEach(l => { const nom = champ(constante(l.k), 'nom'); fl.appendChild(C.el('li', {}, [nom ? C.el('span', { texte: nom }) : C.el('code', { texte: l.k }), C.el('span', { texte: ' ' + virgule(l.v) + ' ' + T(l.u || '') })])); });
  }
  function realite() {
    const V = I.validation; if (!V) return;
    C.formules($('#realite')).catch(e => console.error(e));
    const larg = el => Math.max(280, Math.round(el.clientWidth || 380));
    const MES = '#1C2541', SIM = '#2156F2';
    // lâchers : mesuré (points) contre simulé en validation croisée (trait)
    const noms = { petit: T('Petit lâcher'), moyen: T('Moyen lâcher'), grand: T('Grand lâcher') };
    const dessinerLachers = () => ['petit', 'moyen', 'grand'].forEach(tl => {
      const el = $('#g-lacher-' + tl), K = V.lachers.courbes[tl]; if (!el || !K) return;
      const n = K.mesure.length, tmax = Math.min((n - 1) * K.dt, 30), nn = Math.floor(tmax / K.dt + 1e-6) + 1;
      const amp = Math.max(...K.mesure.slice(0, nn).map(Math.abs)) * 1.15;
      const c = new G.Cadre(el, { l: larg(el), h: 220, m: [30, 8, 36, 46], x: { min: 0, max: tmax, n: 5, format: v => C.fr(v, 0) + ' s' }, y: { min: -amp, max: amp, n: 4, format: v => C.fr(v, 0) + '°', titre: T('{n} : angle du bras (°)', { n: noms[tl] }) } }).axes();
      const pas = Math.max(1, Math.round(nn / 300));
      for (let k = 0; k < nn; k += pas) c.cercle(c.X(k * K.dt), c.Y(K.mesure[k]), 1.7, { fill: MES, opacity: 0.8 });
      c.ligne(K.simule.slice(0, nn).map((v, k) => [k * K.dt, v]), { stroke: SIM, 'stroke-width': 1.6 });
      const e = K.erreurs;
      c.texte(c.x1, c.y1 + 2, T('jamais vu : {r}° rms ; période {s}{p} %', { r: C.fr(e.rms_deg, 1), s: e.ecart_periode >= 0 ? '+' : '−', p: C.fr(Math.abs(100 * e.ecart_periode), 1) }), { 'text-anchor': 'end', style: 'font-size:11.5px;font-weight:600;fill:' + SIM });
    });
    dessinerLachers();
    // prédiction en boucle ouverte sur le journal NMPC : mesure (points) et prédictions successives de 1 s (traits)
    const dessinerPred = () => {
      const el = $('#g-prediction'), P = V.predictions.nmpc, Mw = P && P.montre; if (!el || !Mw) return;
      const n = Mw.mesure.length, tm = (n - 1) * Mw.dt;
      const brut = Mw.mesure.slice();
      for (let k = 1; k < n; k++) { while (brut[k] - brut[k - 1] > 180) brut[k] -= 360; while (brut[k] - brut[k - 1] < -180) brut[k] += 360; }
      const preds = Mw.predictions.map(p => { const k0 = Math.round(p.t / Mw.dt), dec = Math.round((brut[k0] - p.a[0]) / 360) * 360; return { t: p.t, a: p.a.map(v => v + dec) }; });
      const tous = brut.concat(...preds.map(p => p.a));
      const lo = Math.floor((Math.min(...tous) - 10) / 90) * 90, hi = Math.ceil((Math.max(...tous) + 10) / 90) * 90;
      const ty = []; for (let v = lo; v <= hi; v += 90) ty.push(v);
      const c = new G.Cadre(el, { l: larg(el), h: 300, m: [32, 8, 38, 50], x: { min: 0, max: tm, n: 6, format: v => C.fr(v, 0) + ' s' }, y: { min: lo, max: hi, ticks: ty, format: v => C.fr(v, 0) + '°', titre: T('bras : angle depuis la position pendante, déroulé (°)') } }).axes();
      preds.forEach(p => {
        c.ligne(p.a.map((v, i) => [p.t + i * Mw.dt_pred, v]), { stroke: SIM, 'stroke-width': 1.6, opacity: 0.85 });
        c.cercle(c.X(p.t), c.Y(p.a[0]), 3.4, { fill: '#F7F9FB', stroke: SIM, 'stroke-width': 1.6 });
      });
      for (let k = 0; k < n; k += 3) c.cercle(c.X(k * Mw.dt), c.Y(brut[k]), 2.1, { fill: MES });
      const lg2 = el.querySelector('.legende') || el.appendChild(C.el('div', { class: 'legende' }));
      lg2.innerHTML = '';
      [[T('bras mesuré (codeur, 100 Hz)'), MES, 'pt'], [T('prédiction du modèle sur 1 s, depuis l\'état mesuré (rond creux)'), SIM]].forEach(([t, col, k]) => lg2.appendChild(C.el('span', {}, [C.el('i', { class: k || '', style: 'background:' + col }), t])));
    };
    dessinerPred();
    // tableaux
    const td = (t, cl) => C.el('td', cl ? { class: cl, html: t } : { html: t });
    const pc = (x, nd) => (x >= 0 ? '' : '−') + C.fr(Math.abs(100 * x), nd === undefined ? 1 : nd) + C.PCT;
    const S = V.lachers.synthese;
    ['petit', 'moyen', 'grand'].forEach(tl => {
      const a = S[tl].publie, b = S[tl].croisee;
      $('#tab-lachers tbody').appendChild(C.el('tr', {}, [td(noms[tl]), td(String(b.n), 'n'), td(C.fr(b.amp0_deg[0], 0) + '-' + C.fr(b.amp0_deg[1], 0) + '°', 'n'),
        td(C.fr(a.rms_deg_med, 2) + '°', 'n'), td('<mark class="ident">' + C.fr(b.rms_deg_med, 2) + '°</mark>', 'n'), td(pc(b.rms_rel_med), 'n'), td(pc(b.ecart_periode_med, 2), 'n'), td(pc(b.ecart_amp_med), 'n')]));
    });
    ['nmpc', 'rl', 'poussee'].forEach(k => {
      const P = V.predictions[k]; if (!P) return;
      Object.keys(P.horizons).forEach((h, i) => {
        const r = P.horizons[h];
        $('#tab-predictions tbody').appendChild(C.el('tr', {}, [td(i ? '' : T(P.nom) + ' <span class="discret">' + (P.vu_identification ? T('(vu par l\'identification)') : T('(jamais vu)')) + '</span>'),
          td(C.fr(+h, 2) + ' s', 'n'), td(String(r.n), 'n'), td(C.fr(r.excursion_mediane_deg, 1) + '°', 'n'), td('<mark class="ident">' + C.fr(r.mediane_deg, 2) + '°</mark>', 'n'),
          td(C.fr(r.p90_deg, 1) + '°', 'n'), td(C.fr(r.naif_mediane_deg, 2) + '°', 'n'), td(C.fr(100 * r.part_meilleur, 0) + C.PCT, 'n')]));
      });
    });
    const B = I.banc || {}, bil = [];
    if (B.paliers) bil.push([T('Poussée de l\'hélice contre régime'), T('39 paliers (jauge)'), T('T = k<sub>T</sub> Ω²'), T('{p} % rms', { p: C.fr(100 * B.paliers.rms_rel, 1) }), '#sm-helice']);
    if (B.regime) bil.push([T('Régime établi contre gaz'), T('paliers, télémétrie du contrôleur électronique de vitesse'), T('modèle électrique, constantes du simulateur'), T('{p} % rms', { p: C.fr(100 * B.regime.rms_rel, 0) }), '#sm-regime']);
    if (B.echelons) bil.push([T('Constante de temps du moteur'), T('médiane de 41 échelons : {t} ms', { t: C.fr(1e3 * B.echelons.tau_med, 1) }), T('{t} ms (prudent)', { t: C.fr(1e3 * B.echelons.tau_sim, 0) }), '+' + C.fr(1e3 * (B.echelons.tau_sim - B.echelons.tau_med), 1) + ' ms', '#sm-dynamique']);
    if (B.servo) bil.push([T('Position du servo, consignes aléatoires'), T('20 000 lectures à 100 Hz'), T('forme du simulateur'), T('{r}° rms', { r: C.fr(B.servo.rms_sim_deg, 2) }), '#sm-servo']);
    ['petit', 'moyen', 'grand'].forEach(tl => bil.push([T('Lâcher libre du bras, {t}', { t: T(tl) }), T('{n} oscillations jamais vues', { n: S[tl].croisee.n }), T('modèle du bras, ajusté sur les autres séries'), T('{r}° rms ; période {p}', { r: C.fr(S[tl].croisee.rms_deg_med, 1), p: pc(S[tl].croisee.ecart_periode_med, 2) }), '#tab-lachers']));
    ['nmpc', 'rl'].forEach(k => { const P = V.predictions[k]; if (P) bil.push([T('Bras en boucle fermée, prédiction à 0,5 s'), T(P.nom), T('modèle du pendule, tête et gaz mesurés imposés'), T('{d}° (médiane)', { d: C.fr(P.horizons['0.50'].mediane_deg, 2) }), '#tab-predictions']); });
    bil.forEach(([g, m, s, e, a]) => $('#tab-bilan tbody').appendChild(C.el('tr', {}, [td(g), td(m), td(s), td(e, 'n'), td('<a href="' + a + '">' + T('voir') + '</a>')])));
    const Nm = V.numerique;
    [[T('Chute libre sans air pendant 3 s : écart à la solution exacte'), C.fr(Nm.chute_libre_err_max_m * 1e6, 0) + ' µm', 'test_chute_libre'],
      [T('Sans poussée ni frottement pendant 10 s : dérive de l\'énergie'), T('{v}·10⁻⁶ (relative)', { v: C.fr(Nm.energie_derive_rel_10s * 1e6, 0) }), 'test_conservation_energie_moment'],
      [T('Idem : dérive du moment cinétique (repère du sol)'), T('{v}·10⁻⁶ (relative)', { v: C.fr(Nm.moment_cinetique_derive_rel_10s * 1e6, 1) }), 'test_conservation_energie_moment'],
      [T('Norme du quaternion après renormalisation'), T('|‖q‖ − 1| ≤ {v}·10⁻⁷', { v: C.fr(Nm.quaternion_ecart_max * 1e7, 1) }), 'test_quaternion_norme'],
      [T('Pôle instable du vol stationnaire (jacobienne exacte = différences finies)'), '+' + C.fr(Nm.pole_instable_stationnaire, 2) + ' s⁻¹', 'test_linearisation_poles_commandabilite'],
      [T('Échelon de 10° du cardan : temps de réponse à 90 %'), T('{v} ms (retard 15 ms + vitesse + τ)', { v: C.fr(Nm.cardan_t90_ms, 0) }), T('figure de validation B')]
    ].forEach(([v, r, t]) => $('#tab-numerique tbody').appendChild(C.el('tr', {}, [td(v), td(r, 'n'), td('<code>' + t + '</code>')])));
    let lg = 0;
    new ResizeObserver(() => { const w = $('#realite').clientWidth; if (Math.abs(w - lg) > 30) { lg = w; dessinerLachers(); dessinerPred(); } }).observe($('#realite'));
  }

  // ================================================================ sommaire actif
  function sommaire() {
    const nav = $('#sommaire'), liens = $$('a', nav);
    new IntersectionObserver(es => es.forEach(e => nav.classList.toggle('visible', !e.isIntersecting)), { threshold: 0.2 }).observe($('#heros'));
    const io = new IntersectionObserver(es => es.forEach(e => {
      if (e.isIntersecting) liens.forEach(a => a.classList.toggle('actif', a.getAttribute('href') === '#' + e.target.id));
    }), { rootMargin: '-40% 0px -55% 0px' });
    liens.forEach(a => { const s = $(a.getAttribute('href')); if (s) io.observe(s); });
  }

  // ================================================================ bascule clair / sombre (choix mémorisé dans localStorage)
  // Le lien de langue (a.langue, même pilule) se place à gauche du bouton : sa largeur est publiée dans --l-bascule (style.css).
  function bascule() {
    const b = $('#bascule-theme'); if (!b) return;
    const langue = $('a.langue');
    const largeur = () => { if (b.offsetWidth) document.documentElement.style.setProperty('--l-bascule', b.offsetWidth + 'px'); };
    const maj = () => { b.querySelector('.bt-texte').textContent = C.sombre() ? T('Mode clair') : T('Mode sombre'); b.dataset.theme = C.theme(); largeur(); };
    b.addEventListener('click', () => C.definirTheme(C.sombre() ? 'clair' : 'sombre', true));
    C.surTheme(maj); maj();
    if ('ResizeObserver' in window) new ResizeObserver(largeur).observe(b);
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(largeur).catch(() => {});
    if ('IntersectionObserver' in window) new IntersectionObserver(es => { const hors = !es[es.length - 1].isIntersecting; b.classList.toggle('hors-heros', hors); if (langue) langue.classList.toggle('hors-heros', hors); }, { rootMargin: '-40px 0px 0px 0px' }).observe($('#heros'));
  }

  // ================================================================ démarrage : le héros d'abord, le reste à l'approche
  function surveiller(sel, fn) { const e = $(sel); if (e) C.quandVisible(e, () => Promise.resolve().then(fn).catch(er => console.error(er))); }
  heros().catch(e => erreur($('#heros-source'), e));
  bascule(); schema(); sommaire();
  surveiller('#engin', caoFusee);
  surveiller('#vols', vols);
  surveiller('#resultats', resultats);
  surveiller('#horizon', horizon);
  surveiller('#cardan', grille);
  surveiller('#calcul', calcul);
  surveiller('#pourquoi', () => { borne(); information(); return echecs(); });
  surveiller('#etage', etage);
  surveiller('#banc', () => { banc(); return caoPendule(); });
  surveiller('#dynamique', dynamique);
  surveiller('#origines', origines);
  surveiller('#realite', realite);
})();
