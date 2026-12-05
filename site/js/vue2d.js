/* Vues de côté animées (canvas 2D) : trajectoires réelles projetées dans le plan d'approche (distance horizontale à la
   cible, altitude). Plusieurs panneaux côte à côte possibles. Le dessin de l'engin est agrandi (pas à l'échelle de la trajectoire) mais ses proportions
   sont celles de la CAO (profil extérieur, cage, cardan braqué, hélices coaxiales, flux d'air), avec son ombre au sol. */
(function () {
  'use strict';
  const C = window.COMMUN, T = (s, p) => window.T(s, p);

  // adaptateur : trace 3D de la fusée -> fonctions de la vue
  function adapterFusee(tr) {
    const x0 = tr.p[0], y0 = tr.p[1], n0 = Math.hypot(x0, y0);
    const ux = n0 > 0.3 ? x0 / n0 : 1, uy = n0 > 0.3 ? y0 / n0 : 0;
    return {
      n: tr.n, dt: tr.dt || C.DT, tc: tr.tc, s: tr.s, verdict: C.verdict(tr),
      pos: k => [tr.p[3 * k] * ux + tr.p[3 * k + 1] * uy, tr.p[3 * k + 2]],
      angle: k => {
        const w = tr.q[4 * k], x = tr.q[4 * k + 1], y = tr.q[4 * k + 2], z = tr.q[4 * k + 3];
        const ax = 2 * (x * z + w * y), ay = 2 * (y * z - w * x), az = 1 - 2 * (x * x + y * y);
        return Math.atan2(ax * ux + ay * uy, az);
      },
      // direction de la poussée dans le plan d'approche, relative à l'axe de la fusée (cardan vu de côté, rad)
      cardan: k => {
        const dx = tr.d[2 * k] * Math.PI / 180, dy = tr.d[2 * k + 1] * Math.PI / 180;
        if (!dx && !dy) return 0;
        const ab = [Math.sin(dy), -Math.sin(dx) * Math.cos(dy), Math.cos(dx) * Math.cos(dy)];
        const w = tr.q[4 * k], x = tr.q[4 * k + 1], y = tr.q[4 * k + 2], z = tr.q[4 * k + 3];
        const R = [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]];
        const aw = R.map(r => r[0] * ab[0] + r[1] * ab[1] + r[2] * ab[2]);
        const ax = R[0][2], ay = R[1][2], az = R[2][2];
        return Math.atan2(aw[0] * ux + aw[1] * uy, aw[2]) - Math.atan2(ax * ux + ay * uy, az);
      },
      force: k => Math.min(1, tr.T[k] / 22),
      type: 'fusee', hauteur: 1, largeur: 0.28
    };
  }
  // adaptateur : trace de l'étage (modèle plan)
  function adapterEtage(tr) {
    const n = tr.x.length;
    return {
      n, dt: tr.dt, tc: null, s: tr.succes, verdict: (tr.succes ? T('posé, ') : T('échec, ')) + T('{m} kg d\'ergols', { m: C.fr(tr.ergols, 0) }),
      pos: k => [tr.x[k], tr.z[k]],
      angle: k => tr.theta[k] * Math.PI / 180,
      flamme: k => (tr.theta[k] + tr.delta[k]) * Math.PI / 180,
      force: k => Math.min(1, tr.poussee_kN[k] / 100),
      type: 'etage', hauteur: 1, largeur: 0.11
    };
  }


  // ------------------------------------------------------------------ dessins des engins (vue de côté)
  // Fusée : silhouette du profil extérieur de la CAO (params/profil_ext.json, mêmes sommets que js/schema.js), en mm,
  // origine au pivot du cardan, y vers le nez ; CdG à 141,5 mm au-dessus du pivot (params/fusee_params.json).
  const PROFIL = [[82.6, -88], [82.6, 86.5], [80.4, 98.5], [74.4, 110.5], [65.1, 122.5], [55.7, 134.5], [46.3, 146.5], [37.0, 158.5],
    [32.7, 170.5], [32.7, 338.5], [32.6, 350.5], [32.4, 362.5], [31.9, 374.5], [31.1, 386.5], [30.2, 398.5], [29.0, 410.5],
    [27.5, 422.5], [25.9, 434.5], [23.9, 446.5], [21.8, 458.5], [19.4, 470.5], [11.9, 482.5], [0, 487]];
  const AILERON = [[82.6, -15], [88.1, -21.5], [103.4, -33.5], [118.7, -45.5], [150.7, -57.5], [154.0, -69.5], [154.5, -81.5],
    [154.5, -93.5], [152.7, -103], [146, -103], [118, -88], [82.6, -79]];
  const FENETRES = [[-80, -20], [-6, 40], [52, 80]], COLONNES = [-71, -36, 0, 36];
  const Z_BAS = -106, Z_HAUT = 487, Z_CDG = 141.5, R_HELICE = 64.7;
  function rgb(hex) { const n = parseInt(String(hex).slice(1), 16); return [(n >> 16) & 255, (n >> 8) & 255, n & 255]; }
  function mel(hex, k, a) {   // mélange vers le blanc (k > 0) ou le noir (k < 0)
    const c = rgb(hex).map(v => Math.round(k > 0 ? v + (255 - v) * k : v * (1 + k)));
    return 'rgba(' + c.join(',') + ',' + (a === undefined ? 1 : a) + ')';
  }
  function chemin(x, pts, sym) {
    x.beginPath();
    pts.forEach((p, i) => (i ? x.lineTo(p[0], p[1]) : x.moveTo(p[0], p[1])));
    if (sym) pts.slice().reverse().forEach(p => x.lineTo(-p[0], p[1]));
    x.closePath();
  }
  function ombre(x, sx, sy, sol, l, alt) {
    const k = Math.max(0, 1 - alt / 260);
    if (k <= 0) return;
    x.save(); x.fillStyle = 'rgba(4,8,20,' + (0.5 * k).toFixed(3) + ')';
    x.beginPath(); x.ellipse(sx, sol + 1, l * (0.9 + 0.8 * (1 - k)), 2.2 + 1.5 * k, 0, 0, 2 * Math.PI); x.fill(); x.restore();
  }
  function dessinerFusee(x, sx, sy, sol, ang, gam, fl, T, coul, attenue, t) {
    const s = T / (Z_HAUT - Z_BAS), lpx = 1 / s;
    ombre(x, sx, sy, sol, 160 * s, sol - sy);
    x.save();
    x.globalAlpha = attenue ? 0.45 : 1;
    x.translate(sx, sy); x.rotate(ang); x.scale(s, -s); x.translate(0, -Z_BAS);   // ancré au bas des patins
    // flux d'air sous les hélices (le long de l'axe du bloc moteur, braqué de γ par le cardan), longueur ∝ poussée
    if (fl > 0.02) {
      x.save(); x.rotate(-gam);
      const L = 140 + 520 * fl, y0 = -56;
      const g = x.createLinearGradient(0, y0, 0, y0 - L);
      g.addColorStop(0, 'rgba(205,225,255,.62)'); g.addColorStop(0.5, 'rgba(170,200,255,.22)'); g.addColorStop(1, 'rgba(150,185,255,0)');
      x.fillStyle = g; x.beginPath(); x.moveTo(-62, y0); x.lineTo(62, y0); x.lineTo(44 + 30 * fl, y0 - L); x.lineTo(-44 - 30 * fl, y0 - L); x.closePath(); x.fill();
      x.strokeStyle = 'rgba(220,235,255,.35)'; x.lineWidth = 1.1 * lpx;
      const ph = ((t || 0) * 6) % 1;
      [-34, 0, 34].forEach((xx, i) => { x.setLineDash([60, 70]); x.lineDashOffset = -ph * 130 - i * 40; x.beginPath(); x.moveTo(xx, y0 - 10); x.lineTo(xx * 0.85, y0 - L * 0.85); x.stroke(); });
      x.setLineDash([]); x.restore();
    }
    // ailerons (deux de profil) et patins
    x.lineJoin = 'round';
    [1, -1].forEach(sg => { chemin(x, AILERON.map(p => [sg * p[0], p[1]])); x.fillStyle = mel(coul, -0.25); x.fill(); x.strokeStyle = mel(coul, -0.55); x.lineWidth = 1 * lpx; x.stroke(); });
    x.fillStyle = mel(coul, -0.5); [-1, 1].forEach(sg => { x.fillRect(sg > 0 ? 136 : -164, Z_BAS, 28, 7); });
    // corps : ombrage cylindrique (clair à gauche, sombre à droite)
    chemin(x, PROFIL, true);
    const gc = x.createLinearGradient(-83, 0, 83, 0);
    gc.addColorStop(0, mel(coul, 0.35)); gc.addColorStop(0.35, mel(coul, 0.12)); gc.addColorStop(0.75, mel(coul, -0.15)); gc.addColorStop(1, mel(coul, -0.42));
    x.fillStyle = gc; x.fill();
    // cage ajourée : on voit le bloc moteur coaxial à travers les fenêtres
    x.save();
    x.beginPath(); FENETRES.forEach(([z0, z1]) => COLONNES.forEach(c0 => x.rect(c0 + 3, z0, 29, z1 - z0))); x.clip();
    x.fillStyle = 'rgba(10,14,28,.88)'; x.fillRect(-83, -90, 166, 180);
    x.rotate(-gam);
    x.fillStyle = '#9AA3B8'; x.fillRect(-16, 8, 32, 32); x.fillRect(-16, -40, 32, 32); x.fillStyle = '#C9CFDC'; x.fillRect(-6, -8, 12, 16);
    [49.6, -49.6].forEach(zz => { x.fillStyle = 'rgba(225,232,245,.7)'; x.beginPath(); x.ellipse(0, zz, R_HELICE, 5, 0, 0, 2 * Math.PI); x.fill(); });
    x.strokeStyle = 'rgba(255,190,120,.9)'; x.lineWidth = 1.4 * lpx; x.setLineDash([10, 8]); x.beginPath(); x.moveTo(0, -95); x.lineTo(0, 95); x.stroke(); x.setLineDash([]);
    x.restore();
    // contour, bague de transition, nez
    chemin(x, PROFIL, true); x.strokeStyle = mel(coul, -0.6); x.lineWidth = 1.1 * lpx; x.stroke();
    x.strokeStyle = mel(coul, -0.45); x.lineWidth = 0.8 * lpx; x.beginPath(); x.moveTo(-32.7, 172); x.lineTo(32.7, 172); x.moveTo(-82.6, 86.5); x.lineTo(82.6, 86.5); x.stroke();
    x.fillStyle = 'rgba(255,255,255,.22)'; x.fillRect(-24, 180, 9, 150);   // reflet du tube
    // pivot du cardan
    x.fillStyle = '#F4F6F9'; x.beginPath(); x.arc(0, 0, 6, 0, 2 * Math.PI); x.fill();
    x.restore();
  }
  // Étage réutilisable (modèle plan) : fût, inter-étage, ailettes à grille, jambes, tuyère braquée et flamme
  function dessinerEtage(x, sx, sy, sol, ang, gam, fl, T, coul, attenue) {
    const s = T / 100, lpx = 1 / s, R = 5.5;   // unités : 100 = hauteur de l'étage
    ombre(x, sx, sy, sol, 22 * s, sol - sy);
    x.save(); x.globalAlpha = attenue ? 0.45 : 1;
    x.translate(sx, sy); x.rotate(ang); x.scale(s, -s); x.translate(0, 3);   // ancré au pied des jambes
    if (fl > 0.02) {   // flamme dans l'axe de la tuyère
      x.save(); x.translate(0, -2); x.rotate(-gam);
      const L = 18 + 50 * fl, g = x.createLinearGradient(0, -6, 0, -6 - L);
      g.addColorStop(0, 'rgba(255,246,214,.98)'); g.addColorStop(0.25, 'rgba(255,200,110,.85)'); g.addColorStop(1, 'rgba(255,110,40,0)');
      x.fillStyle = g; x.beginPath(); x.moveTo(-3.2, -6); x.quadraticCurveTo(-5.5, -6 - L * 0.4, 0, -6 - L); x.quadraticCurveTo(5.5, -6 - L * 0.4, 3.2, -6); x.closePath(); x.fill();
      x.restore();
    }
    // tuyère
    x.save(); x.translate(0, -2); x.rotate(-gam); x.fillStyle = '#3B4152'; x.beginPath(); x.moveTo(-1.6, 2); x.lineTo(1.6, 2); x.lineTo(3.4, -6); x.lineTo(-3.4, -6); x.closePath(); x.fill(); x.restore();
    // jambes déployées
    x.strokeStyle = '#596075'; x.lineWidth = 1.6 * lpx; [-1, 1].forEach(sg => { x.beginPath(); x.moveTo(sg * R, 12); x.lineTo(sg * 14, -3); x.lineTo(sg * 16.5, -3); x.stroke(); });
    // fût : ombrage cylindrique, bande à la couleur de la méthode
    const g = x.createLinearGradient(-R, 0, R, 0);
    g.addColorStop(0, '#F4F6F9'); g.addColorStop(0.45, '#DCE1EA'); g.addColorStop(1, '#8F98AA');
    x.fillStyle = g; x.fillRect(-R, 0, 2 * R, 100);
    x.fillStyle = coul; x.fillRect(-R, 46, 2 * R, 7);
    x.fillStyle = '#2A2D36'; x.fillRect(-R, 86, 2 * R, 14);       // inter-étage
    x.fillStyle = '#4E5568'; x.fillRect(-R, 0, 2 * R, 4);          // jupe moteur
    // ailettes à grille
    x.fillStyle = '#596075'; [-1, 1].forEach(sg => x.fillRect(sg > 0 ? R : -R - 4.5, 88, 4.5, 6));
    x.strokeStyle = 'rgba(0,0,0,.45)'; x.lineWidth = 0.8 * lpx; x.strokeRect(-R, 0, 2 * R, 100);
    x.restore();
  }

  class VueCote {
    constructor(canvas, o) {
      this.cv = canvas; this.ctx = canvas.getContext('2d');
      this.o = Object.assign({ cible: 0.5, sol: '#59D93B', echelles: 'egales', marge: 0.12, taille: 30 }, o || {});
      this.panneaux = []; this.t = 0; this.lecture = false; this.vitesse = 1; this.visible = true;
      new ResizeObserver(() => this.dessiner()).observe(canvas);
      C.surTheme(() => this.dessiner());
      C.suivreVisibilite(canvas, v => { this.visible = v; if (v && this.lecture) this._boucle(); });
    }
    // panneaux : [{titre, vols: [{a (adaptateur), couleur, nom, epais}]}]
    definir(panneaux, opts) {
      this.panneaux = panneaux;
      Object.assign(this.o, opts || {});
      this.duree = Math.max(1, ...panneaux.flatMap(p => p.vols.map(v => v.a.n * v.a.dt)));
      // étendue commune
      let hmin = -1, hmax = 1, zmax = 2;
      panneaux.forEach(p => p.vols.forEach(v => { for (let k = 0; k < v.a.n; k++) { const [h, z] = v.a.pos(k); if (h < hmin) hmin = h; if (h > hmax) hmax = h; if (z > zmax) zmax = z; } }));
      this.e = { hmin: hmin - 0.6, hmax: hmax + 0.6, zmax: zmax * 1.06 };
      this.t = 0; this.dessiner();
    }
    jouer() { this.t = 0; this.lecture = true; this._t0 = null; this._boucle(); }
    _boucle() {
      if (this._raf) return;
      const pas = ts => {
        this._raf = null;
        if (!this.visible) return;
        if (this._t0 === null || this._t0 === undefined) this._t0 = ts;
        const dt = Math.min(0.1, (ts - (this._tp || ts)) / 1000); this._tp = ts;
        this.t += dt * this.vitesse;
        if (this.t >= this.duree) { this.t = this.duree; this.lecture = false; }
        this.dessiner();
        if (this.lecture) this._raf = requestAnimationFrame(pas);
      };
      this._tp = null;
      this._raf = requestAnimationFrame(pas);
    }
    montrerFin() { this.lecture = false; this.t = this.duree; this.dessiner(); }
    dessiner() {
      const cv = this.cv, dpr = Math.min(window.devicePixelRatio || 1, 2), W = cv.clientWidth, H = cv.clientHeight;
      if (!W || !H) return;
      if (cv.width !== Math.round(W * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); }
      const x = this.ctx; x.setTransform(dpr, 0, 0, dpr, 0, 0);
      const g = x.createLinearGradient(0, 0, 0, H), n = C.sombre(); g.addColorStop(0, n ? '#0B1124' : '#1A2240'); g.addColorStop(1, n ? '#222A48' : '#3B456C');
      x.fillStyle = g; x.fillRect(0, 0, W, H);
      const np = Math.max(1, this.panneaux.length);
      if (W < 620 && np > 1) {   // téléphone : panneaux empilés
        const hp = H / np;
        this.panneaux.forEach((p, i) => { x.save(); x.translate(0, i * hp); this._panneau(p, 0, W, hp); x.restore(); });
      } else {
        const lp = W / np;
        this.panneaux.forEach((p, i) => this._panneau(p, i * lp, lp, H));
      }
    }
    _panneau(p, ox, L, H) {
      const x = this.ctx, e = this.e, mg = 46, md = 14, mh = 30, mb = 34;
      const lw = L - mg - md, lh = H - mh - mb;
      let sx = lw / (e.hmax - e.hmin), sz = lh / e.zmax;
      if (this.o.echelles === 'egales') { const s = Math.min(sx, sz); sx = sz = s; }
      const X = h => ox + mg + (h - e.hmin) * sx, Y = z => H - mb - z * sz;
      this.taillePx = Math.max(30, Math.min(64, lh * 0.2)) * (this.o.taille / 30);
      // sol, cible
      x.strokeStyle = 'rgba(220,226,240,.35)'; x.lineWidth = 1;
      x.beginPath(); x.moveTo(ox + mg - 6, Y(0)); x.lineTo(ox + L - md, Y(0)); x.stroke();
      x.fillStyle = 'rgba(89,217,59,.25)'; x.fillRect(X(-this.o.cible), Y(0) - 3, (2 * this.o.cible) * sx, 6);
      x.fillStyle = this.o.sol; x.fillRect(X(-this.o.cible), Y(0), (2 * this.o.cible) * sx, 2);
      // graduations
      x.fillStyle = 'rgba(220,226,240,.7)'; x.font = '12px Archivo, sans-serif'; x.textAlign = 'right';
      const tz = window.GRAPHES.graduations(0, e.zmax, lh < 160 ? 2 : 4);
      tz.forEach(v => { x.fillText(C.fr(v, 0) + ' m', ox + mg - 8, Y(v) + 4); x.strokeStyle = 'rgba(220,226,240,.08)'; x.beginPath(); x.moveTo(ox + mg, Y(v)); x.lineTo(ox + L - md, Y(v)); x.stroke(); });
      x.textAlign = 'center';
      window.GRAPHES.graduations(e.hmin, e.hmax, 5).forEach(v => { if (X(v) < ox + L - md - (L > 330 ? 230 : 10)) x.fillText(C.fr(v, 0), X(v), H - mb + 18); });
      x.textAlign = 'right'; x.fillStyle = 'rgba(220,226,240,.7)'; x.font = '12px Archivo, sans-serif';
      if (L > 330) x.fillText(this.o.titreX || T('distance horizontale à la cible (m)'), ox + L - md, H - mb + 18);
      if (p.titre) { x.textAlign = 'left'; x.fillStyle = '#F3F5F8'; x.font = '600 13px Archivo, sans-serif'; x.fillText(p.titre, ox + mg, 20); }
      // vols
      const t = this.t;
      p.vols.forEach(v => {
        const a = v.a, kmax = Math.min(a.n - 1, Math.floor(t / a.dt));
        x.strokeStyle = v.couleur; x.lineWidth = v.epais || 2; x.globalAlpha = v.attenue ? 0.35 : 0.95; x.lineJoin = 'round';
        x.beginPath();
        for (let k = 0; k <= kmax; k++) { const [h, z] = a.pos(k); k ? x.lineTo(X(h), Y(z)) : x.moveTo(X(h), Y(z)); }
        x.stroke(); x.globalAlpha = 1;
        // engin
        const f = Math.max(0, Math.min(a.n - 1, t / a.dt)), k0 = Math.floor(f), k1 = Math.min(a.n - 1, k0 + 1), r = f - k0;
        const P0 = a.pos(k0), P1 = a.pos(k1), h = P0[0] * (1 - r) + P1[0] * r, z = P0[1] * (1 - r) + P1[1] * r;
        const ang = a.angle(k0) * (1 - r) + a.angle(k1) * r;
        const pose = a.tc !== null && a.tc !== undefined ? t >= a.tc : kmax >= a.n - 1;
        const fl = pose ? 0 : a.force(k0);
        const Tp = this.taillePx * a.hauteur;
        if (a.type === 'etage') dessinerEtage(x, X(h), Y(z), Y(0), ang, a.flamme ? a.flamme(k0) * (1 - r) + a.flamme(k1) * r - ang : 0, fl, Tp, v.couleur, v.attenue);
        else dessinerFusee(x, X(h - 0.2475 * Math.sin(ang)), Y(z - 0.2475 * Math.cos(ang)), Y(0), ang, a.cardan ? a.cardan(k0) * (1 - r) + a.cardan(k1) * r : 0, fl, Tp, v.couleur, v.attenue, t);
        if (pose && !v.attenue) {
          x.font = '600 12px Archivo, sans-serif'; x.textAlign = 'center';
          x.fillStyle = a.s ? '#9BEA84' : '#FF9C93';
          x.fillText(a.s ? '✓' : '✗', X(h), Y(z) - Tp * (a.type === 'etage' ? 0.62 : 0.66) - 8);
        }
      });
    }
  }
  window.VUE2D = { VueCote, adapterFusee, adapterEtage };
})();
