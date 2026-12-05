/* Petits graphiques SVG faits main (mêmes typographies et couleurs que la page). */
(function () {
  'use strict';
  const C = window.COMMUN, NS = 'http://www.w3.org/2000/svg';
  function S(tag, a, parent) {
    const e = document.createElementNS(NS, tag);
    C.peindre(e, a);   // couleurs -> variables CSS : le thème change sans redessiner
    if (parent) parent.appendChild(e);
    return e;
  }
  function graduations(min, max, n) {
    const pas0 = (max - min) / Math.max(n, 1), p10 = Math.pow(10, Math.floor(Math.log10(pas0)));
    const pas = [1, 2, 2.5, 5, 10].map(k => k * p10).find(k => k >= pas0) || pas0;
    const out = [];
    for (let v = Math.ceil(min / pas - 1e-9) * pas; v <= max + 1e-9; v += pas) out.push(Math.round(v / pas) * pas);
    return out;
  }
  // Cadre : repère, axes, grille ; échelles x (linéaire ou bandes) et y (linéaire ou log)
  class Cadre {
    constructor(el, o) {
      this.o = o = Object.assign({ l: 640, h: 300, m: [30, 16, 40, 52], x: {}, y: {} }, o);
      el.innerHTML = '';
      this.svg = S('svg', { class: 'graphe', viewBox: '0 0 ' + o.l + ' ' + o.h, role: 'img', 'aria-label': o.titre || '' }, el);
      const [mh, md, mb, mg] = o.m;
      this.x0 = mg; this.x1 = o.l - md; this.y0 = o.h - mb; this.y1 = mh;
      this.gGrille = S('g', { class: 'grille' }, this.svg);
      this.gAxe = S('g', { class: 'axe' }, this.svg);
      this.g = S('g', {}, this.svg);
      this.gHaut = S('g', {}, this.svg);
    }
    X(v) { const x = this.o.x; if (x.log) return this.x0 + (Math.log10(v) - Math.log10(x.min)) / (Math.log10(x.max) - Math.log10(x.min)) * (this.x1 - this.x0); return this.x0 + (v - x.min) / (x.max - x.min) * (this.x1 - this.x0); }
    Y(v) { const y = this.o.y; if (y.log) return this.y0 - (Math.log10(v) - Math.log10(y.min)) / (Math.log10(y.max) - Math.log10(y.min)) * (this.y0 - this.y1); return this.y0 - (v - y.min) / (y.max - y.min) * (this.y0 - this.y1); }
    axes() {
      const o = this.o, fy = o.y.format || (v => C.fr(v, o.y.nd || 0)), fx = o.x.format || (v => C.fr(v, o.x.nd || 0));
      const ty = o.y.ticks || (o.y.log ? [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000].filter(v => v >= o.y.min && v <= o.y.max) : graduations(o.y.min, o.y.max, o.y.n || 5));
      ty.forEach(v => {
        S('line', { x1: this.x0, x2: this.x1, y1: this.Y(v), y2: this.Y(v) }, this.gGrille);
        S('text', { x: this.x0 - 8, y: this.Y(v) + 4, 'text-anchor': 'end' }, this.gAxe).textContent = fy(v);
      });
      if (!o.x.bandes) {
        const tx = o.x.ticks || graduations(o.x.min, o.x.max, o.x.n || 6);
        tx.forEach(v => {
          S('line', { x1: this.X(v), x2: this.X(v), y1: this.y0, y2: this.y0 + 5 }, this.gAxe);
          S('text', { x: this.X(v), y: this.y0 + 18, 'text-anchor': 'middle' }, this.gAxe).textContent = fx(v);
        });
      }
      S('line', { x1: this.x0, x2: this.x1, y1: this.y0, y2: this.y0 }, this.gAxe);
      if (o.y.titre) S('text', { x: Math.max(2, this.x0 - 44), y: this.y1 - 14, 'text-anchor': 'start', style: 'font-weight:600' }, this.gAxe).textContent = o.y.titre;
      if (o.x.titre) S('text', { x: this.x1, y: this.y0 + 34, 'text-anchor': 'end', style: 'font-weight:600' }, this.gAxe).textContent = o.x.titre;
      return this;
    }
    ligne(pts, st, parent) {
      const d = pts.filter(p => p && isFinite(p[1])).map((p, i) => (i ? 'L' : 'M') + this.X(p[0]).toFixed(1) + ',' + this.Y(p[1]).toFixed(1)).join('');
      return S('path', Object.assign({ d, fill: 'none', stroke: '#1C2541', 'stroke-width': 2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round' }, st), parent || this.g);
    }
    rect(x, y, l, h, st, parent) { return S('rect', Object.assign({ x, y, width: Math.max(0, l), height: Math.max(0, h) }, st), parent || this.g); }
    cercle(x, y, r, st, parent) { return S('circle', Object.assign({ cx: x, cy: y, r }, st), parent || this.g); }
    texte(x, y, t, st, parent) { const e = S('text', Object.assign({ x, y }, st), parent || this.g); e.textContent = t; return e; }
    survol(e, html) {
      e.style.cursor = 'default';
      e.addEventListener('pointermove', ev => C.bulle(typeof html === 'function' ? html() : html, ev));
      e.addEventListener('pointerleave', () => C.bulle(null));
      return e;
    }
  }
  window.GRAPHES = { Cadre, S, graduations };
})();
