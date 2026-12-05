/* Langue de la page et traduction des chaînes écrites par le JavaScript.
   À charger AVANT js/commun.js (avec js/traductions.js, qui définit window.TRADUCTIONS).
   - window.LANG : 'en' si <html lang="en">, sinon 'fr'.
   - T(chaine[, params]) : en anglais, la traduction de TRADUCTIONS si elle existe, sinon la chaîne telle quelle (jamais d'erreur) ;
     en français, identité. params : gabarit « {x} » remplacé par params.x (ex. T('Épisode {i}', { i: 3 })).
   - T_html(fragment) : traduit les textes d'un fragment HTML (titres, cellules…) entre les balises, par le même dictionnaire.
   - T.manquants() : clés demandées en anglais sans traduction (aide au contrôle ; ?t_debug=1 les écrit dans <pre id="t-manquants">). */
(function () {
  'use strict';
  const lang = String(document.documentElement.getAttribute('lang') || 'fr').toLowerCase().slice(0, 2);
  window.LANG = lang === 'en' ? 'en' : 'fr';
  const manquants = [];
  function gabarit(s, p) {
    if (!p) return s;
    return String(s).replace(/\{(\w+)\}/g, (m, k) => (Object.prototype.hasOwnProperty.call(p, k) ? String(p[k]) : m));
  }
  function T(s, p) {
    if (s === null || s === undefined) return s;
    let r = s;
    if (window.LANG === 'en') {
      const d = window.TRADUCTIONS;
      if (d && Object.prototype.hasOwnProperty.call(d, s)) r = d[s];
      else if (/[A-Za-zÀ-ÿ]{2,}/.test(String(s)) && manquants.indexOf(s) < 0) manquants.push(s);
    }
    return gabarit(r, p);
  }
  T.manquants = () => manquants.slice();
  // fragment HTML : chaque texte entre deux balises passe par T (espaces de bord conservés)
  function T_html(h) {
    if (!h || window.LANG !== 'en') return h;
    return String(h).split(/(<[^>]+>)/).map(part => {
      if (!part || part[0] === '<') return part;
      return part.replace(/^(\s*)([\s\S]*?)(\s*)$/, (m, a, b, c) => (b ? a + T(b) + c : part));
    }).join('');
  }
  window.T = T;
  window.T_html = T_html;
  // aide au contrôle : ?t_debug=1 -> les clés sans traduction sont écrites dans la page (élément caché)
  if (window.LANG === 'en' && /[?&]t_debug/.test(location.search)) {
    const ecrire = () => {
      let pre = document.getElementById('t-manquants');
      if (!pre) { pre = document.createElement('pre'); pre.id = 't-manquants'; pre.hidden = true; document.body.appendChild(pre); }
      pre.textContent = manquants.join('\n');
    };
    window.addEventListener('load', () => { ecrire(); setInterval(ecrire, 1000); });
  }
})();
