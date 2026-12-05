/* Visionneuse CAO : modèles glTF exportés de FreeCAD (cao/outils/), orbite, zoom, vue éclatée, sélection d'une pièce,
   et animation d'articulations (cardan de la fusée ; bras et tête du pendule rejoués depuis un journal réel). */
(function () {
  'use strict';
  const C = window.COMMUN, T = (s, p) => window.T(s, p);

  // HDRI de studio (Poly Haven « Studio Small 09 », CC0) : vendor/env-studio.hdr.js (base64, chargeable en file://)
  let hdrPret = null;
  function chargerHDR(pm) {
    if (!hdrPret) hdrPret = C.script('vendor/env-studio.hdr.js').then(() => {
      const bin = atob(window.HDR.studio), buf = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) buf[i] = bin.charCodeAt(i);
      const L = new THREE.HDRLoader(), td = L.parse(buf.buffer), t = new THREE.DataTexture();
      L._applyTexData(t, td);
      t.mapping = THREE.EquirectangularReflectionMapping;
      return pm.fromEquirectangular(t).texture;
    });
    return hdrPret;
  }
  // matière physique d'une pièce, d'après son groupe, son nom et sa couleur (manifeste cao/glb/modeles.json)
  function matiereReelle(p, base) {
    const nom = (p.nom || '').toLowerCase(), g = (p.groupe || '').toLowerCase();
    const col = base.color ? base.color.clone() : new THREE.Color(0x888888);
    const P = o => new THREE.MeshPhysicalMaterial(Object.assign({ color: col, map: base.map || null, vertexColors: !!base.vertexColors }, o));
    if (/laiton/.test(nom)) return P({ color: new THREE.Color(0xC99A3E), metalness: 1, roughness: 0.3 });
    if (/roulement|tige|biellette|axe /.test(nom)) return P({ color: new THREE.Color(0xC9CDD3), metalness: 1, roughness: 0.26 });
    if (/palonnier/.test(nom)) return P({ color: new THREE.Color(0xB9C0CB), metalness: 1, roughness: 0.36 });
    if (g === 'visserie') return P({ metalness: 0.55, roughness: 0.34 });                       // vert fluo de convention, anodisé
    if (/moteur/.test(nom) && g === 'propulsion') return P({ metalness: 0.75, roughness: 0.36 });
    if (/hélice|helice/.test(nom)) return P({ roughness: 0.4, clearcoat: 0.3, clearcoatRoughness: 0.3 });
    if (/batterie|lipo/.test(g + nom)) return P({ roughness: 0.3, clearcoat: 0.7, clearcoatRoughness: 0.2 });
    if (/adhésif|adhesif|mousse/.test(nom)) return P({ roughness: 0.95 });
    if (g === 'câblage' || g === 'cablage' || /câble|cable/.test(nom)) return P({ roughness: 0.55, sheen: 0.3, sheenRoughness: 0.5 });
    if (g === 'électronique' || g === 'electronique') return P({ roughness: 0.5, metalness: 0.05, clearcoat: 0.35, clearcoatRoughness: 0.45 });
    if (/rotule/.test(nom)) return P({ roughness: 0.32, metalness: 0.3 });
    if (/imprim|coque|structure/.test(g) || /pla|imprim/.test(nom))                               // PLA mat légèrement satiné
      return P({ roughness: 0.6, metalness: 0, sheen: 0.22, sheenRoughness: 0.5, sheenColor: col.clone().lerp(new THREE.Color(1, 1, 1), 0.3), clearcoat: 0.06, clearcoatRoughness: 0.6 });
    return P({ roughness: 0.5, metalness: base.metalness || 0 });
  }

  class VisionneuseCAO {
    constructor(conteneur, o) {
      this.el = conteneur; this.o = o;
      this.canvas = conteneur.querySelector('canvas');
      this.renderer = new THREE.WebGLRenderer({ canvas: this.canvas, antialias: true, alpha: true });
      this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
      this.renderer.toneMappingExposure = 0.82;
      this.renderer.outputColorSpace = THREE.SRGBColorSpace;
      const sc = this.scene = new THREE.Scene();
      this.pm = new THREE.PMREMGenerator(this.renderer);
      this.envBase = this.pm.fromScene(new THREE.RoomEnvironment(), 0.04).texture;
      sc.environment = this.envBase;
      sc.environmentIntensity = 0.55;
      this.lum = { hemi: new THREE.HemisphereLight(0xffffff, 0x6a7080, 0.55), cle: new THREE.DirectionalLight(0xfff4e8, 2.2), fond: new THREE.DirectionalLight(0xc8d4ff, 0.5) };
      this.lum.cle.position.set(3, 5, 4); this.lum.fond.position.set(-4, 2, -3);
      sc.add(this.lum.hemi, this.lum.cle, this.lum.cle.target, this.lum.fond);
      this.pr = Math.min(window.devicePixelRatio || 1, 2);
      this.camera = new THREE.PerspectiveCamera(32, 1, 0.005, 100);
      this.controles = new THREE.OrbitControls(this.camera, this.canvas);
      this.controles.enableDamping = true; this.controles.dampingFactor = 0.1;
      this.controles.addEventListener('change', () => this.demander());
      this.ray = new THREE.Raycaster();
      this.anims = [];
      this.visible = true;
      new ResizeObserver(() => { this.redim(); this.demander(); }).observe(this.canvas);
      C.suivreVisibilite(this.canvas, v => { this.visible = v; if (v) this.demander(); });
      this.redim();
      this._clic();
    }
    redim() {
      const w = this.canvas.clientWidth || 300, h = this.canvas.clientHeight || 200;
      this.renderer.setSize(w, h, false); this.camera.aspect = w / h; this.camera.updateProjectionMatrix();
      if (this.composer) { this.composer.setSize(w, h); if (this.gtao) this.gtao.setSize(w * this.renderer.getPixelRatio(), h * this.renderer.getPixelRatio()); }
    }
    async charger(nom, manifeste) {
      const g = await C.chargerGLB(nom);
      this.racine = g.scene; this.scene.add(this.racine);
      this.man = manifeste || {};
      // pièces : manifeste (noms lisibles, groupes, éclaté) ou, à défaut, enfants directs
      const pieces = [];
      const parNom = {};
      this.racine.traverse(o => { if (o.name) parNom[o.name] = parNom[o.name] || o; });
      const centre = new THREE.Box3().setFromObject(this.racine).getCenter(new THREE.Vector3());
      (this.man.pieces || []).forEach(p => {
        const n = parNom[p.nom_noeud];
        if (n) pieces.push({ noeud: n, nom: p.nom_lisible_fr || p.nom_noeud, groupe: p.groupe || '', couleur: p.couleur, inst: p.instances || p.nombre_instances || 1, ecl: p.eclate || p.vecteur_eclate });
      });
      if (!pieces.length) {
        let base = this.racine; while (base.children.length === 1) base = base.children[0];
        base.children.forEach(n => pieces.push({ noeud: n, nom: n.name || T('pièce'), groupe: '' }));
      }
      pieces.forEach(p => {
        p.base = p.noeud.position.clone();
        let dir, dist;
        if (p.ecl && p.ecl.direction) { dir = new THREE.Vector3().fromArray(p.ecl.direction).normalize(); dist = p.ecl.distance_m !== undefined ? p.ecl.distance_m : (p.ecl.distance || 0.05); }
        else {
          const c = new THREE.Box3().setFromObject(p.noeud).getCenter(new THREE.Vector3()).sub(centre);
          dir = c.lengthSq() > 1e-8 ? c.normalize() : new THREE.Vector3(0, 1, 0); dist = 0.06;
        }
        // direction exprimée dans le repère du parent
        if (p.noeud.parent) { const q = p.noeud.parent.getWorldQuaternion(new THREE.Quaternion()).invert(); dir.applyQuaternion(q); }
        p.dir = dir; p.dist = dist;
        p.mats = [];
        p.noeud.traverse(o => { if (o.isMesh) { o.material = o.material.clone(); p.mats.push(o.material); o.userData.piece = p; } });
      });
      this.pieces = pieces;
      this.cadrer();
      this.liste();
      this.demander();
      return this;
    }
    cadrer() {
      const b = new THREE.Box3().setFromObject(this.racine), c = b.getCenter(new THREE.Vector3()), s = b.getSize(new THREE.Vector3());
      const r = s.length() / 2, dist = r / Math.sin(this.camera.fov * Math.PI / 360) * (this.camera.aspect < 1 ? 1.2 : 0.8);
      const dir = new THREE.Vector3().fromArray(this.o.vue || [1, 0.55, 1.1]).normalize();
      this.camera.position.copy(c).addScaledVector(dir, dist);
      this.camera.near = dist / 100; this.camera.far = dist * 20; this.camera.updateProjectionMatrix();
      this.controles.target.copy(c); this.controles.minDistance = r * 0.3; this.controles.maxDistance = dist * 4;
      this.controles.update(); this.demander();
    }
    eclater(k) {
      this.k = k;
      this.pieces.forEach(p => p.noeud.position.copy(p.base).addScaledVector(p.dir, p.dist * k * (this.o.facteurEclate || 1)));
      this.demander();
    }
    selectionner(p) {
      if (this.sel) this.sel.mats.forEach(m => { if (m.emissive) m.emissive.setHex(0x000000); });
      this.sel = p;
      if (p) p.mats.forEach(m => { if (m.emissive) { m.emissive.setHex(0x2156F2); m.emissiveIntensity = 0.55; } });
      if (this.o.info) this.o.info.textContent = p ? T(p.nom) + (p.inst > 1 ? ' (× ' + p.inst + ')' : '') + (p.groupe ? ', ' + T(p.groupe) : '') : this.o.texteInfo;
      C.$$('button', this.o.liste).forEach(b => b.setAttribute('aria-pressed', String(!!p && b._piece === p)));
      this.demander();
    }
    liste() {
      const L = this.o.liste; if (!L) return;
      L.innerHTML = '';
      const groupes = {};
      this.pieces.forEach(p => (groupes[p.groupe || 'pièces'] = groupes[p.groupe || 'pièces'] || []).push(p));
      Object.keys(groupes).forEach(g => {
        const tg = T(g);   // noms de pièces et de groupes : français dans le manifeste, traduits à l'affichage (les matières se reconnaissent sur le français)
        L.appendChild(C.el('h4', { texte: tg.charAt(0).toUpperCase() + tg.slice(1) }));
        groupes[g].forEach(p => {
          let col = p.couleur;
          if (Array.isArray(col)) col = '#' + new THREE.Color(col[0], col[1], col[2]).getHexString();
          if (!col && p.mats[0] && p.mats[0].color) col = '#' + p.mats[0].color.getHexString();
          const b = C.el('button', { type: 'button', 'aria-pressed': 'false' }, [C.el('i', { style: 'background:' + (col || '#ccc') }), T(p.nom)]);
          if (p.inst > 1) b.appendChild(C.el('small', { texte: '× ' + p.inst }));
          b._piece = p;
          b.addEventListener('click', () => this.selectionner(this.sel === p ? null : p));
          L.appendChild(b);
        });
      });
    }
    _clic() {
      let x0, y0;
      this.canvas.addEventListener('pointerdown', e => { x0 = e.clientX; y0 = e.clientY; });
      this.canvas.addEventListener('pointerup', e => {
        if (Math.hypot(e.clientX - x0, e.clientY - y0) > 5 || !this.pieces) return;
        const r = this.canvas.getBoundingClientRect();
        this.ray.setFromCamera(new THREE.Vector2((e.clientX - r.left) / r.width * 2 - 1, -(e.clientY - r.top) / r.height * 2 + 1), this.camera);
        const hit = this.ray.intersectObject(this.racine, true).find(h => h.object.userData.piece);
        this.selectionner(hit ? hit.object.userData.piece : null);
      });
    }
    // animation : fn(t) appelée à chaque image tant qu'elle renvoie true
    animer(fn) { this.anim = fn; this._ta = performance.now(); this.demander(); }
    demander() { if (!this._raf) this._raf = requestAnimationFrame(() => { this._raf = null; this.image(); }); }
    image() {
      if (!this.visible) return;
      let encore = this.controles.update();
      if (this.anim) { const r = this.anim((performance.now() - this._ta) / 1000); if (r) encore = true; else this.anim = null; }
      if (this.composer) this.composer.render(); else this.renderer.render(this.scene, this.camera);
      if (this.mesure) { this.mesure(performance.now()); encore = true; }
      if (encore || this._amort-- > 0) this.demander();
    }

    // ================================================================ rendu réaliste (optionnel)
    // Matières physiques (MeshPhysicalMaterial), éclairage par l'HDRI « Studio Small 09 » (Poly Haven, CC0, vendor/),
    // ombres douces, occlusion ambiante GTAO. Mesure du nombre d'images par seconde : sous 45 i/s, on retire l'occlusion,
    // puis on revient au rendu de base. ?realiste=force dans l'adresse : pas de repli (captures).
    async realiste(on, rapport) {
      const ips_ = x => { const n = Math.max(1, Math.round(x)); return n > 1 ? T('{n} images par seconde', { n }) : T('1 image par seconde'); };
      rapport = rapport || (() => {});
      if (!this.pieces) return false;
      if (!on) { this._realisteOff(); rapport(''); return false; }
      rapport(T('Préparation du rendu réaliste…'));
      const env = await chargerHDR(this.pm);
      this._realisteOn(env, true);
      if (/[?&]realiste=force/.test(location.search)) { rapport(T('Rendu réaliste (repli désactivé pour la capture)')); return true; }
      let ips = await this._mesurer();
      if (ips >= 45) { rapport(T('Rendu réaliste : {ips}', { ips: ips_(ips) })); return true; }
      this._sansAO();
      const ips2 = await this._mesurer();
      if (ips2 >= 45) { rapport(T('Rendu réaliste allégé, sans occlusion ambiante : {ips} ({avec} avec)', { ips: ips_(ips2), avec: Math.round(ips) })); return true; }
      this._realisteOff();
      const que = Math.round(ips2) <= 1 ? T('qu\'une image par seconde') : T('que {n} images par seconde', { n: Math.max(1, Math.round(ips2)) });
      rapport(T('Rendu réaliste désactivé : cet appareil n\'en affiche {que}, sous le seuil de 45 ; rendu de base conservé.', { que }));
      return false;
    }
    // images par seconde, mesurées sur ≈ 0,8 s après deux images de chauffe (compilation des shaders) ; une image de plus
    // de 250 ms conclut tout de suite (appareil très lent, ou rendu logiciel)
    _mesurer() {
      return new Promise(ok => {
        const t = [];
        this.mesure = now => {
          t.push(now);
          const n = t.length;
          if (n >= 4 && now - t[n - 2] > 250) { this.mesure = null; ok(1000 / (now - t[n - 2])); return; }
          if (n > 3 && now - t[2] > 800) { this.mesure = null; ok((n - 3) / ((now - t[2]) / 1000)); }
        };
        this.demander();
      });
    }
    _realisteOn(env, ao) {
      const sc = this.scene, R = this.renderer;
      this.reel = true;
      const cache = new Map();
      this.pieces.forEach(p => {
        p.mats = [];
        p.noeud.traverse(o => {
          if (!o.isMesh) return;
          o.userData.matBase = o.userData.matBase || o.material;
          let m = cache.get(o.userData.matBase);
          if (!m) { m = matiereReelle(p, o.userData.matBase); cache.set(o.userData.matBase, m); }
          o.material = m; o.castShadow = true; o.receiveShadow = true;
          if (!p.mats.includes(m)) p.mats.push(m);
        });
      });
      sc.environment = env; sc.environmentIntensity = 0.5;
      this.lum.hemi.intensity = 0.1; this.lum.fond.intensity = 0.3; this.lum.cle.intensity = 1.9;
      const b = new THREE.Box3().setFromObject(this.racine), c = b.getCenter(new THREE.Vector3()), r = b.getSize(new THREE.Vector3()).length() / 2;
      R.shadowMap.enabled = true; R.shadowMap.type = THREE.PCFShadowMap;
      const L = this.lum.cle;
      L.castShadow = true; L.shadow.mapSize.set(2048, 2048); L.shadow.radius = 4; L.shadow.blurSamples = 12;
      L.position.copy(c).add(new THREE.Vector3(0.55, 1.0, 0.7).normalize().multiplyScalar(r * 3));
      L.target.position.copy(c);
      Object.assign(L.shadow.camera, { left: -r * 1.4, right: r * 1.4, top: r * 1.4, bottom: -r * 1.4, near: r * 0.5, far: r * 6 });
      L.shadow.camera.updateProjectionMatrix(); L.shadow.bias = -0.0004; L.shadow.normalBias = r * 0.004;
      if (!this.sol) {
        this.sol = new THREE.Mesh(new THREE.PlaneGeometry(r * 10, r * 10).rotateX(-Math.PI / 2), new THREE.ShadowMaterial({ opacity: 0.2 }));
        this.sol.receiveShadow = true;
      }
      this.sol.position.set(c.x, b.min.y - r * 0.004, c.z); sc.add(this.sol);
      this.sol.userData.sansAO = true;                 // hors de l'occlusion ambiante (sinon son bord lointain se dessine)
      R.setPixelRatio(Math.min(this.pr, 1.5));
      const w = this.canvas.clientWidth || 300, h = this.canvas.clientHeight || 200, pr = R.getPixelRatio();
      this.composer = new THREE.EffectComposer(R, new THREE.WebGLRenderTarget(w * pr, h * pr, { type: THREE.HalfFloatType, samples: 4 }));
      this.composer.setPixelRatio(pr); this.composer.setSize(w, h);
      this.composer.addPass(new THREE.RenderPass(sc, this.camera));
      if (ao) {
        this.gtao = new THREE.GTAOPass(sc, this.camera, w * pr, h * pr);
        const ov = this.gtao._overrideVisibility.bind(this.gtao), gt = this.gtao;
        gt._overrideVisibility = function () { ov(); sc.traverse(o => { if (o.userData.sansAO && o.visible) { o.visible = false; gt._visibilityCache.push(o); } }); };
        this.gtao.output = THREE.GTAOPass.OUTPUT.Default; this.gtao.blendIntensity = 0.9;
        this.gtao.updateGtaoMaterial({ radius: r * 0.06, distanceExponent: 1.4, thickness: r * 0.02, scale: 1.1, samples: 16 });
        this.gtao.updatePdMaterial({ lumaPhi: 10, depthPhi: 2, normalPhi: 3, radius: 5, rings: 2, samples: 16 });
        this.composer.addPass(this.gtao);
      }
      this.composer.addPass(new THREE.OutputPass());
      if (this.sel) this.selectionner(this.sel);
      this.demander();
    }
    _sansAO() {
      if (!this.gtao || !this.composer) return;
      this.composer.removePass(this.gtao); this.gtao.dispose(); this.gtao = null; this.demander();
    }
    _realisteOff() {
      if (!this.reel) return;
      this.reel = false;
      const sc = this.scene, R = this.renderer;
      if (this.gtao) { this.gtao.dispose(); this.gtao = null; }
      if (this.composer) { this.composer.dispose(); this.composer = null; }
      this.pieces.forEach(p => {
        p.mats = [];
        p.noeud.traverse(o => { if (o.isMesh && o.userData.matBase) { o.material = o.userData.matBase; o.castShadow = o.receiveShadow = false; if (!p.mats.includes(o.material)) p.mats.push(o.material); } });
      });
      sc.environment = this.envBase; sc.environmentIntensity = 0.55;
      this.lum.hemi.intensity = 0.55; this.lum.fond.intensity = 0.5; this.lum.cle.intensity = 2.2; this.lum.cle.castShadow = false;
      this.lum.cle.position.set(3, 5, 4); this.lum.cle.target.position.set(0, 0, 0);
      R.shadowMap.enabled = false;
      if (this.sol) sc.remove(this.sol);
      R.setPixelRatio(this.pr);
      this.redim();
      if (this.sel) this.selectionner(this.sel);
      this.demander();
    }
    noeud(nom) { let r = null; if (nom) this.racine.traverse(o => { if (!r && o.name === nom) r = o; }); return r; }
  }
  window.VisionneuseCAO = VisionneuseCAO;
})();
