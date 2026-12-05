/* Reconstitution 3D d'atterrissages à partir des traces du simulateur (experiences/site_traces.py).
   Repère du simulateur : z vers le haut, origine = cible ; three.js : y vers le haut. (x, y, z)_sim -> (x, z, −y).
   La position enregistrée est celle du CdG ; le modèle CAO a pour origine le pivot du cardan (CdG 0,1415 m au-dessus). */
(function () {
  'use strict';
  const C = window.COMMUN, T = (s, p) => window.T(s, p);
  const CDG = 0.1415;          // params/fusee_params.json : cdg_au_dessus_du_cardan (m)
  const PIEDS = 0.106;         // pied_z : pieds 0,106 m sous le pivot
  const R_HELICE = 0.0647, Z_HELICE = 0.0496;
  const NUIT = 0x1C2541;
  const ID = new THREE.Quaternion(), AX = new THREE.Vector3(1, 0, 0), AZ = new THREE.Vector3(0, 0, 1);

  function ciel(scene) {
    const g = new THREE.SphereGeometry(400, 32, 16);
    const m = new THREE.ShaderMaterial({
      side: THREE.BackSide, depthWrite: false, fog: false,
      uniforms: { haut: { value: new THREE.Color(0x141b33) }, milieu: { value: new THREE.Color(0x5b6386) }, bas: { value: new THREE.Color(0x5b6386) },
        lueur: { value: 0.22 }, teinte: { value: new THREE.Color(0.95, 0.62, 0.45) } },
      vertexShader: 'varying vec3 vP; void main(){ vP = normalize(position); gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.0); }',
      fragmentShader: 'uniform vec3 haut; uniform vec3 milieu; uniform vec3 bas; uniform float lueur; uniform vec3 teinte; varying vec3 vP;' +
        'void main(){ float h = vP.y; vec3 c = h > 0.0 ? mix(milieu, haut, pow(clamp(h*1.8,0.0,1.0),0.55)) : mix(milieu, bas, clamp(-h*6.0,0.0,1.0));' +
        ' c += teinte * exp(-pow((h-0.02)*9.0, 2.0)) * lueur; gl_FragColor = vec4(c,1.0); }'
    });
    const s = new THREE.Mesh(g, m);
    s.renderOrder = -10;
    scene.add(s);
    return m;
  }

  function texturePiste() {
    const n = 1024, cv = document.createElement('canvas');
    cv.width = cv.height = n;
    const x = cv.getContext('2d');
    x.fillStyle = '#7d8193'; x.fillRect(0, 0, n, n);
    // grain du béton
    const img = x.getImageData(0, 0, n, n), d = img.data;
    let s = 1234567;
    for (let i = 0; i < d.length; i += 4) { s = (s * 16807) % 2147483647; const r = (s / 2147483647 - 0.5) * 18; d[i] += r; d[i + 1] += r; d[i + 2] += r; }
    x.putImageData(img, 0, 0);
    // dalles de 2 m (texture = 16 m de côté)
    x.strokeStyle = 'rgba(40,44,62,.35)'; x.lineWidth = 2;
    for (let k = 0; k <= 8; k++) { const p = k * n / 8; x.beginPath(); x.moveTo(p, 0); x.lineTo(p, n); x.stroke(); x.beginPath(); x.moveTo(0, p); x.lineTo(n, p); x.stroke(); }
    const t = new THREE.CanvasTexture(cv);
    t.wrapS = t.wrapT = THREE.RepeatWrapping;
    t.colorSpace = THREE.SRGBColorSpace;
    t.anisotropy = 4;
    return t;
  }

  function textureOmbre() {
    const n = 128, cv = document.createElement('canvas');
    cv.width = cv.height = n;
    const x = cv.getContext('2d'), g = x.createRadialGradient(n / 2, n / 2, 0, n / 2, n / 2, n / 2);
    g.addColorStop(0, 'rgba(10,12,25,.75)'); g.addColorStop(.5, 'rgba(10,12,25,.35)'); g.addColorStop(1, 'rgba(10,12,25,0)');
    x.fillStyle = g; x.fillRect(0, 0, n, n);
    return new THREE.CanvasTexture(cv);
  }

  function sol(scene) {
    const tex = texturePiste();
    tex.repeat.set(500 / 16, 500 / 16);
    const m = new THREE.MeshStandardMaterial({ map: tex, color: 0x6c7288, roughness: 0.92, metalness: 0 });
    const g = new THREE.PlaneGeometry(500, 500);
    g.rotateX(-Math.PI / 2);
    const p = new THREE.Mesh(g, m);
    scene.add(p);
    // cible : cercle de 0,5 m (exigence de précision) et croix
    const vis = new THREE.Color(0x59D93B);
    const anneau = new THREE.Mesh(new THREE.RingGeometry(0.47, 0.53, 96), new THREE.MeshBasicMaterial({ color: vis, transparent: true, opacity: 0.95, depthWrite: false }));
    anneau.rotation.x = -Math.PI / 2; anneau.position.y = 0.004; scene.add(anneau);
    const disque = new THREE.Mesh(new THREE.CircleGeometry(0.47, 96), new THREE.MeshBasicMaterial({ color: vis, transparent: true, opacity: 0.12, depthWrite: false }));
    disque.rotation.x = -Math.PI / 2; disque.position.y = 0.003; scene.add(disque);
    const croix = new THREE.Group();
    for (const r of [0, Math.PI / 2]) {
      const b = new THREE.Mesh(new THREE.PlaneGeometry(1.5, 0.025), new THREE.MeshBasicMaterial({ color: 0xF3F5F8, transparent: true, opacity: 0.55, depthWrite: false }));
      b.rotation.x = -Math.PI / 2; b.rotation.z = r; croix.add(b);
    }
    croix.position.y = 0.005; scene.add(croix);
    p.userData.croix = croix.children.map(b => b.material);
    return p;
  }

  // ---------------------------------------------------------------- jet d'air sous les hélices (stylisé, intensité = poussée)
  function materiauJet(couleur) {
    return new THREE.ShaderMaterial({
      transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide,
      uniforms: { temps: { value: 0 }, force: { value: 0.5 }, couleur: { value: new THREE.Color(couleur) } },
      vertexShader: 'varying vec2 vU; void main(){ vU = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.0); }',
      fragmentShader: 'uniform float temps; uniform float force; uniform vec3 couleur; varying vec2 vU;' +
        'void main(){ float v = 1.0 - vU.y; float bande = 0.55 + 0.45*sin(v*26.0 - temps*22.0 + vU.x*6.2832*3.0);' +
        ' float a = pow(1.0 - v, 1.6) * smoothstep(0.0, 0.08, v) * bande * force; gl_FragColor = vec4(couleur * a, a); }'
    });
  }
  function jet(couleur) {
    const g = new THREE.CylinderGeometry(R_HELICE * 1.05, R_HELICE * 2.6, 1, 32, 1, true);
    g.translate(0, -0.5, 0);
    const m = new THREE.Mesh(g, materiauJet(couleur));
    m.renderOrder = 5;
    m.frustumCulled = false;
    return m;
  }

  // ---------------------------------------------------------------- marque d'issue au sol : anneau (posé) ou croix (raté)
  function marqueIssue(ok, couleur) {
    const g = new THREE.Group(), mat = new THREE.MeshBasicMaterial({ color: new THREE.Color(couleur), transparent: true, opacity: 0.95, depthWrite: false, side: THREE.DoubleSide });
    if (ok) {
      const r = new THREE.Mesh(new THREE.RingGeometry(0.16, 0.23, 48), mat); r.rotation.x = -Math.PI / 2; g.add(r);
    } else {
      for (const a of [Math.PI / 4, -Math.PI / 4]) {
        const b = new THREE.Mesh(new THREE.PlaneGeometry(0.62, 0.08), mat); b.rotation.x = -Math.PI / 2; b.rotation.z = a; g.add(b);
      }
    }
    g.renderOrder = 3;
    return g;
  }

  // ---------------------------------------------------------------- modèle de la fusée
  // structure attendue du GLB « fusee_hero » : fusee > cardan_mobile (ou cardan_x > cardan_y) > helice_haut, helice_bas
  function trouver(racine, noms) {
    for (const n of noms) { const o = racine.getObjectByName(n); if (o) return o; }
    return null;
  }
  function modeleProcedural() {
    const bleu = new THREE.MeshStandardMaterial({ color: 0x2f6bff, roughness: 0.55 });
    const gris = new THREE.MeshStandardMaterial({ color: 0x3a3f4c, roughness: 0.6, metalness: 0.3 });
    const blanc = new THREE.MeshStandardMaterial({ color: 0xe8ebf0, roughness: 0.6 });
    const racine = new THREE.Group();
    const corps = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.0826, 0.5, 40), bleu); corps.position.y = 0.33; racine.add(corps);
    const nez = new THREE.Mesh(new THREE.ConeGeometry(0.06, 0.16, 40), blanc); nez.position.y = 0.66; racine.add(nez);
    for (let k = 0; k < 3; k++) {
      const a = k * 2 * Math.PI / 3, pied = new THREE.Mesh(new THREE.CylinderGeometry(0.006, 0.006, 0.26, 8), gris);
      pied.position.set(0.11 * Math.cos(a), -0.02, -0.11 * Math.sin(a)); pied.rotation.z = 0.5 * Math.cos(a); pied.rotation.x = 0.5 * Math.sin(a); racine.add(pied);
    }
    const cx = new THREE.Group(), cy = new THREE.Group(); racine.add(cx); cx.add(cy);
    const bloc = new THREE.Mesh(new THREE.CylinderGeometry(0.02, 0.02, 0.12, 20), gris); cy.add(bloc);
    const helices = [];
    for (const z of [Z_HELICE, -Z_HELICE]) {
      const h = new THREE.Group(); h.position.y = z;
      for (let k = 0; k < 3; k++) { const pale = new THREE.Mesh(new THREE.BoxGeometry(R_HELICE, 0.004, 0.014), blanc); pale.position.x = R_HELICE / 2; const p = new THREE.Group(); p.rotation.y = k * 2 * Math.PI / 3; p.add(pale); h.add(p); }
      cy.add(h); helices.push(h);
    }
    return { racine, cardanX: cx, cardanY: cy, helices, procedural: true };
  }
  function preparerGLB(g) {
    const racine = g.scene;
    const cx = trouver(racine, ['cardan_x', 'cardan_mobile']);
    const cy = trouver(racine, ['cardan_y']) || cx;
    const helices = ['helice_haut', 'helice_bas'].map(n => trouver(racine, [n])).filter(Boolean);
    [cx, cy].forEach(n => { if (n) n.userData.q0 = n.quaternion.clone(); });
    return { racine, cardanX: cx || new THREE.Group(), cardanY: cy || new THREE.Group(), helices, procedural: false };
  }
  // clone (fantôme : matériau translucide de la couleur de la méthode)
  function cloner(base, fantome, couleur) {
    const racine = base.racine.clone(true);
    const nomX = base.cardanX.name, nomY = base.cardanY.name;
    const m = { racine, cardanX: nomX ? racine.getObjectByName(nomX) : null, cardanY: nomY ? racine.getObjectByName(nomY) : null, helices: [] };
    if (base.procedural) { // clone sans noms : refaire la correspondance par position dans l'arbre
      m.cardanX = racine.children[racine.children.length - 1]; m.cardanY = m.cardanX.children[0];
      m.helices = m.cardanY.children.slice(1);
    } else {
      m.helices = base.helices.map(h => racine.getObjectByName(h.name)).filter(Boolean);
    }
    m.cardanX = m.cardanX || new THREE.Group(); m.cardanY = m.cardanY || m.cardanX;
    [m.cardanX, m.cardanY].forEach(n => { n.userData.q0 = n.quaternion.clone(); });
    m.mats = [];
    if (fantome) {
      const mat = new THREE.MeshStandardMaterial({ color: couleur, transparent: true, opacity: 0.34, roughness: 0.4, metalness: 0, depthWrite: false, emissive: couleur, emissiveIntensity: 0.25 });
      mat.userData.o0 = 0.34;
      racine.traverse(o => { if (o.isMesh) o.material = mat; });
      m.mats.push(mat);
    } else {   // vol principal : matériaux réels, clonés (une copie par matériau d'origine) pour pouvoir l'estomper
      const cache = new Map();
      racine.traverse(o => {
        if (!o.isMesh) return;
        let c = cache.get(o.material);
        if (!c) { c = o.material.clone(); c.transparent = true; c.userData.o0 = 1; cache.set(o.material, c); m.mats.push(c); }
        o.material = c;
      });
    }
    return m;
  }

  // ---------------------------------------------------------------- la scène
  class SceneVol {
    constructor(canvas, opts) {
      this.canvas = canvas;
      this.o = Object.assign({ hud: null, verdict: null, boucle: true, suivre: true, auto: true, proche: 3.4 }, opts || {});
      this.vols = [];
      this.t = 0; this.vitesse = 1; this.lecture = false; this.fini = false;
      this.visible = true; this.manuel = false; this._attente = 0;
      this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
      this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.75));
      this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
      this.renderer.toneMappingExposure = 1.05;
      this.renderer.outputColorSpace = THREE.SRGBColorSpace;
      const sc = this.scene = new THREE.Scene();
      sc.fog = new THREE.Fog(0x5b6386, 22, 150);
      this.matCiel = ciel(sc);
      this.sol = sol(sc);
      const pm = new THREE.PMREMGenerator(this.renderer);
      sc.environment = pm.fromScene(new THREE.RoomEnvironment(), 0.04).texture;
      sc.environmentIntensity = 0.55;
      this.hemi = new THREE.HemisphereLight(0xb9c6ff, 0x3a3340, 0.9); sc.add(this.hemi);
      const soleil = this.soleil = new THREE.DirectionalLight(0xffd2b0, 1.6);
      soleil.position.set(-12, 9, 6); sc.add(soleil);
      this.camera = new THREE.PerspectiveCamera(this.o.fov || 40, 1, 0.05, 600);
      this.camera.position.set(9, 4, 12);
      this.controles = new THREE.OrbitControls(this.camera, canvas);
      this.controles.enableDamping = true; this.controles.dampingFactor = 0.08;
      this.controles.maxPolarAngle = Math.PI * 0.495; this.controles.minDistance = 1.2; this.controles.maxDistance = 60;
      this.controles.addEventListener('start', () => { this.manuel = true; this.demander(); });
      this.controles.addEventListener('change', () => this.demander());
      this.ombreTex = textureOmbre();
      this.vent = this._vent();
      this.horloge = { t: performance.now(), getDelta() { const n = performance.now(), d = (n - this.t) / 1000; this.t = n; return d; } };
      this._etat = {};
      this._q = new THREE.Quaternion(); this._qa = new THREE.Quaternion(); this._v = new THREE.Vector3();
      this.redimensionner();
      this._ro = new ResizeObserver(() => { this.redimensionner(); this.demander(); });
      this._ro.observe(canvas);
      C.suivreVisibilite(canvas, v => { this.visible = v; if (v) this.demander(); });
      document.addEventListener('visibilitychange', () => { if (!document.hidden) this.demander(); });
      // calque HTML des étiquettes qui suivent chaque fusée (au-dessus du canvas, mêmes dimensions)
      this.calque = document.createElement('div');
      this.calque.className = 'calque3d';
      canvas.parentElement.appendChild(this.calque);
      this.focus = null;
      this.theme();
      C.surTheme(() => this.theme());
      this._toucherFusee();
      this.pret = (C.I && C.I.modeles_fichiers && C.I.modeles_fichiers.fusee_hero ? C.chargerGLB('fusee_hero') : Promise.reject(new Error('sans modèle'))).then(preparerGLB).catch(() => modeleProcedural()).then(m => { this.base = m; return m; });
    }
    // thème : clair = ciel du soir (l'identité du héros) ; sombre = nuit d'essai (ciel plus profond, sol éteint, lune froide)
    theme() {
      const n = C.sombre(), u = this.matCiel.uniforms;
      u.haut.value.setHex(n ? 0x141C3C : 0x141b33); u.milieu.value.setHex(n ? 0x232B4A : 0x5b6386); u.bas.value.setHex(n ? 0x232B4A : 0x5b6386);
      u.lueur.value = n ? 0.07 : 0.22; u.teinte.value.setRGB(n ? 0.55 : 0.95, n ? 0.62 : 0.62, n ? 0.95 : 0.45);
      this.scene.fog.color.setHex(n ? 0x232B4A : 0x5b6386);
      this.sol.material.color.setHex(n ? 0x3E445C : 0x6c7288);
      this.sol.userData.croix.forEach(m => { m.opacity = n ? 0.4 : 0.55; });
      this.hemi.color.setHex(n ? 0x8C9CE0 : 0xb9c6ff); this.hemi.groundColor.setHex(n ? 0x1E1C2A : 0x3a3340); this.hemi.intensity = n ? 0.6 : 0.9;
      this.soleil.color.setHex(n ? 0xC9D6FF : 0xffd2b0); this.soleil.intensity = n ? 1.05 : 1.6;
      this.scene.environmentIntensity = n ? 0.42 : 0.55;
      this.demander();
    }
    // cliquer (ou toucher) une fusée = la suivre ; le pointeur devient une main près d'une fusée
    _toucherFusee() {
      const cv = this.canvas, p = new THREE.Vector3();
      const proche = ev => {
        const r = cv.getBoundingClientRect(), x = ev.clientX - r.left, y = ev.clientY - r.top;
        let best = null;
        for (const v of this.vols) {
          for (const hb of [0.1, 0.35, 0.6]) {
            p.set(0, hb, 0).applyQuaternion(v.groupe.quaternion).add(v.groupe.position).project(this.camera);
            if (p.z > 1) continue;
            const d = Math.hypot((p.x + 1) / 2 * r.width - x, (1 - p.y) / 2 * r.height - y);
            if (d < 34 && (!best || d < best.d)) best = { d, v };
          }
        }
        return best && best.v;
      };
      let bas = null;
      cv.addEventListener('pointerdown', ev => { bas = { x: ev.clientX, y: ev.clientY, t: performance.now() }; });
      cv.addEventListener('pointerup', ev => {
        if (!bas) return;
        const ok = Math.hypot(ev.clientX - bas.x, ev.clientY - bas.y) < 6 && performance.now() - bas.t < 600;
        bas = null;
        const v = ok && proche(ev);
        if (v && this.o.onChoix) this.o.onChoix(v.cle);
      });
      cv.addEventListener('pointermove', ev => { if (ev.pointerType === 'mouse' && !ev.buttons) cv.style.cursor = proche(ev) ? 'pointer' : ''; });
    }
    redimensionner() {
      const w = this.canvas.clientWidth || 300, h = this.canvas.clientHeight || 200;
      this.renderer.setSize(w, h, false);
      this.camera.aspect = w / h;
      // décalage du cadrage (héros : la scène se joue à droite du titre)
      const dx = w > 760 ? (this.o.decalage || 0) * w : 0;
      if (dx) this.camera.setViewOffset(w, h, -dx, 0, w, h); else this.camera.clearViewOffset();
      this.camera.updateProjectionMatrix();
      this.vols.forEach(v => { v.traine.material.resolution.set(w, h); if (v.halo) v.halo.material.resolution.set(w, h); });
      if (this.calque) Object.assign(this.calque.style, { left: this.canvas.offsetLeft + 'px', top: this.canvas.offsetTop + 'px', width: w + 'px', height: h + 'px' });
    }
    _vent() {
      // filets de vent : segments qui dérivent avec le vent enregistré dans la trace principale
      const n = 140, pos = new Float32Array(n * 6);
      const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
      const m = new THREE.LineBasicMaterial({ color: 0xdfe6ff, transparent: true, opacity: 0, depthWrite: false });
      const l = new THREE.LineSegments(g, m); l.frustumCulled = false; this.scene.add(l);
      const graines = []; for (let i = 0; i < n; i++) graines.push([Math.random(), Math.random(), Math.random(), 0.5 + Math.random()]);
      return { l, pos, graines, n, decal: 0 };
    }
    _majVent(e, dt, centre) {
      const V = this.vent, w = Math.hypot(e.wx, e.wy);
      V.l.material.opacity = Math.min(0.55, w / 8);
      if (w < 0.2) return;
      V.decal += dt;
      const ux = e.wx / w, uz = -e.wy / w, L = Math.min(0.25 + w * 0.12, 1.2), R = 7;
      for (let i = 0; i < V.n; i++) {
        const s = V.graines[i];
        let u = ((s[0] * 2 * R + V.decal * w * s[3]) % (2 * R)) - R;  // le long du vent
        const v = (s[1] - 0.5) * 2 * R, h = 0.2 + s[2] * Math.max(3, centre.y * 1.6);
        const x = centre.x + u * ux - v * uz, z = centre.z + u * uz + v * ux;
        const k = i * 6;
        V.pos[k] = x; V.pos[k + 1] = h; V.pos[k + 2] = z;
        V.pos[k + 3] = x + L * ux; V.pos[k + 4] = h; V.pos[k + 5] = z + L * uz;
      }
      V.l.geometry.attributes.position.needsUpdate = true;
    }
    // vols : [{cle, trace (compacte ou décodée), couleur, principal}] ; o.garder : garder l'instant et la caméra (changement de vol suivi)
    async charger(vols, o) {
      o = o || {};
      await this.pret;
      const t0 = this.t, lecture = this.lecture;
      this.vols.forEach(v => {
        this.scene.remove(v.groupe, v.traine, v.ombre, v.marque); if (v.halo) this.scene.remove(v.halo);
        v.traine.geometry.dispose(); v.etiq.remove();
      });
      this.vols = [];
      const w = this.canvas.clientWidth || 300, h = this.canvas.clientHeight || 200;
      const boite = new THREE.Box3();
      const decodes = vols.map(d => d.trace.n !== undefined && d.trace.p instanceof Float32Array ? d.trace : C.decoder(d.trace));
      decodes.forEach(tr => { for (let k = 0; k < tr.n; k++) boite.expandByPoint(this._v.set(tr.p[3 * k], tr.p[3 * k + 2], -tr.p[3 * k + 1])); });
      const taille = boite.isEmpty() ? 8 : boite.getSize(new THREE.Vector3()).length();
      const kd = Math.min(2.5, Math.max(0.6, taille / 12));     // tirets proportionnés à la scène
      vols.forEach((d, iv) => {
        const tr = decodes[iv], M = C.METH[d.cle] || {}, st = M.trait || { l: 3 };
        const m = cloner(this.base, !d.principal, new THREE.Color(d.couleur));
        const groupe = new THREE.Group(); groupe.add(m.racine);
        const j = jet(d.principal ? 0xbfe0ff : d.couleur);
        j.position.y = -Z_HELICE - 0.012;
        m.cardanY.add(j);
        // traînée (positions du CdG) : largeur, tirets et halo propres à la méthode
        const pts = [];
        for (let k = 0; k < tr.n; k++) pts.push(tr.p[3 * k], tr.p[3 * k + 2], -tr.p[3 * k + 1]);
        if (pts.length < 6) pts.push(pts[0], pts[1], pts[2]);
        const lg = new THREE.LineGeometry(); lg.setPositions(pts);
        const lm = new THREE.LineMaterial({ color: new THREE.Color(d.couleur), linewidth: st.l * (d.principal ? 1.15 : 1), transparent: true, opacity: 0.95, depthWrite: false });
        if (st.tirets) { lm.dashed = true; lm.dashSize = st.tirets[0] * kd; lm.gapSize = st.tirets[1] * kd; lm.dashScale = 1; }
        lm.userData.o0 = 0.95;
        lm.resolution.set(w, h);
        const traine = new THREE.Line2(lg, lm); traine.computeLineDistances(); traine.frustumCulled = false;
        let halo = null;
        if (st.halo) {
          const hm = new THREE.LineMaterial({ color: new THREE.Color(d.couleur), linewidth: st.l * 3.4, transparent: true, opacity: 0.22, depthWrite: false });
          hm.userData.o0 = 0.22; hm.resolution.set(w, h);
          halo = new THREE.Line2(lg, hm); halo.computeLineDistances(); halo.frustumCulled = false; halo.renderOrder = -1;
          this.scene.add(halo);
        }
        const ombre = new THREE.Mesh(new THREE.PlaneGeometry(1, 1).rotateX(-Math.PI / 2), new THREE.MeshBasicMaterial({ map: this.ombreTex, transparent: true, depthWrite: false }));
        ombre.position.y = 0.006 + 0.001 * iv;
        // marque d'issue au sol (anneau si posé, croix sinon), visible au toucher
        const issue = C.issueCourte(tr);
        const marque = marqueIssue(issue.ok, d.couleur);
        const kf = tr.tc !== null && tr.tc !== undefined ? Math.min(tr.n - 1, Math.max(0, Math.round(tr.tc / tr.dt) - 1)) : tr.n - 1;
        marque.position.set(tr.p[3 * (tr.n - 1)], 0.012 + 0.002 * iv, -tr.p[3 * (tr.n - 1) + 1]);
        marque.visible = false;
        // étiquette HTML
        const etiq = document.createElement('button');
        etiq.type = 'button'; etiq.className = 'etiq3d' + (d.principal ? ' principal' : '');
        etiq.style.setProperty('--c', d.couleur);
        etiq.innerHTML = '<span class="nom"></span><span class="issue"></span>';
        etiq.firstChild.textContent = d.cle === 'amortie48' ? (M.nom || d.cle) : (M.court || d.cle);   // la politique garde son nom complet
        etiq.setAttribute('aria-label', T('{nom} : suivre ce vol', { nom: M.nom || d.cle }));
        etiq.addEventListener('pointerenter', () => { this.surligner(d.cle); if (this.o.onSurvol) this.o.onSurvol(d.cle); });
        etiq.addEventListener('pointerleave', () => { this.surligner(null); if (this.o.onSurvol) this.o.onSurvol(null); });
        etiq.addEventListener('focus', () => this.surligner(d.cle));
        etiq.addEventListener('blur', () => this.surligner(null));
        etiq.addEventListener('click', () => { if (this.o.onChoix) this.o.onChoix(d.cle); });
        this.calque.appendChild(etiq);
        this.scene.add(groupe, traine, ombre, marque);
        this.vols.push(Object.assign({}, d, { tr, m, groupe, traine, halo, ombre, jet: j, marque, etiq, issue, kf, lw: 0 }));
      });
      this.boite = boite.isEmpty() ? new THREE.Box3(new THREE.Vector3(-3, 0, -3), new THREE.Vector3(3, 10, 3)) : boite.expandByPoint(new THREE.Vector3(0, 0, 0));
      this.duree = Math.max(...this.vols.map(v => v.tr.duree), 1);
      if (o.garder) { this.t = Math.min(t0, this.duree); this.lecture = lecture; this.cadrer(false); }
      else { this.t = 0; this.fini = false; this.manuel = false; this.cadrer(true); }
      this.surligner(this.focus);
      this.poser(this.t);
      this.demander();
    }
    // isoler une méthode (les autres s'estompent) ; null : toutes
    surligner(cle) {
      this.focus = cle && this.vols.some(v => v.cle === cle) ? cle : null;
      for (const v of this.vols) {
        const dim = this.focus && v.cle !== this.focus;
        const k = dim ? 0.14 : 1;
        v.m.mats.forEach(mt => { mt.opacity = mt.userData.o0 * (dim ? (v.principal ? 0.18 : 0.3) : 1); mt.depthWrite = !dim && v.principal; });
        v.traine.material.opacity = v.traine.material.userData.o0 * k;
        if (v.halo) v.halo.material.opacity = v.halo.material.userData.o0 * k;
        v.marque.traverse(o => { if (o.material) o.material.opacity = dim ? 0.15 : 0.95; });
        v.dim = dim;
        v.etiq.classList.toggle('estompe', !!dim);
        v.etiq.classList.toggle('isole', this.focus === v.cle);
      }
      this.demander();
    }
    cadrer(immediat) {
      const b = this.boite, c = b.getCenter(new THREE.Vector3()), s = b.getSize(new THREE.Vector3());
      // vue de côté, perpendiculaire à la direction d'approche du vol principal, légèrement en surplomb
      const p = this.vols.find(v => v.principal) || this.vols[0];
      let ax = 1, az = 0;
      if (p) { const dx = p.tr.p[0], dz = -p.tr.p[1], n = Math.hypot(dx, dz); if (n > 0.5) { ax = dx / n; az = dz / n; } }
      const nx = -az, nz = ax;
      const r = Math.max(s.x, s.y, s.z, 4);
      const dist = r / (2 * Math.tan(this.camera.fov * Math.PI / 360)) * (this.camera.aspect < 1 ? 1.55 / Math.max(this.camera.aspect, 0.55) : 1.05) + 2;
      this.cine = { nx: nx + ax * 0.25, nz: nz + az * 0.25, large: dist, zmax: Math.max(b.max.y, 1), centre: c.clone() };
      const nn = Math.hypot(this.cine.nx, this.cine.nz); this.cine.nx /= nn; this.cine.nz /= nn;
      this.cible = new THREE.Vector3(c.x, Math.max(c.y * 0.75, 1.2), c.z);
      this.posCam = new THREE.Vector3(c.x + nx * dist + ax * dist * 0.25, Math.max(2.2, c.y * 0.55 + dist * 0.16), c.z + nz * dist + az * dist * 0.25);
      if (immediat) { this.controles.target.copy(this.cible); this.camera.position.copy(this.posCam); this.controles.update(); }
    }
    poser(t) {
      const e = this._etat;
      let principal = null;
      for (const v of this.vols) {
        C.etat(v.tr, t, e);
        // pivot = CdG − R·(0, 0, CDG) dans le monde ; quaternion (w,x,y,z)_sim -> three
        this._q.set(e.qx, e.qz, -e.qy, e.qw);
        this._v.set(0, CDG, 0).applyQuaternion(this._q);
        v.groupe.position.set(e.x - this._v.x, e.z - this._v.y, -e.y - this._v.z);
        v.groupe.quaternion.copy(this._q);
        // cardan : dx autour de x_B (cadre), puis dy autour de y du cadre ; y_B -> −z local three
        const X = v.m.cardanX, Y = v.m.cardanY;
        X.quaternion.copy(X.userData.q0 || ID).multiply(this._qa.setFromAxisAngle(AX, e.dx * Math.PI / 180));
        if (Y !== X) Y.quaternion.copy(Y.userData.q0 || ID).multiply(this._qa.setFromAxisAngle(AZ, -e.dy * Math.PI / 180));
        const contact = v.tr.tc !== null && v.tr.tc !== undefined && t > v.tr.tc;
        const force = contact ? 0 : Math.min(1, e.T / 22);
        v.jet.scale.set(1, 0.15 + 1.1 * force, 1);
        v.jet.material.uniforms.force.value = (v.principal ? 0.75 : 0.45) * force;
        v.jet.visible = force > 0.02;
        const k = Math.max(2, Math.min(v.tr.n, Math.floor(t / (v.tr.dt || C.DT)) + 1));
        v.traine.geometry.instanceCount = k - 1;
        const hauteur = Math.max(0, v.groupe.position.y - PIEDS);
        const s = 0.5 + hauteur * 0.12;
        v.ombre.position.x = v.groupe.position.x; v.ombre.position.z = v.groupe.position.z;
        v.ombre.scale.set(s, 1, s);
        v.ombre.material.opacity = Math.max(0.12, 0.85 - hauteur * 0.07) * (v.principal ? 1 : 0.6) * (v.dim ? 0.25 : 1);
        if (v.dim) v.jet.material.uniforms.force.value *= 0.2;
        const fin = contact || t >= v.tr.duree - 1e-6;
        v.marque.visible = fin;
        if (fin !== v.fin) {
          v.fin = fin;
          v.etiq.lastChild.textContent = fin ? v.issue.texte : '';
          v.etiq.classList.toggle('ok', fin && v.issue.ok);
          v.etiq.classList.toggle('ko', fin && !v.issue.ok);
          v.lw = 0;
        }
        if (v.principal) principal = Object.assign({}, e, { vol: v });
      }
      return principal;
    }
    demander() {
      if (this._raf) return;
      this._raf = requestAnimationFrame(() => { this._raf = null; this.image(); });
    }
    jouer() { if (this.fini || this.t >= this.duree) { this.t = 0; this.fini = false; } this.lecture = true; this.horloge.getDelta(); this.demander(); }
    pause() { this.lecture = false; }
    rejouer() { this.t = 0; this.fini = false; this.manuel = false; this.cadrer(false); this.jouer(); }
    image() {
      if (!this.visible || document.hidden) return;
      const dt = Math.min(this.horloge.getDelta(), 0.1);
      let bouge = false;
      if (this.lecture) {
        this.t += dt * this.vitesse; bouge = true;
        if (this.t >= this.duree) {
          this.t = this.duree;
          if (!this.fini) { this.fini = true; this._attente = 0; if (this.o.onFin) this.o.onFin(); }
          this._attente += dt;
          if (this.o.boucle && this._attente > 3) { this.t = 0; this.fini = false; }
          else if (!this.o.boucle) this.lecture = false;
        }
      }
      const e = this.vols.length ? this.poser(this.t) : null;
      const temps = performance.now() / 1000;
      for (const v of this.vols) {
        v.jet.material.uniforms.temps.value = temps;
        if (this.lecture) v.m.helices.forEach((h, i) => { h.rotation.y += (i ? 1 : -1) * 0.9; });
      }
      if (e) {
        this._majVent(e, dt, e.vol.groupe.position);
        if (this.o.suivre && !this.manuel && this.cine) {
          // caméra de cinéma : large en haut de la descente, de plus en plus proche jusqu'au toucher
          const p = e.vol.groupe.position, K = this.cine;
          const f = Math.pow(Math.min(1, Math.max(0, (p.y - 0.25) / K.zmax)), 0.75);
          const dist = this.o.proche + (K.large * (this.o.ampleur || 1.15) - this.o.proche) * f;
          const cx = K.centre.x * f * 0.5 + p.x * (1 - f * 0.5), cz = K.centre.z * f * 0.5 + p.z * (1 - f * 0.5);
          const ty = Math.max(0.55, (0.74 - 0.24 * (1 - f)) * p.y + 0.3 * (1 - f));
          this.controles.target.lerp(this._v.set(cx, ty, cz), 0.08);
          const cam = this._c || (this._c = new THREE.Vector3());
          cam.set(cx + K.nx * dist, Math.max(0.7, 0.9 + dist * (0.07 * f + 0.12 * (1 - f))), cz + K.nz * dist);
          this.camera.position.lerp(cam, 0.05);
        }
        if (this.o.hud) this._hud(e);
        if (this.o.onImage) this.o.onImage(this.t, e);
      }
      this.controles.update();
      this.renderer.render(this.scene, this.camera);
      this._etiquettes();
      if (this.lecture || bouge || this.controles.enabled && this._amorti()) this.demander();
    }
    // étiquettes : projection du haut de chaque fusée, puis écartement vertical pour qu'elles ne se chevauchent pas
    _etiquettes() {
      if (!this.vols.length) return;
      const w = this.canvas.clientWidth, h = this.canvas.clientHeight, places = [], p = this._p || (this._p = new THREE.Vector3());
      for (const v of this.vols) {
        p.set(0, 0.62, 0).applyQuaternion(v.groupe.quaternion).add(v.groupe.position).project(this.camera);
        const vis = p.z < 1 && Math.abs(p.x) < 1.2 && Math.abs(p.y) < 1.2;
        v.etiq.style.visibility = vis ? 'visible' : 'hidden';
        if (!vis) continue;
        if (!v.lw) { v.lw = v.etiq.offsetWidth || 80; v.lh = v.etiq.offsetHeight || 22; }
        places.push({ v, x: (p.x + 1) / 2 * w, y: (1 - p.y) / 2 * h - 10 });
      }
      places.sort((a, b) => (a.v.principal ? -1 : b.v.principal ? 1 : a.y - b.y));
      const faits = [];
      for (const q of places) {
        let x = Math.max(4, Math.min(w - q.v.lw - 4, q.x - q.v.lw / 2)), y = q.y - q.v.lh;
        for (let essai = 0; essai < 8; essai++) {
          const gene = faits.find(r => x < r.x + r.w + 4 && x + q.v.lw + 4 > r.x && y < r.y + r.h + 2 && y + q.v.lh + 2 > r.y);
          if (!gene) break;
          y = gene.y - q.v.lh - 3;
        }
        y = Math.max(2, Math.min(h - q.v.lh - 2, y));
        faits.push({ x, y, w: q.v.lw, h: q.v.lh });
        q.v.etiq.style.transform = 'translate(' + x.toFixed(1) + 'px,' + y.toFixed(1) + 'px)';
      }
    }
    _amorti() { // laisser finir l'amortissement de l'orbite
      this._n = (this._n || 0) + 1;
      if (this._n > 40) { this._n = 0; return false; }
      return true;
    }
    _hud(e) {
      const now = performance.now();
      if (this._hudT && now - this._hudT < 90 && !this.fini) return;
      this._hudT = now;
      const H = this.o.hud, f = C.fr;
      H.t.textContent = f(e.t, 2) + ' s';
      H.z.textContent = f(e.z, 2) + ' m';
      H.vz.textContent = f(e.vz, 2) + ' m/s';
      H.incl.textContent = f(e.incl, 1) + '°';
      H.cardan.textContent = f(Math.hypot(e.dx, e.dy), 1) + '°';
      H.T.textContent = f(e.T, 1) + ' N';
      if (this.o.verdict) {
        const tr = e.vol.tr, fin = tr.tc !== null && tr.tc !== undefined ? e.t >= tr.tc : e.t >= tr.duree - 1e-6;
        this.o.verdict.textContent = fin ? C.verdict(tr) : '';
        this.o.verdict.className = 'verdict ' + (fin ? (tr.s ? 'ok' : 'ko') : '');
      }
    }
    detruire() { this._ro.disconnect(); this.renderer.dispose(); this.calque.remove(); }
  }
  window.SceneVol = SceneVol;
})();
