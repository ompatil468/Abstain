// abstain world: procedural surreal props, biomes and camera path. No external deps; pass THREE in.
let T, MAT;
export const sm = (a, b, x) => { let t = (x - a) / (b - a); t = t < 0 ? 0 : t > 1 ? 1 : t; return t * t * (3 - 2 * t); };
const n3 = (x, y, z) => Math.sin(x * 1.7 + y * 3.1 + 0.3) * 0.5 + Math.sin(y * 2.3 + z * 1.3 + 1.1) * 0.3 + Math.sin(z * 2.9 + x * 1.1 + 2.3) * 0.2;
const rnd = i => { const x = Math.sin(i * 127.1 + 311.7) * 43758.5453; return x - Math.floor(x); };

function init(THREE) {
  if (T) return; T = THREE;
  MAT = {
    clay: (c, r = 0.85) => new T.MeshStandardMaterial({ color: c, roughness: r, metalness: 0 }),
    stone: c => new T.MeshStandardMaterial({ color: c, roughness: 0.78, metalness: 0, flatShading: true }),
    pearl: () => new T.MeshPhysicalMaterial({ color: 0xf7f0ea, roughness: 0.2, clearcoat: 1, clearcoatRoughness: 0.08, sheen: 1, sheenColor: new T.Color(0xffc6da), sheenRoughness: 0.35, iridescence: 0.8, iridescenceIOR: 1.35 }),
    gold: () => new T.MeshStandardMaterial({ color: 0xe6b871, metalness: 1, roughness: 0.2 }),
    chrome: () => new T.MeshStandardMaterial({ color: 0xeef2f8, metalness: 1, roughness: 0.05 }),
    glass: (tint = 0xffffff) => new T.MeshPhysicalMaterial({ color: 0xffffff, transmission: 1, thickness: 0.8, roughness: 0.03, ior: 1.4, attenuationColor: new T.Color(tint), attenuationDistance: 2.5, clearcoat: 1, metalness: 0 }),
    glow: c => new T.MeshStandardMaterial({ color: c, emissive: c, emissiveIntensity: 2.2, roughness: 0.4 })
  };
}
function displace(geo, amt, freq) {
  const p = geo.attributes.position, v = new T.Vector3();
  for (let i = 0; i < p.count; i++) { v.fromBufferAttribute(p, i); v.multiplyScalar(1 + n3(v.x * freq, v.y * freq, v.z * freq) * amt); p.setXYZ(i, v.x, v.y, v.z); }
  geo.computeVertexNormals(); return geo;
}
function radialTex() {
  const c = document.createElement('canvas'); c.width = c.height = 128; const g = c.getContext('2d');
  const gr = g.createRadialGradient(64, 64, 0, 64, 64, 64); gr.addColorStop(0, 'rgba(255,255,255,1)'); gr.addColorStop(0.4, 'rgba(255,255,255,.5)'); gr.addColorStop(1, 'rgba(255,255,255,0)');
  g.fillStyle = gr; g.fillRect(0, 0, 128, 128); const t = new T.CanvasTexture(c); t.colorSpace = T.SRGBColorSpace; return t;
}
let _rt; const rtex = () => _rt || (_rt = radialTex());

export function makeEnv(THREE, renderer) {
  init(THREE);
  const s = new T.Scene(), g = new T.SphereGeometry(50, 32, 16), cols = [], p = g.attributes.position;
  const lo = new T.Color(0x2a2840), hi = new T.Color(0xfff4ec), c = new T.Color();
  for (let i = 0; i < p.count; i++) { c.copy(lo).lerp(hi, (p.getY(i) / 50 + 1) / 2); cols.push(c.r, c.g, c.b); }
  g.setAttribute('color', new T.Float32BufferAttribute(cols, 3));
  s.add(new T.Mesh(g, new T.MeshBasicMaterial({ vertexColors: true, side: T.BackSide })));
  const panel = (x, y, z, w, h, k) => { const m = new T.Mesh(new T.PlaneGeometry(w, h), new T.MeshBasicMaterial({ color: new T.Color(k, k, k), side: T.DoubleSide })); m.position.set(x, y, z); m.lookAt(0, 0, 0); s.add(m); };
  panel(0, 40, 0, 40, 40, 3); panel(35, 10, 20, 20, 30, 2); panel(-35, 5, -10, 16, 24, 1.4);
  const pm = new T.PMREMGenerator(renderer); const tex = pm.fromScene(s, 0.04).texture; pm.dispose(); return tex;
}

export const PROPS = [
  { key: 'pearl', name: 'The answer pearl', where: 'Hero, resting on the pedestal', notes: 'Iridescent pearl with clearcoat and a pink sheen. A thin gold ring orbits it, which is the abstain mark.', bg: 'dusk' },
  { key: 'pedestal', name: 'Floating pedestal', where: 'Hero', notes: 'Lavender clay rock, softly displaced, with a polished marble disc on top and faceted stone drips beneath.', bg: 'dusk' },
  { key: 'cloud', name: 'Clay cloud', where: 'Fog dive and pastel sky', notes: 'Matte white clay spheres clustered into a cloud. Fully rough, so it never reflects.', bg: 'pastel' },
  { key: 'column', name: 'Sky column', where: 'Fly-past wipe and pastel sky', notes: 'Fluted travertine column, 16 units tall, floating with no ground. One hangs upside down.', bg: 'pastel' },
  { key: 'samples', name: 'Ten sample pearls', where: 'The promise', notes: 'Ten small pearls drift in from scattered positions and settle into one ring when they agree.', bg: 'pastel' },
  { key: 'island', name: 'Signal island', where: 'The origin', notes: 'Rose clay rock with a mint felt top. It shows small on the horizon from the promise stop.', bg: 'pastel' },
  { key: 'ring', name: 'Agreement ring', where: 'Signal island', notes: 'Soft pink clay torus. Stands for sample agreement.', bg: 'pastel' },
  { key: 'mirror', name: 'Self-check mirror', where: 'Signal island', notes: 'Chrome disc in a gold frame. The model looks back at its own answer.', bg: 'pastel' },
  { key: 'book', name: 'Second reader', where: 'Signal island', notes: 'Open book with white clay pages on a dusty blue cover.', bg: 'pastel' },
  { key: 'crystal', name: 'Probe crystal', where: 'Signal island', notes: 'Clear glass icosahedron with a glowing cyan core, for the hidden state.', bg: 'pastel' },
  { key: 'hourglass', name: 'Falling hourglass', where: 'The real certainty, drops through the threshold', notes: 'Clear glass bulbs on a gold frame. Amber sand rests in the top bulb, against gravity.', bg: 'deep' },
  { key: 'spire', name: 'Hanging spire', where: 'Under the mirror', notes: 'Faceted indigo stone hanging point down from the mirror surface. This is the upside-down terrain.', bg: 'deep' },
  { key: 'orb', name: 'Feature orb', where: 'Features tour, six of them', notes: 'Glass sphere with soft blue attenuation. Each one holds a tiny clay icon.', bg: 'deep' },
  { key: 'pebble', name: 'Floating pebbles', where: 'Values', notes: 'Smooth pastel clay pebbles that circle the camera slowly.', bg: 'deep' },
  { key: 'monument', name: 'The monument ring', where: 'Finale', notes: 'Faceted gold torus with flat low-poly shading, a warm emissive glow and a glass octahedron at its center.', bg: 'warm' }
];
export const ICONS = ['samples', 'selfcheck', 'reader', 'probe', 'certificate', 'tripwire'];

export function makeProp(THREE, key, opt = {}) {
  init(THREE); const m = MAT, g = new T.Group();
  const add = (geo, mat, x = 0, y = 0, z = 0) => { const o = new T.Mesh(geo, mat); o.position.set(x, y, z); g.add(o); return o; };
  switch (key) {
    case 'pearl': {
      add(new T.SphereGeometry(0.9, 64, 48), m.pearl());
      const r = add(new T.TorusGeometry(1.35, 0.022, 12, 180), m.gold()); r.rotation.set(1.25, 0, 0.3); r.name = 'ring'; break;
    }
    case 'pedestal': {
      const rock = add(displace(new T.SphereGeometry(1.5, 64, 48), 0.16, 1.4), m.clay(0x76699a, 0.9), 0, -0.35, 0); rock.scale.set(1.35, 0.6, 1.35);
      add(new T.CylinderGeometry(1.2, 1.26, 0.2, 72), m.clay(0xf1ebe6, 0.3), 0, 0.32, 0);
      for (let i = 0; i < 4; i++) { const a = i * 1.7; const c = add(displace(new T.ConeGeometry(0.28, 1.1, 7, 4), 0.12, 2), m.stone(0x5e5280), Math.cos(a) * 0.6, -1.05 - (i % 2) * 0.2, Math.sin(a) * 0.6); c.rotation.x = Math.PI; }
      break;
    }
    case 'cloud': {
      const mat = m.clay(0xfffafc, 1);
      for (let i = 0; i < 7; i++) { const r = 0.5 + rnd(i + 3) * 0.55; add(new T.SphereGeometry(r, 32, 24), mat, (i - 3) * 0.55, Math.sin(i * 1.3) * 0.25 + (i % 3 === 1 ? 0.35 : 0), Math.cos(i * 2.1) * 0.3); }
      break;
    }
    case 'column': {
      const mat = m.clay(0xefe2d2, 0.85), sh = new T.CylinderGeometry(1, 1.06, 14, 120, 1), p = sh.attributes.position, v = new T.Vector3();
      for (let i = 0; i < p.count; i++) { v.fromBufferAttribute(p, i); const r = Math.hypot(v.x, v.z); if (r > 0.5) { const f = 1 - 0.045 * (0.5 + 0.5 * Math.cos(Math.atan2(v.z, v.x) * 24)); p.setXYZ(i, v.x * f, v.y, v.z * f); } }
      sh.computeVertexNormals(); add(sh, mat);
      add(new T.BoxGeometry(2.5, 0.4, 2.5), mat, 0, 7.4, 0); add(new T.CylinderGeometry(1.25, 1.0, 0.5, 64), mat, 0, 6.95, 0);
      add(new T.BoxGeometry(2.4, 0.45, 2.4), mat, 0, -7.25, 0); add(new T.CylinderGeometry(1.15, 1.25, 0.3, 64), mat, 0, -6.88, 0);
      break;
    }
    case 'samples': {
      const mat = m.pearl();
      for (let i = 0; i < 10; i++) { const a = i / 10 * Math.PI * 2; const s = add(new T.SphereGeometry(0.2, 32, 24), mat, Math.cos(a) * 0.65, Math.sin(a) * 0.65, 0); s.name = 's' + i; }
      break;
    }
    case 'island': {
      const r = add(displace(new T.SphereGeometry(2, 64, 48), 0.22, 1.2), m.clay(0xe0b7c6, 0.9)); r.scale.set(1.6, 0.75, 1.6);
      const top = add(new T.SphereGeometry(1, 48, 24), m.clay(0xbfe3cf, 1), 0, 0.95, 0); top.scale.set(3.1, 0.32, 3.1);
      for (let i = 0; i < 3; i++) { const c = add(displace(new T.ConeGeometry(0.5, 1.6, 8, 4), 0.1, 2), m.stone(0xcf9fb3), (i - 1) * 1.4, -1.9, (i % 2) * 0.6); c.rotation.x = Math.PI; }
      break;
    }
    case 'ring': { add(new T.TorusGeometry(0.6, 0.2, 32, 96), m.clay(0xf4a9bb, 0.7)); break; }
    case 'mirror': {
      const d = add(new T.CylinderGeometry(0.62, 0.62, 0.05, 64), m.chrome()); d.rotation.x = Math.PI / 2;
      add(new T.TorusGeometry(0.64, 0.05, 16, 96), m.gold());
      add(new T.ConeGeometry(0.22, 0.5, 32), m.gold(), 0, -0.85, 0); break;
    }
    case 'book': {
      const blue = m.clay(0x8da2c8, 0.8), white = m.clay(0xfbf8f2, 0.95);
      const l = add(new T.BoxGeometry(0.75, 0.05, 1), blue, -0.37, 0, 0); l.rotation.z = 0.22;
      const r = add(new T.BoxGeometry(0.75, 0.05, 1), blue, 0.37, 0, 0); r.rotation.z = -0.22;
      const pl = add(new T.BoxGeometry(0.7, 0.08, 0.95), white, -0.35, 0.07, 0); pl.rotation.z = 0.22;
      const pr = add(new T.BoxGeometry(0.7, 0.08, 0.95), white, 0.35, 0.07, 0); pr.rotation.z = -0.22; break;
    }
    case 'crystal': { add(new T.IcosahedronGeometry(0.55, 0), m.glass(0xd8f4ff)); add(new T.IcosahedronGeometry(0.22, 0), m.glow(0x7fe6ff)); break; }
    case 'hourglass': {
      const pts = [[0.08, 0], [0.35, -0.25], [0.85, -0.85], [0.95, -1.35], [0.75, -1.8], [0.02, -1.95]].map(([x, y]) => new T.Vector2(x, y));
      const glass = m.glass(0xffe8c8); glass.side = T.DoubleSide;
      add(new T.LatheGeometry(pts, 64), glass); const top = add(new T.LatheGeometry(pts, 64), glass); top.rotation.x = Math.PI;
      const sand = m.clay(0xd99a4e, 0.95);
      const sc = add(new T.ConeGeometry(0.78, 0.8, 48), sand, 0, 1.5, 0); sc.rotation.x = Math.PI;
      add(new T.CylinderGeometry(0.02, 0.02, 1.1, 8), sand, 0, 0.55, 0);
      const gold = m.gold();
      add(new T.CylinderGeometry(1.2, 1.2, 0.14, 64), gold, 0, 2.05, 0); add(new T.CylinderGeometry(1.2, 1.2, 0.14, 64), gold, 0, -2.05, 0);
      for (let i = 0; i < 3; i++) { const a = i * 2.094; add(new T.CylinderGeometry(0.05, 0.05, 4.1, 12), gold, Math.cos(a) * 1.05, 0, Math.sin(a) * 1.05); }
      break;
    }
    case 'spire': { const c = add(displace(new T.ConeGeometry(1, 7, 8, 6), 0.1, 1.1), m.stone(0x2d3576)); c.rotation.x = Math.PI; break; }
    case 'orb': {
      add(new T.SphereGeometry(1, 64, 48), m.glass(0xbfe0ff));
      const ic = makeIcon(opt.icon || 'samples'); ic.name = 'icon'; g.add(ic); break;
    }
    case 'pebble': {
      const cols = [0xf3c9d6, 0xc9e6da, 0xd9d0f3, 0xf6e1c4];
      const p = add(new T.SphereGeometry(0.6, 48, 32), m.clay(cols[(opt.i || 0) % 4], 0.6)); p.scale.set(1, 0.62, 0.82); break;
    }
    case 'monument': {
      const mat = new T.MeshStandardMaterial({ color: 0xf1c27d, metalness: 1, roughness: 0.18, flatShading: true, emissive: 0x5a2508, emissiveIntensity: 0.6 });
      const r = add(new T.TorusGeometry(3, 1, 7, 16), mat); r.name = 'torus';
      add(new T.OctahedronGeometry(1.1, 0), m.glass(0xffd9a0));
      const sp = new T.Sprite(new T.SpriteMaterial({ map: rtex(), color: 0xffa860, transparent: true, opacity: 0.55, depthWrite: false, blending: T.AdditiveBlending }));
      sp.scale.set(13, 13, 1); sp.position.z = -1.5; g.add(sp); break;
    }
  }
  return g;
}

function makeIcon(name) {
  const m = MAT, g = new T.Group();
  const add = (geo, mat, x = 0, y = 0, z = 0) => { const o = new T.Mesh(geo, mat); o.position.set(x, y, z); g.add(o); return o; };
  if (name === 'samples') { const p = m.pearl(); for (let i = 0; i < 10; i++) { const a = i / 10 * Math.PI * 2; add(new T.SphereGeometry(0.09, 24, 16), p, Math.cos(a) * 0.38, Math.sin(a) * 0.38, 0); } }
  if (name === 'selfcheck') { const d = add(new T.CylinderGeometry(0.34, 0.34, 0.04, 48), m.chrome()); d.rotation.x = Math.PI / 2; add(new T.TorusGeometry(0.35, 0.035, 12, 64), m.gold()); }
  if (name === 'reader') { const b = m.clay(0x8da2c8), w = m.clay(0xfbf8f2, 0.95); const l = add(new T.BoxGeometry(0.4, 0.03, 0.52), b, -0.2, 0, 0); l.rotation.z = 0.25; const r = add(new T.BoxGeometry(0.4, 0.03, 0.52), b, 0.2, 0, 0); r.rotation.z = -0.25; const a = add(new T.BoxGeometry(0.37, 0.05, 0.5), w, -0.19, 0.04, 0); a.rotation.z = 0.25; const c = add(new T.BoxGeometry(0.37, 0.05, 0.5), w, 0.19, 0.04, 0); c.rotation.z = -0.25; g.rotation.x = 0.6; }
  if (name === 'probe') { add(new T.IcosahedronGeometry(0.17, 0), m.glow(0x7fe6ff)); add(new T.IcosahedronGeometry(0.4, 1), new T.MeshBasicMaterial({ color: 0x9fe8ff, wireframe: true, transparent: true, opacity: 0.8 })); }
  if (name === 'certificate') { add(new T.BoxGeometry(0.5, 0.64, 0.05), m.clay(0xfbf8f2, 0.9)); add(new T.TorusGeometry(0.11, 0.035, 12, 48), m.gold(), 0.1, -0.18, 0.05); for (let i = 0; i < 3; i++) add(new T.BoxGeometry(0.32 - i * 0.06, 0.025, 0.01), m.clay(0x8da2c8), -0.02, 0.2 - i * 0.09, 0.03); }
  if (name === 'tripwire') { const gold = m.gold(); add(new T.CylinderGeometry(0.03, 0.03, 0.6, 12), m.clay(0xfbf8f2), -0.35, 0, 0); add(new T.CylinderGeometry(0.03, 0.03, 0.6, 12), m.clay(0xfbf8f2), 0.35, 0, 0); const w = add(new T.CylinderGeometry(0.012, 0.012, 0.7, 8), gold, 0, 0.2, 0); w.rotation.z = Math.PI / 2; add(new T.SphereGeometry(0.08, 24, 16), gold, 0, 0.05, 0); }
  return g;
}

const PAL = {
  dusk: { bg: 0x1d1c3f, fog: 0x2a2550, d: 0.026, hs: 0x7b7fd0, hg: 0x2a1d3a, hi: 1.0, kc: 0xffcfb8, ki: 2.2, ex: 1.0 },
  pastel: { bg: 0xf3dce6, fog: 0xf6e3ea, d: 0.016, hs: 0xfff4f8, hg: 0xc7e5d8, hi: 1.6, kc: 0xfff1e6, ki: 2.4, ex: 1.02 },
  deep: { bg: 0x0c1442, fog: 0x0f1a52, d: 0.028, hs: 0x4a6cf0, hg: 0x0b1030, hi: 1.1, kc: 0x9fd0ff, ki: 1.6, ex: 1.05 },
  warm: { bg: 0x2b130a, fog: 0x3a1a0c, d: 0.03, hs: 0xffb36b, hg: 0x3a1a0c, hi: 1.0, kc: 0xffc48a, ki: 2.0, ex: 1.05 }
};
export const STOPS_T = [0, 0.11, 0.22, 0.34, 0.44, 0.5, 0.56, 0.62, 0.68, 0.74, 0.84, 0.94];

export function buildWorld(THREE, renderer, opts = {}) {
  init(THREE); const mobile = !!opts.mobile, m = MAT;
  const scene = new T.Scene(); scene.environment = makeEnv(THREE, renderer);
  scene.background = new T.Color(PAL.dusk.bg); scene.fog = new T.FogExp2(PAL.dusk.fog, PAL.dusk.d);
  const hemi = new T.HemisphereLight(0xffffff, 0x444444, 1); scene.add(hemi);
  const key = new T.DirectionalLight(0xffffff, 2); key.position.set(5, 10, 6); scene.add(key);
  const key2 = new T.DirectionalLight(0xffffff, 0.6); key2.position.set(-6, 3, -8); scene.add(key2);
  const sprite = (color, op, sc, x, y, z, add = false) => { const s = new T.Sprite(new T.SpriteMaterial({ map: rtex(), color, transparent: true, opacity: op, depthWrite: false, blending: add ? T.AdditiveBlending : T.NormalBlending })); s.scale.set(sc, sc, 1); s.position.set(x, y, z); scene.add(s); return s; };
  const pts = (n, color, size, fn, add = false) => { const a = new Float32Array(n * 3); for (let i = 0; i < n; i++) { const p = fn(i); a[i * 3] = p[0]; a[i * 3 + 1] = p[1]; a[i * 3 + 2] = p[2]; } const geo = new T.BufferGeometry(); geo.setAttribute('position', new T.BufferAttribute(a, 3)); const o = new T.Points(geo, new T.PointsMaterial({ color, size, transparent: true, depthWrite: false, blending: add ? T.AdditiveBlending : T.NormalBlending })); scene.add(o); return o; };

  // hero
  const ped = makeProp(T, 'pedestal'); scene.add(ped);
  const pearl = makeProp(T, 'pearl'); pearl.position.y = 1.42; scene.add(pearl);
  const stars = pts(mobile ? 700 : 1400, 0xffffff, 0.16, i => { const u = rnd(i) * Math.PI * 2, v = rnd(i + 999) * 0.9 + 0.05, r = 55 + rnd(i + 77) * 30; return [Math.cos(u) * Math.sin(v * Math.PI) * r, Math.cos(v * Math.PI) * r * 0.8 + 8, Math.sin(u) * Math.sin(v * Math.PI) * r - 10]; });
  stars.material.fog = false;
  const dusk = sprite(0xff9fb0, 0.45, 70, 0, -6, -45);
  const mist = [];
  for (let i = 0; i < 14; i++) { const a = i / 14 * Math.PI * 2; mist.push(sprite(0xd9d4ff, 0.22, 6 + rnd(i) * 5, Math.cos(a) * (4 + rnd(i + 5) * 5), -1.6 + rnd(i + 9) * 1.4, Math.sin(a) * (4 + rnd(i + 5) * 5) - 2)); }
  for (let i = 0; i < 30; i++) mist.push(sprite(0xfff0f5, 0.5, 5 + rnd(i + 40) * 5, (rnd(i + 41) - 0.5) * 9, rnd(i + 42) * 6 - 1, -6 - rnd(i + 43) * 18));

  // pastel biome
  const clouds = [];
  for (let i = 0; i < (mobile ? 8 : 16); i++) { const c = makeProp(T, 'cloud'); const side = i % 2 ? 1 : -1; c.position.set(side * (5 + rnd(i + 60) * 17), -3 + rnd(i + 61) * 13, -26 - rnd(i + 62) * 70); c.scale.setScalar(1 + rnd(i + 63) * 1.6); c.userData.ph = rnd(i + 64) * 6; scene.add(c); clouds.push(c); }
  const fly = makeProp(T, 'column'); fly.position.set(0.35, 1, -52); scene.add(fly);
  const col2 = makeProp(T, 'column'); col2.position.set(15, 2, -80); col2.scale.setScalar(1.3); scene.add(col2);
  const col3 = makeProp(T, 'column'); col3.position.set(-13, 10, -62); col3.rotation.set(0.2, 0, Math.PI); col3.scale.setScalar(0.9); scene.add(col3);
  const samples = makeProp(T, 'samples'); samples.position.set(0, 3.4, -48); scene.add(samples);
  samples.children.forEach((s, i) => { s.userData.home = s.position.clone(); s.userData.far = new T.Vector3((rnd(i + 80) - 0.5) * 7, (rnd(i + 81) - 0.5) * 4, (rnd(i + 82) - 0.5) * 3); });
  const island = makeProp(T, 'island'); island.position.set(2, 0, -84); scene.add(island);
  const sig = [['ring', 0.5, 1.75, -84.2], ['mirror', 1.7, 1.95, -84.6], ['book', 2.9, 1.35, -83.8], ['crystal', 3.9, 1.8, -84.4]].map(([k, x, y, z], i) => { const o = makeProp(T, k); o.position.set(x, y, z); o.userData.y = y; o.userData.ph = i; scene.add(o); return o; });
  sig[2].rotation.x = 0.5;
  [[-10, 4, -70, 0.5], [11, 6, -92, 0.4], [-6, 8, -100, 0.3]].forEach(([x, y, z, s]) => { const o = makeProp(T, 'island'); o.position.set(x, y, z); o.scale.setScalar(s); scene.add(o); });
  const petals = pts(mobile ? 220 : 420, 0xffb7cf, 0.09, i => [(rnd(i + 200) - 0.5) * 30, rnd(i + 201) * 14 - 2, -24 - rnd(i + 202) * 72]);

  // threshold mirror
  const mirror = new T.Mesh(new T.PlaneGeometry(600, 300), new T.MeshPhysicalMaterial({ color: 0xd6dcff, metalness: 0.9, roughness: 0.12, side: T.DoubleSide, transparent: true, opacity: 0.94 }));
  mirror.rotation.x = -Math.PI / 2; mirror.position.set(0, 0, -238); scene.add(mirror);

  // deep biome
  for (let i = 0; i < (mobile ? 14 : 30); i++) { const s = makeProp(T, 'spire'); const sc = 0.6 + rnd(i + 300) * 1.4, side = rnd(i + 301) > 0.5 ? 1 : -1; s.scale.setScalar(sc); s.position.set(side * (4.5 + rnd(i + 302) * 18), -3.5 * sc, -96 - rnd(i + 303) * 160); s.rotation.y = rnd(i + 304) * 6; scene.add(s); }
  const floorG = new T.PlaneGeometry(400, 400, 80, 80); { const p = floorG.attributes.position; for (let i = 0; i < p.count; i++) p.setZ(i, n3(p.getX(i) * 0.05, p.getY(i) * 0.05, 0) * 2.2); floorG.computeVertexNormals(); }
  const floor = new T.Mesh(floorG, m.clay(0x151c55, 0.95)); floor.rotation.x = -Math.PI / 2; floor.position.set(0, -13, -200); scene.add(floor);
  const hg = makeProp(T, 'hourglass'); hg.position.set(6, -1, -124); hg.scale.setScalar(0.85); scene.add(hg);
  const ox = mobile ? 1.1 : 2;
  const orbs = ICONS.map((ic, k) => { const o = makeProp(T, 'orb', { icon: ic }); o.position.set((k % 2 ? 1 : -1) * ox, -5.4, -136 - k * 12); o.userData.base = o.position.clone(); scene.add(o); return o; });
  const sparks = pts(mobile ? 260 : 520, 0x9fe3ff, 0.07, i => [(rnd(i + 400) - 0.5) * 30, -1 - rnd(i + 401) * 11, -96 - rnd(i + 402) * 160], true);
  const pebbles = [];
  for (let i = 0; i < 10; i++) { const p = makeProp(T, 'pebble', { i }); p.userData.a = i / 10 * Math.PI * 2; scene.add(p); pebbles.push(p); }
  const monument = makeProp(T, 'monument'); monument.position.set(3.6, -5, -246); scene.add(monument);
  const warmL = new T.PointLight(0xffa04d, 0, 60, 1.5); warmL.position.set(1.5, -4, -240); scene.add(warmL);

  // camera path
  const V = (x, y, z) => new T.Vector3(x, y, z);
  const fz = mobile ? 9.5 : 8.4;
  const P = [V(0, 1.5, mobile ? 11 : 8.5), V(0, 2.6, -34), V(-2.5, 2.6, mobile ? -68 : -70), V(0, -3.6, -106)];
  const L = [V(0, 1.3, 0), V(0, 3.4, -56), V(-0.6, 1.4, -84), V(2.4, -5, -124)];
  orbs.forEach(o => { P.push(V(o.position.x * 0.3, -4.9, o.position.z + fz)); L.push(V(o.position.x * 0.85, -5.6, o.position.z)); });
  P.push(V(0, -5.8, -204), V(-1.8, -5.2, mobile ? -224 : -226)); L.push(V(0, -6, -222), V(2.6, -5, -246));
  const pc = new T.CatmullRomCurve3(P, false, 'centripetal'), lc = new T.CatmullRomCurve3(L, false, 'centripetal');
  const N = STOPS_T.length;
  function cameraAt(t) {
    let u = 1;
    if (t < STOPS_T[N - 1]) { let i = 0; while (i < N - 2 && t >= STOPS_T[i + 1]) i++; let f = (t - STOPS_T[i]) / (STOPS_T[i + 1] - STOPS_T[i]); f = Math.max(0, Math.min(1, f)); const e = f * f * f * (f * (f * 6 - 15) + 10); u = (i + e) / (N - 1); }
    return { pos: pc.getPoint(u), look: lc.getPoint(u) };
  }

  const C = k => new T.Color(k), tmp = new T.Color();
  const pal = Object.fromEntries(Object.entries(PAL).map(([k, v]) => [k, { ...v, bg: C(v.bg), fog: C(v.fog), hs: C(v.hs), hg: C(v.hg), kc: C(v.kc) }]));
  const mix = (field, w) => { tmp.setRGB(0, 0, 0); for (const k in w) { const c = pal[k][field]; tmp.r += c.r * w[k]; tmp.g += c.g * w[k]; tmp.b += c.b * w[k]; } return tmp; };
  const mixN = (field, w) => { let s = 0; for (const k in w) s += pal[k][field] * w[k]; return s; };

  function update({ t, time, cam, orbProx = [] }) {
    const z = cam.position.z, y = cam.position.y;
    const wd = 1 - sm(-6, -24, z), below = sm(0.6, -0.6, y), warm = sm(-206, -220, z);
    const w = { dusk: wd, pastel: (1 - wd) * (1 - below), deep: below * (1 - warm), warm: below * warm };
    let s = 0; for (const k in w) s += w[k]; for (const k in w) w[k] /= s || 1;
    scene.background.copy(mix('bg', w)); scene.fog.color.copy(mix('fog', w)); scene.fog.density = mixN('d', w);
    hemi.color.copy(mix('hs', w)); hemi.groundColor.copy(mix('hg', w)); hemi.intensity = mixN('hi', w);
    key.color.copy(mix('kc', w)); key.intensity = mixN('ki', w); renderer.toneMappingExposure = mixN('ex', w);
    warmL.intensity = w.warm * 90; stars.material.opacity = w.dusk; dusk.material.opacity = 0.45 * w.dusk;
    mist.forEach((sp, i) => { sp.position.x += Math.sin(time * 0.2 + i) * 0.002; });
    pearl.rotation.y = time * 0.25; pearl.position.y = 1.42 + Math.sin(time * 0.8) * 0.05;
    const ring = pearl.getObjectByName('ring'); if (ring) ring.rotation.z = 0.3 + time * 0.35;
    ped.position.y = Math.sin(time * 0.8 + 0.4) * 0.04;
    const c = sm(0.05, 0.105, t);
    samples.children.forEach((sp, i) => { sp.position.copy(sp.userData.far).lerp(sp.userData.home, c); sp.position.y += Math.sin(time * 1.2 + i) * 0.06 * (1 - c * 0.7); });
    samples.rotation.z = time * 0.1 * c;
    clouds.forEach(cl => { cl.position.y += Math.sin(time * 0.3 + cl.userData.ph) * 0.003; });
    sig.forEach(o => { o.position.y = o.userData.y + Math.sin(time * 0.9 + o.userData.ph) * 0.08; o.rotation.y = time * 0.3 + o.userData.ph; });
    petals.rotation.y = Math.sin(time * 0.05) * 0.05; petals.position.y = -((time * 0.15) % 2);
    const dr = sm(0.285, 0.335, t), bounce = dr < 1 ? dr : 1;
    hg.position.y = -1 - 4.6 * (1 - Math.pow(1 - bounce, 3)) + Math.sin(time * 0.9) * 0.06 * dr; hg.rotation.y = time * 0.2; hg.rotation.z = (1 - dr) * 0.35;
    orbs.forEach((o, k) => { const p = orbProx[k] || 0; o.scale.setScalar(0.72 + 0.28 * p); o.position.y = o.userData.base.y + Math.sin(time * 0.8 + k) * 0.15; const ic = o.getObjectByName('icon'); if (ic) ic.rotation.y = time * 0.6 + k; });
    sparks.rotation.y = Math.sin(time * 0.03) * 0.02; sparks.position.y = Math.sin(time * 0.2) * 0.3;
    pebbles.forEach((p, i) => { const a = p.userData.a + time * 0.06; p.position.set(Math.cos(a) * 7.5, -6 + Math.sin(time * 0.7 + i) * 0.35 + (i % 2 ? 2.6 : -2.4), -214 + Math.sin(a) * 7.5); p.scale.setScalar(0.75); p.rotation.set(time * 0.2 + i, time * 0.15, 0); });
    const tor = monument.getObjectByName('torus'); if (tor) { tor.rotation.y = -0.35 + Math.sin(time * 0.18) * 0.45; tor.rotation.x = Math.sin(time * 0.2) * 0.15; }
    monument.children[1].rotation.y = -time * 0.4;
    return w;
  }
  return { scene, update, orbs, cameraAt };
}
