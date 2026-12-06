// abstain v5 world: Earth to the edge of the solar system. Reuses v4 props, adds planets, orrery, constellation.
import { makeProp as baseProp, makeEnv, sm, ICONS } from './abstain-world.js';
export { sm, ICONS, makeEnv };
let T, M;
const rnd = i => { const x = Math.sin(i * 127.1 + 311.7) * 43758.5453; return x - Math.floor(x); };
const n3 = (x, y, z) => Math.sin(x * 1.7 + y * 3.1 + 0.3) * 0.5 + Math.sin(y * 2.3 + z * 1.3 + 1.1) * 0.3 + Math.sin(z * 2.9 + x * 1.1 + 2.3) * 0.2;
const fbm = (x, y, z) => n3(x, y, z) + n3(x * 2.3 + 5, y * 2.3 + 1, z * 2.3 + 3) * 0.5 + n3(x * 5.1 + 2, y * 5.1 + 7, z * 5.1 + 1) * 0.25;

function init(THREE) {
  if (T) return; T = THREE;
  M = {
    clay: (c, r = 0.85) => new T.MeshStandardMaterial({ color: c, roughness: r, metalness: 0 }),
    stone: c => new T.MeshStandardMaterial({ color: c, roughness: 0.78, flatShading: true }),
    brass: (r = 0.3) => new T.MeshStandardMaterial({ color: 0xd9a95e, metalness: 1, roughness: r }),
    gold: () => new T.MeshStandardMaterial({ color: 0xe6b871, metalness: 1, roughness: 0.2 }),
    glass: (tint, th = 0.8) => new T.MeshPhysicalMaterial({ color: 0xffffff, transmission: 1, thickness: th, roughness: 0.06, ior: 1.35, attenuationColor: new T.Color(tint), attenuationDistance: 3, clearcoat: 1 }),
    marble: () => new T.MeshStandardMaterial({ color: 0xf3ece6, roughness: 0.35 })
  };
}
function displace(geo, amt, freq) {
  const p = geo.attributes.position, v = new T.Vector3();
  for (let i = 0; i < p.count; i++) { v.fromBufferAttribute(p, i); v.multiplyScalar(1 + n3(v.x * freq, v.y * freq, v.z * freq) * amt); p.setXYZ(i, v.x, v.y, v.z); }
  geo.computeVertexNormals(); return geo;
}
let _rt; function rtex() {
  if (_rt) return _rt; const c = document.createElement('canvas'); c.width = c.height = 128; const g = c.getContext('2d');
  const gr = g.createRadialGradient(64, 64, 0, 64, 64, 64); gr.addColorStop(0, 'rgba(255,255,255,1)'); gr.addColorStop(0.4, 'rgba(255,255,255,.5)'); gr.addColorStop(1, 'rgba(255,255,255,0)');
  g.fillStyle = gr; g.fillRect(0, 0, 128, 128); _rt = new T.CanvasTexture(c); _rt.colorSpace = T.SRGBColorSpace; return _rt;
}
const TEX = {};
function planetTex(kind) {
  if (TEX[kind]) return TEX[kind];
  const w = 512, h = 256, c = document.createElement('canvas'); c.width = w; c.height = h; const g = c.getContext('2d'), id = g.createImageData(w, h), d = id.data;
  const L = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
  const P = {
    jupiter: [[244, 226, 204], [184, 160, 226], [236, 186, 158], [146, 118, 194]],
    saturn: [[246, 236, 218], [236, 214, 186], [242, 224, 200], [222, 196, 170]],
    venus: [[250, 232, 206], [240, 210, 176], [246, 222, 194], [228, 192, 160]]
  };
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const u = x / w * Math.PI * 2, v = y / h, nx = Math.cos(u), nz = Math.sin(u); let col;
    if (kind === 'earth') {
      const n = fbm(nx * 1.6 + 3, v * 4.2, nz * 1.6 + 1);
      const lat = Math.abs(v - 0.5) * 2;
      col = n > 0.32 ? L([160, 208, 182], [232, 180, 156], Math.min(1, lat * 1.4 + (n - 0.32))) : L([118, 106, 200], [160, 140, 222], Math.max(0, n + 0.6) * 0.6);
      const cl = fbm(nx * 3 + 9, v * 9, nz * 3 + 4); if (cl > 0.75) col = L(col, [255, 250, 252], Math.min(1, (cl - 0.75) * 2.2));
      if (lat > 0.84) col = L(col, [252, 248, 255], Math.min(1, (lat - 0.84) * 9));
    } else {
      const p = P[kind] || P.jupiter, warp = fbm(nx * 2, v * 5, nz * 2) * 0.35;
      const b = (Math.sin((v * 9 + warp) * Math.PI * 2) + 1) / 2, b2 = (Math.sin((v * 23 + warp * 1.7) * Math.PI * 2) + 1) / 2;
      col = L(L(p[0], p[1], b), L(p[2], p[3], b), b2 * 0.5);
      if (kind === 'jupiter') { const dx = (Math.atan2(Math.sin(u - 2), Math.cos(u - 2))) / 0.32, dy = (v - 0.64) / 0.055, r = dx * dx + dy * dy; if (r < 1) col = L(col, [236, 168, 190], (1 - r) * 0.85); }
    }
    const k = (y * w + x) * 4; d[k] = col[0]; d[k + 1] = col[1]; d[k + 2] = col[2]; d[k + 3] = 255;
  }
  g.putImageData(id, 0, 0); const t = new T.CanvasTexture(c); t.colorSpace = T.SRGBColorSpace; TEX[kind] = t; return t;
}
function atmoMat(c1, c2, pow = 3, k = 1.6) {
  return new T.ShaderMaterial({
    uniforms: { c: { value: new T.Color(c1) }, c2: { value: new T.Color(c2) } },
    vertexShader: 'varying vec3 vN; varying vec3 vV; void main(){ vec4 mv = modelViewMatrix * vec4(position,1.); vN = normalize(normalMatrix * normal); vV = normalize(-mv.xyz); gl_Position = projectionMatrix * mv; }',
    fragmentShader: `uniform vec3 c; uniform vec3 c2; varying vec3 vN; varying vec3 vV; void main(){ float f = pow(1. - abs(dot(vN, vV)), ${pow.toFixed(1)}); gl_FragColor = vec4(mix(c2, c, f) * f * ${k.toFixed(2)}, f); }`,
    transparent: true, blending: T.AdditiveBlending, depthWrite: false
  });
}
function skyDoorTex() {
  const c = document.createElement('canvas'); c.width = 32; c.height = 64; const g = c.getContext('2d'), gr = g.createLinearGradient(0, 0, 0, 64);
  gr.addColorStop(0, '#9fd2ff'); gr.addColorStop(0.55, '#ffd9e6'); gr.addColorStop(1, '#ffe7c4'); g.fillStyle = gr; g.fillRect(0, 0, 32, 64);
  const t = new T.CanvasTexture(c); t.colorSpace = T.SRGBColorSpace; return t;
}
const orient = (o, n, r) => { n = n.clone().normalize(); o.position.copy(n).multiplyScalar(r); o.quaternion.setFromUnitVectors(new T.Vector3(0, 1, 0), n); };

export const PROPS = [
  { key: 'pedestal', name: 'Draped pedestal', where: 'Hero, Earth at dusk', notes: 'Lavender clay rock under a soft cloth with eleven folds and a waved hem. A marble disc sits on top.', bg: 'dusk' },
  { key: 'pearl', name: 'The answer pearl', where: 'Hero', notes: 'Iridescent pearl with clearcoat and a pink sheen. Its thin gold ring is the abstain mark.', bg: 'dusk' },
  { key: 'cloud', name: 'Cloud balls', where: 'Ascent and the cloud sea', notes: 'Matte white clay spheres. The camera rises through a layer of them inside the pink fog.', bg: 'pastel' },
  { key: 'column', name: 'Sky column', where: 'Rising out of the cloud sea', notes: 'Fluted travertine with no ground under it. One hangs upside down.', bg: 'pastel' },
  { key: 'airship', name: 'Clay airship', where: 'Stratosphere', notes: 'Peach envelope, lavender gondola, four soft fins. It drifts sideways and never arrives.', bg: 'pastel' },
  { key: 'island', name: 'Signal island', where: 'The origin', notes: 'Rose clay rock with a mint top and indigo crystal spikes hanging underneath.', bg: 'pastel' },
  { key: 'earth', name: 'Earth from above', where: 'Leaving the atmosphere', notes: 'Lilac oceans, mint and peach land, and a thin glowing atmosphere band on the rim.', bg: 'deep' },
  { key: 'moon', name: 'Moon with a doorway', where: 'Fly-past wipe', notes: 'Pale lilac clay. A marble doorway on its surface opens onto a daytime sky, next to a ladder that leads nowhere.', bg: 'deep' },
  { key: 'satellite', name: 'Clay satellite', where: 'In orbit · the real certainty', notes: 'Gold-foil body, two blue solar wings, a white dish pointed home and a pink beacon that blinks slowly.', bg: 'deep' },
  { key: 'mercury', name: 'Mercury', where: 'Feature stop 01 · Ten samples', notes: 'Pale grey-lilac clay pocked with soft crater rings.', bg: 'deep' },
  { key: 'venus', name: 'Venus', where: 'Feature stop 02 · Self-check', notes: 'Cream and peach swirled clay under a warm haze of atmosphere.', bg: 'deep' },
  { key: 'mars', name: 'Mars ruins', where: 'Feature stop 04 · Hidden-state probe', notes: 'Dusty terracotta clay with broken travertine columns standing and fallen on the surface.', bg: 'deep' },
  { key: 'pebble', name: 'Asteroid pebbles', where: 'Asteroid belt', notes: 'Smooth pastel pebbles that circle the camera, mixed with floating crystal spikes.', bg: 'deep' },
  { key: 'jupiter', name: 'Marbled Jupiter', where: 'Giant fly-past wipe', notes: 'Lilac and cream bands swirled like clay, with a pink spot.', bg: 'deep' },
  { key: 'saturn', name: 'Saturn of sand', where: 'Ring-plane crossing', notes: 'Its rings are hourglass sand and thousands of tiny pebbles. The camera flies through them.', bg: 'deep' },
  { key: 'uranus', name: 'Glass Uranus', where: 'Outer edge', notes: 'Pale cyan glass with a clay core and a ring turned on its side.', bg: 'deep' },
  { key: 'neptune', name: 'Glass Neptune', where: 'Outer edge', notes: 'Deep blue glass with a lighter core.', bg: 'deep' },
  { key: 'orrery', name: 'The solar system', where: 'Finale and footer', notes: 'All eight planets on clean glowing orbits around a burning Sun with a thin gold halo. The outermost orbit carries the footer links.', bg: 'warm' }
];

export function makeProp(THREE, key, opt = {}) {
  init(THREE); const g = new T.Group();
  const add = (geo, mat, x = 0, y = 0, z = 0, p = g) => { const o = new T.Mesh(geo, mat); o.position.set(x, y, z); p.add(o); return o; };
  switch (key) {
    case 'pedestal': {
      g.add(baseProp(THREE, 'pedestal'));
      const geo = new T.CylinderGeometry(1.24, 2.15, 1.3, 120, 10, true), p = geo.attributes.position;
      for (let i = 0; i < p.count; i++) {
        const x = p.getX(i), y = p.getY(i), z = p.getZ(i), a = Math.atan2(z, x), yy = (y + 0.65) / 1.3;
        const f = 1 + Math.sin(a * 11 + Math.sin(a * 3) * 1.5) * 0.07 * (1 - yy);
        p.setXYZ(i, x * f, y + (yy < 0.05 ? Math.sin(a * 7) * 0.1 : 0), z * f);
      }
      geo.computeVertexNormals();
      const cl = add(geo, new T.MeshStandardMaterial({ color: 0xbfaeea, roughness: 0.92, side: T.DoubleSide }), 0, 0.22 - 0.65, 0); cl.name = 'cloth';
      break;
    }
    case 'airship': {
      const env = add(new T.SphereGeometry(1, 48, 32), M.clay(0xf6c4b4, 0.8)); env.scale.set(2.4, 1, 1);
      add(new T.TorusGeometry(1.0, 0.05, 8, 64), M.clay(0xe9a9a0), 0, 0, 0).rotation.y = Math.PI / 2;
      const gon = add(new T.BoxGeometry(0.9, 0.36, 0.42), M.clay(0xa99ad8, 0.8), 0, -1.25, 0);
      add(new T.CylinderGeometry(0.02, 0.02, 0.4, 6), M.clay(0xfff4f0), -0.3, -0.95, 0); add(new T.CylinderGeometry(0.02, 0.02, 0.4, 6), M.clay(0xfff4f0), 0.3, -0.95, 0);
      [[0, 0.7, 0, 0], [0, -0.7, 0, Math.PI], [0, 0, 0.7, Math.PI / 2], [0, 0, -0.7, -Math.PI / 2]].forEach(([x, y, z, r]) => { const f = add(new T.ConeGeometry(0.32, 0.7, 4), M.clay(0xe9a9a0), -2.2, y, z); f.rotation.set(r, 0, Math.PI / 2); f.scale.set(1, 1, 0.25); });
      const pr = add(new T.TorusGeometry(0.22, 0.03, 8, 32), M.gold(), 0.55, -1.25, 0); pr.rotation.y = Math.PI / 2; pr.name = 'prop';
      break;
    }
    case 'earth': {
      add(new T.SphereGeometry(1, 128, 64), new T.MeshBasicMaterial({ map: planetTex('earth'), color: 0xe6e0f2, fog: false }));
      add(new T.SphereGeometry(1.035, 96, 48), atmoMat(0xffc6e6, 0x9fd8ff, 2.6, 1.8));
      break;
    }
    case 'moon': {
      add(displace(new T.SphereGeometry(1, 96, 64), 0.035, 3.2), M.clay(0xdcd6ea, 0.95));
      for (let i = 0; i < 9; i++) { const c = new T.Mesh(new T.TorusGeometry(0.08 + rnd(i) * 0.1, 0.018, 8, 32), M.clay(0xcbc3df, 0.95)); orient(c, new T.Vector3(rnd(i + 5) - 0.5, rnd(i + 6) - 0.5, rnd(i + 7) - 0.2), 0.995); c.rotateX(Math.PI / 2); g.add(c); }
      const door = new T.Group(), mb = M.marble();
      add(new T.BoxGeometry(0.04, 0.38, 0.05), mb, -0.12, 0.19, 0, door); add(new T.BoxGeometry(0.04, 0.38, 0.05), mb, 0.12, 0.19, 0, door); add(new T.BoxGeometry(0.31, 0.045, 0.06), mb, 0, 0.395, 0, door);
      add(new T.PlaneGeometry(0.2, 0.36), new T.MeshBasicMaterial({ map: skyDoorTex(), side: T.DoubleSide, fog: false }), 0, 0.185, 0, door);
      orient(door, new T.Vector3(-0.55, 0.45, 0.7), 0.99); door.rotateY(-0.3); g.add(door);
      const lad = new T.Group(), lm = M.clay(0xf1e6d6, 0.8);
      add(new T.CylinderGeometry(0.008, 0.008, 0.75, 6), lm, -0.05, 0.375, 0, lad); add(new T.CylinderGeometry(0.008, 0.008, 0.75, 6), lm, 0.05, 0.375, 0, lad);
      for (let i = 0; i < 8; i++) add(new T.CylinderGeometry(0.006, 0.006, 0.1, 6), lm, 0, 0.06 + i * 0.09, 0, lad).rotation.z = Math.PI / 2;
      orient(lad, new T.Vector3(-0.8, 0.1, 0.55), 0.99); lad.rotateX(0.28); g.add(lad);
      break;
    }
    case 'mars': {
      add(displace(new T.SphereGeometry(1, 96, 64), 0.04, 2.4), M.clay(0xc97a5c, 0.95));
      [[0.4, 0.8, 0.45, 1], [0.15, 0.9, 0.4, 0.5], [0.6, 0.65, 0.4, 0.7], [-0.1, 0.95, 0.3, 0.35], [0.75, 0.5, 0.45, 0.9]].forEach(([x, y, z, h], i) => {
        const c = baseProp(THREE, 'column'); c.scale.set(0.016, 0.016 * h, 0.016); const w = new T.Group(); w.add(c); c.position.y = 7.6 * 0.016 * h; orient(w, new T.Vector3(x, y, z), 0.97); if (i === 3) w.rotateZ(1.4); g.add(w);
      });
      break;
    }
    case 'jupiter': { add(new T.SphereGeometry(1, 128, 64), new T.MeshStandardMaterial({ map: planetTex('jupiter'), roughness: 0.85 })); break; }
    case 'saturn': {
      add(new T.SphereGeometry(1, 96, 48), new T.MeshStandardMaterial({ map: planetTex('saturn'), roughness: 0.85 }));
      const ring = new T.Group(); ring.name = 'srings'; g.add(ring);
      if (opt.smooth) { const rg = new T.RingGeometry(1.4, 2.3, 160, 4), rp = rg.attributes.position, uv = rg.attributes.uv; for (let i = 0; i < rp.count; i++) { const d = Math.hypot(rp.getX(i), rp.getY(i)); uv.setXY(i, (d - 1.4) / 0.9, 0.5); } const c = document.createElement('canvas'); c.width = 256; c.height = 1; const cg = c.getContext('2d'), gr = cg.createLinearGradient(0, 0, 256, 0); gr.addColorStop(0, 'rgba(232,200,150,0.2)'); gr.addColorStop(0.25, 'rgba(240,210,160,0.85)'); gr.addColorStop(0.55, 'rgba(214,170,120,0.5)'); gr.addColorStop(0.62, 'rgba(214,170,120,0.1)'); gr.addColorStop(0.7, 'rgba(236,206,160,0.75)'); gr.addColorStop(1, 'rgba(236,206,160,0)'); cg.fillStyle = gr; cg.fillRect(0, 0, 256, 1); const tx = new T.CanvasTexture(c); tx.colorSpace = T.SRGBColorSpace; const m = new T.Mesh(rg, new T.MeshStandardMaterial({ map: tx, transparent: true, side: T.DoubleSide, roughness: 0.8, depthWrite: false })); m.rotation.x = -Math.PI / 2; ring.add(m); break; }
      const n = opt.mobile ? 3000 : 6500, a = new Float32Array(n * 3);
      for (let i = 0; i < n; i++) { const r = 1.45 + Math.pow(rnd(i + 11), 0.8) * 1.95, t = rnd(i + 12) * Math.PI * 2; a[i * 3] = Math.cos(t) * r; a[i * 3 + 1] = (rnd(i + 13) - 0.5) * 0.02; a[i * 3 + 2] = Math.sin(t) * r; }
      const geo = new T.BufferGeometry(); geo.setAttribute('position', new T.BufferAttribute(a, 3));
      const sand = new T.Points(geo, new T.PointsMaterial({ color: 0xe8b36e, size: opt.ps || 0.06, map: rtex(), transparent: true, depthWrite: false, blending: T.AdditiveBlending })); sand.name = 'sand'; ring.add(sand);
      const cols = [0xf3c9d6, 0xc9e6da, 0xd9d0f3, 0xf6e1c4, 0xe8b36e], gap = opt.gap;
      const pg = new T.SphereGeometry(1, 16, 12);
      for (let i = 0; i < (opt.mobile ? 50 : 110); i++) {
        const r = 1.5 + rnd(i + 40) * 1.85, t = rnd(i + 41) * Math.PI * 2, x = Math.cos(t) * r, z = Math.sin(t) * r;
        if (gap && Math.hypot(x - gap[0], z - gap[1]) < 0.35) continue;
        const s = add(pg, M.clay(cols[i % 5], 0.7), x, (rnd(i + 42) - 0.5) * 0.03, z, ring); s.scale.set(1, 0.65, 0.85).multiplyScalar(0.012 + rnd(i + 43) * 0.03);
      }
      break;
    }
    case 'uranus': {
      add(new T.SphereGeometry(1, 96, 48), M.glass(0xbff0f2, 1.6)); add(new T.SphereGeometry(0.45, 48, 32), M.clay(0xe6f7f4, 0.6));
      add(new T.TorusGeometry(1.5, 0.025, 8, 128), M.clay(0xe6f7f4, 0.5)).rotation.set(0.15, 0, 0.2);
      break;
    }
    case 'neptune': { add(new T.SphereGeometry(1, 96, 48), M.glass(0x6f8fe8, 1.6)); add(new T.SphereGeometry(0.5, 48, 32), M.clay(0xb6c8f6, 0.6)); break; }
    case 'hourglass': {
      g.add(baseProp(THREE, 'hourglass'));
      const rise = new T.Group(); rise.name = 'rise'; g.add(rise);
      for (let i = 0; i < 10; i++) add(new T.SphereGeometry(0.035, 10, 8), M.clay(0xd99a4e, 0.9), 0, 0, 0, rise);
      break;
    }
    case 'mercury': {
      add(displace(new T.SphereGeometry(1, 96, 64), 0.03, 3), M.clay(0xbdb6c8, 0.95));
      for (let i = 0; i < 12; i++) { const c = new T.Mesh(new T.TorusGeometry(0.07 + rnd(i + 30) * 0.1, 0.016, 8, 32), M.clay(0xa9a2b8, 0.95)); orient(c, new T.Vector3(rnd(i + 31) - 0.5, rnd(i + 32) - 0.5, rnd(i + 33) - 0.5), 0.995); c.rotateX(Math.PI / 2); g.add(c); }
      break;
    }
    case 'venus': { add(new T.SphereGeometry(1, 96, 48), new T.MeshStandardMaterial({ map: planetTex('venus'), roughness: 0.9 })); add(new T.SphereGeometry(1.03, 64, 32), atmoMat(0xffe2b8, 0xfff2dc, 2.4, 1.2)); break; }
    case 'satellite': {
      const foil = new T.MeshStandardMaterial({ color: 0xe8b866, metalness: 1, roughness: 0.38, flatShading: true });
      const body = add(displace(new T.BoxGeometry(1, 1.2, 1, 4, 4, 4), 0.025, 6), foil);
      add(new T.CylinderGeometry(0.42, 0.5, 0.3, 32), M.clay(0xf3eef6, 0.6), 0, 0.75, 0);
      add(new T.CylinderGeometry(0.5, 0.42, 0.18, 32), M.clay(0xd9d2e6, 0.6), 0, -0.69, 0);
      const pc = document.createElement('canvas'); pc.width = 128; pc.height = 64; const pg = pc.getContext('2d'); pg.fillStyle = '#2b3c8f'; pg.fillRect(0, 0, 128, 64); pg.strokeStyle = '#8fb0ff'; pg.lineWidth = 2; for (let x = 0; x <= 128; x += 16) { pg.beginPath(); pg.moveTo(x, 0); pg.lineTo(x, 64); pg.stroke(); } for (let y = 0; y <= 64; y += 16) { pg.beginPath(); pg.moveTo(0, y); pg.lineTo(128, y); pg.stroke(); }
      const pt = new T.CanvasTexture(pc); pt.colorSpace = T.SRGBColorSpace;
      const pm = new T.MeshStandardMaterial({ map: pt, metalness: 0.6, roughness: 0.25, emissive: 0x1a2a70, emissiveIntensity: 0.4 }), fm = M.clay(0xf3eef6, 0.5);
      [-1, 1].forEach(sd => { add(new T.CylinderGeometry(0.035, 0.035, 0.6, 10), fm, sd * 0.8, 0, 0).rotation.z = Math.PI / 2; const wing = new T.Group(); wing.name = 'wing'; wing.position.x = sd * 1.1; g.add(wing); add(new T.BoxGeometry(2.6, 0.04, 1.0), pm, sd * 1.3, 0, 0, wing); add(new T.BoxGeometry(2.66, 0.05, 0.05), fm, sd * 1.3, 0, 0.52, wing); add(new T.BoxGeometry(2.66, 0.05, 0.05), fm, sd * 1.3, 0, -0.52, wing); });
      const dish = new T.Group(); dish.position.set(0, 1.0, 0.25); dish.rotation.x = -0.7; g.add(dish);
      add(new T.SphereGeometry(0.62, 48, 16, 0, Math.PI * 2, 0, 0.9), new T.MeshStandardMaterial({ color: 0xf6f2fa, roughness: 0.4, side: T.DoubleSide }), 0, -0.4, 0, dish).rotation.x = Math.PI;
      add(new T.CylinderGeometry(0.02, 0.02, 0.55, 8), fm, 0, -0.1, 0, dish); add(new T.SphereGeometry(0.06, 16, 12), M.gold(), 0, 0.18, 0, dish);
      add(new T.SphereGeometry(0.07, 16, 12), new T.MeshStandardMaterial({ color: 0xff8fb0, emissive: 0xff6a9a, emissiveIntensity: 2.5 }), 0.3, -0.5, 0.52).name = 'blink';
      break;
    }
    case 'orrery': return orrery(opt);
    default: return baseProp(THREE, key, opt);
  }
  return g;
}

function orrery(opt) {
  const g = new T.Group(), tilt = new T.Group(); g.add(tilt); tilt.rotation.x = 0.32;
  const sun = new T.Group(); sun.name = 'sun'; tilt.add(sun);
  const core = new T.Mesh(new T.SphereGeometry(1.6, 96, 64), new T.MeshStandardMaterial({ color: 0xffd38a, emissive: 0xffa040, emissiveIntensity: 2.8, roughness: 0.6 })); sun.add(core);
  const spr = (c, s, o) => { const q = new T.Sprite(new T.SpriteMaterial({ map: rtex(), color: c, transparent: true, opacity: o, depthWrite: false, blending: T.AdditiveBlending })); q.scale.set(s, s, 1); sun.add(q); return q; };
  const glow = spr(0xffb060, 9, 0.85), corona = spr(0xff8a3a, 22, 0.35);
  const halo = new T.Mesh(new T.TorusGeometry(2.5, 0.045, 12, 256), M.gold()); halo.rotation.set(1.2, 0, 0.3); sun.add(halo);
  const orbit = (r, op, col = 0xffd9a8) => { const pts = []; for (let i = 0; i <= 512; i++) { const t = i / 512 * Math.PI * 2; pts.push(new T.Vector3(Math.sin(t) * r, 0, Math.cos(t) * r)); } const l = new T.Line(new T.BufferGeometry().setFromPoints(pts), new T.LineBasicMaterial({ color: col, transparent: true, opacity: op, depthWrite: false, blending: T.AdditiveBlending, fog: false })); tilt.add(l); return l; };
  const PL = [['mercury', 3.2, 0.3, 1.6], ['venus', 4.3, 0.42, 1.2], ['earth', 5.5, 0.46, 1], ['mars', 6.7, 0.36, 0.8], ['jupiter', 8.3, 1.0, 0.45], ['saturn', 9.9, 0.8, 0.36], ['uranus', 11.2, 0.55, 0.26], ['neptune', 12.3, 0.55, 0.2]];
  const planets = PL.map(([k, r, s, sp], i) => {
    orbit(r, 0.28);
    const p = makeProp(T, k, { smooth: true }); p.scale.setScalar(s * 1.3); if (k === 'saturn') p.rotation.z = 0.45; tilt.add(p);
    p.userData = { r, sp, ph: rnd(i + 900) * Math.PI * 2 }; return p;
  });
  const R = 13.4; orbit(R, 0.7, 0xffe2b8); orbit(R + 0.12, 0.25, 0xffe2b8);
  g.userData = {
    R, tilt,
    linkPoint: (a, v) => tilt.localToWorld(v.set(Math.sin(a) * R, 0.35, Math.cos(a) * R)),
    platePoint: v => g.localToWorld(v.set(0, -6.6, 5)),
    update: time => {
      planets.forEach(p => { const u = p.userData, a = u.ph + time * u.sp * 0.12; p.position.set(Math.sin(a) * u.r, 0, Math.cos(a) * u.r); p.rotation.y = time * 0.3; });
      halo.rotation.z = 0.3 + time * 0.2; glow.material.opacity = 0.8 + Math.sin(time * 1.4) * 0.08; corona.scale.setScalar(22 + Math.sin(time * 0.7) * 1.2);
    }
  };
  return g;
}

function constellation(width) {
  const W = 1400, H = 340, c = document.createElement('canvas'); c.width = W; c.height = H; const g = c.getContext('2d');
  g.fillStyle = '#fff'; g.strokeStyle = '#fff'; g.font = '250px "Instrument Serif", Georgia, serif'; g.textBaseline = 'alphabetic';
  const tw = g.measureText('abstain').width, total = 120 + tw, x0 = (W - total) / 2;
  g.lineWidth = 16; g.beginPath(); g.arc(x0 + 40, 205, 38, 0, Math.PI * 2); g.stroke(); g.fillText('abstain', x0 + 120, 250);
  const d = g.getImageData(0, 0, W, H).data, pts = [], step = 13;
  for (let y = 0; y < H; y += step) for (let x = 0; x < W; x += step) { const jx = x + ((y / step) % 2) * 4; if (d[(y * W + jx) * 4 + 3] > 200 && rnd(x * 3.1 + y * 7.7) > 0.45) pts.push([jx, y]); }
  const s = width / W, home = pts.map(([x, y]) => [(x - W / 2) * s, -(y - H / 2) * s, 0]);
  const pairs = [];
  home.forEach((p, i) => {
    const near = home.map((q, j) => [j, Math.hypot(p[0] - q[0], p[1] - q[1])]).filter(([j, dd]) => j > i && dd < 22 * s).sort((a, b) => a[1] - b[1]).slice(0, 2);
    near.forEach(([j]) => pairs.push(i, j));
  });
  const far = home.map((p, i) => [p[0] * 1.8 + (rnd(i + 500) - 0.5) * width * 0.8, p[1] * 3 + (rnd(i + 501) - 0.5) * width * 0.5, (rnd(i + 502) - 0.5) * 12]);
  const grp = new T.Group();
  const pg = new T.BufferGeometry(); pg.setAttribute('position', new T.BufferAttribute(new Float32Array(home.length * 3), 3));
  const stars = new T.Points(pg, new T.PointsMaterial({ color: 0xfff1d6, size: 0.32, map: rtex(), transparent: true, depthWrite: false, blending: T.AdditiveBlending, fog: false }));
  const bg = new T.BufferGeometry(); const bi = home.map((_, i) => i).filter(i => i % 7 === 0); bg.setAttribute('position', new T.BufferAttribute(new Float32Array(bi.length * 3), 3));
  const bright = new T.Points(bg, new T.PointsMaterial({ color: 0xffd9a0, size: 0.75, map: rtex(), transparent: true, depthWrite: false, blending: T.AdditiveBlending, fog: false }));
  const lg = new T.BufferGeometry(); lg.setAttribute('position', new T.BufferAttribute(new Float32Array(pairs.length * 3), 3));
  const lines = new T.LineSegments(lg, new T.LineBasicMaterial({ color: 0xffe2b8, transparent: true, opacity: 0, depthWrite: false, blending: T.AdditiveBlending, fog: false }));
  const tc = document.createElement('canvas'); tc.width = W; tc.height = H; const tg = tc.getContext('2d');
  tg.font = g.font; tg.textBaseline = 'alphabetic'; tg.shadowColor = 'rgba(255,200,130,0.9)'; tg.shadowBlur = 28; tg.fillStyle = '#fff6e6'; tg.strokeStyle = '#fff6e6'; tg.lineWidth = 10;
  tg.beginPath(); tg.arc(x0 + 40, 205, 38, 0, Math.PI * 2); tg.stroke(); tg.fillText('abstain', x0 + 120, 250); tg.shadowBlur = 0; tg.fillText('abstain', x0 + 120, 250);
  const tt = new T.CanvasTexture(tc); tt.colorSpace = T.SRGBColorSpace;
  const word = new T.Mesh(new T.PlaneGeometry(width, width * H / W), new T.MeshBasicMaterial({ map: tt, transparent: true, opacity: 0, depthWrite: false, fog: false, toneMapped: false }));
  grp.add(word, lines, stars, bright);
  let last = -1;
  grp.userData.update = (cf, time) => {
    stars.material.opacity = sm(0, 0.35, cf); bright.material.opacity = sm(0.2, 0.6, cf) * (0.75 + Math.sin(time * 1.3) * 0.25); lines.material.opacity = sm(0.55, 1, cf) * 0.35; word.material.opacity = sm(0.6, 1, cf);
    if (Math.abs(cf - last) < 0.0005) return; last = cf;
    const e = 1 - Math.pow(1 - cf, 3), sp = pg.attributes.position.array, cur = [];
    home.forEach((h, i) => { const f = far[i], x = f[0] + (h[0] - f[0]) * e, y = f[1] + (h[1] - f[1]) * e, z = f[2] + (h[2] - f[2]) * e; sp[i * 3] = x; sp[i * 3 + 1] = y; sp[i * 3 + 2] = z; cur.push([x, y, z]); });
    pg.attributes.position.needsUpdate = true;
    const ba = bg.attributes.position.array; bi.forEach((i, k) => { ba[k * 3] = cur[i][0]; ba[k * 3 + 1] = cur[i][1]; ba[k * 3 + 2] = cur[i][2]; }); bg.attributes.position.needsUpdate = true;
    const la = lg.attributes.position.array; pairs.forEach((i, k) => { la[k * 3] = cur[i][0]; la[k * 3 + 1] = cur[i][1]; la[k * 3 + 2] = cur[i][2]; }); lg.attributes.position.needsUpdate = true;
  };
  return grp;
}

const PAL = {
  dusk: { bg: 0x4a3f7d, fog: 0x5c4c8e, d: 0.02, hs: 0xb8a8f2, hg: 0x3a2848, hi: 1.1, kc: 0xffc6aa, ki: 2.2, ex: 1.0 },
  pastel: { bg: 0xf3dce6, fog: 0xf6e3ea, d: 0.011, hs: 0xfff4f8, hg: 0xc7e5d8, hi: 1.6, kc: 0xfff1e6, ki: 2.4, ex: 1.02 },
  edge: { bg: 0x6f5cb0, fog: 0x7a66b8, d: 0.006, hs: 0xd8c8ff, hg: 0x30285a, hi: 1.0, kc: 0xffe6f0, ki: 2.0, ex: 1.0 },
  space: { bg: 0x0b0f33, fog: 0x0b0f33, d: 0.0042, hs: 0x7f8cf2, hg: 0x1a1440, hi: 0.9, kc: 0xfff2e4, ki: 2.5, ex: 1.05 },
  warm: { bg: 0x120c2c, fog: 0x120c2c, d: 0.002, hs: 0xffc58a, hg: 0x2a1840, hi: 0.85, kc: 0xffd29a, ki: 2.2, ex: 1.06 }
};
export const STOPS_T = [0, 0.12, 0.2, 0.33, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.72, 0.91, 1];

export function buildWorld(THREE, renderer, opts = {}) {
  init(THREE); const mobile = !!opts.mobile;
  const scene = new T.Scene(); scene.environment = makeEnv(THREE, renderer);
  scene.background = new T.Color(PAL.dusk.bg); scene.fog = new T.FogExp2(PAL.dusk.fog, PAL.dusk.d);
  const hemi = new T.HemisphereLight(0xffffff, 0x444444, 1); scene.add(hemi);
  const key = new T.DirectionalLight(0xffffff, 2); key.position.set(5, 10, 6); scene.add(key);
  const key2 = new T.DirectionalLight(0xffffff, 0.6); key2.position.set(-6, 3, -8); scene.add(key2);
  const ground = new T.Group(), sky = new T.Group(), space = new T.Group(); scene.add(ground, sky, space);
  const put = (o, p, x, y, z, s = 1) => { o.position.set(x, y, z); o.scale.setScalar(s); p.add(o); return o; };
  const sprite = (p, color, op, sc, x, y, z, addB = false) => { const s = new T.Sprite(new T.SpriteMaterial({ map: rtex(), color, transparent: true, opacity: op, depthWrite: false, blending: addB ? T.AdditiveBlending : T.NormalBlending })); s.scale.set(sc, sc, 1); s.position.set(x, y, z); p.add(s); return s; };
  const pts = (p, n, color, size, fn, addB = false) => { const a = new Float32Array(n * 3); for (let i = 0; i < n; i++) { const q = fn(i); a[i * 3] = q[0]; a[i * 3 + 1] = q[1]; a[i * 3 + 2] = q[2]; } const geo = new T.BufferGeometry(); geo.setAttribute('position', new T.BufferAttribute(a, 3)); const o = new T.Points(geo, new T.PointsMaterial({ color, size, map: rtex(), transparent: true, depthWrite: false, blending: addB ? T.AdditiveBlending : T.NormalBlending })); p.add(o); return o; };

  // 1 earth at dusk
  const ped = put(makeProp(T, 'pedestal'), ground, 0, 0, 0);
  const pearl = put(makeProp(T, 'pearl'), ground, 0, 1.42, 0);
  const sea = new T.Mesh(new T.PlaneGeometry(600, 600), new T.MeshStandardMaterial({ color: 0xf2b6c8, roughness: 0.26, metalness: 0.1 })); sea.rotation.x = -Math.PI / 2; sea.position.y = -2.4; ground.add(sea);
  [[-18, -7, -30, 9], [15, -8, -40, 11], [-5, -9, -62, 13], [30, -7, -22, 8], [-32, -7, -14, 9], [46, -9, -70, 16], [-48, -10, -72, 17]].forEach(([x, y, z, r], i) => { const h = new T.Mesh(displace(new T.SphereGeometry(r, 64, 32), 0.06, 0.12 + i * 0.01), M.clay(i % 2 ? 0x9b8ad0 : 0x8676bf, 0.95)); h.position.set(x, y, z); h.scale.y = 0.55; ground.add(h); });
  const duskG = sprite(ground, 0xffa6b8, 0.5, 90, 0, -4, -70);
  const mist = [];
  for (let i = 0; i < 14; i++) { const a = i / 14 * Math.PI * 2; mist.push(sprite(ground, 0xe2d8ff, 0.22, 6 + rnd(i) * 5, Math.cos(a) * (4 + rnd(i + 5) * 5), -1.8 + rnd(i + 9) * 1.2, Math.sin(a) * (4 + rnd(i + 5) * 5) - 2)); }
  const starG = new T.Group(); scene.add(starG);
  const stars = pts(starG, mobile ? 900 : 1800, 0xffffff, 1.4, i => { const u = rnd(i) * Math.PI * 2, v = Math.acos(rnd(i + 999) * 2 - 1), r = 320 + rnd(i + 77) * 100; return [Math.cos(u) * Math.sin(v) * r, Math.cos(v) * r, Math.sin(u) * Math.sin(v) * r]; }, true);
  stars.material.fog = false;

  // 2-3 clouds and stratosphere
  const clouds = [];
  for (let i = 0; i < (mobile ? 16 : 30); i++) { const side = i % 2 ? 1 : -1; const c = put(makeProp(T, 'cloud'), sky, side * (3 + rnd(i + 60) * 30), 14 + rnd(i + 61) * 11, 12 - rnd(i + 62) * 60, 1.4 + rnd(i + 63) * 1.8); c.userData.ph = rnd(i + 64) * 6; clouds.push(c); }
  for (let i = 0; i < (mobile ? 14 : 26); i++) { const c = put(makeProp(T, 'cloud'), sky, (rnd(i + 160) - 0.5) * 90, 22 + rnd(i + 161) * 4, -20 - rnd(i + 162) * 110, 2 + rnd(i + 163) * 2.5); c.userData.ph = rnd(i + 164) * 6; clouds.push(c); }
  put(makeProp(T, 'column'), sky, 2.4, 30, -30);
  put(makeProp(T, 'column'), sky, 14, 31, -52, 1.3);
  put(makeProp(T, 'column'), sky, -20, 30, -38, 1.1);
  put(makeProp(T, 'column'), sky, 9, 29, -96, 1.2);
  const upside = put(makeProp(T, 'column'), sky, -12, 40, -76, 0.9); upside.rotation.set(0.2, 0, Math.PI);
  const ship = put(makeProp(T, 'airship'), sky, -10, 41, -42, 1.1); ship.rotation.y = 0.5;
  const samples = put(makeProp(T, 'samples'), sky, 0, 35.3, -20);
  samples.children.forEach((s, i) => { s.userData.home = s.position.clone(); s.userData.far = new T.Vector3((rnd(i + 80) - 0.5) * 7, (rnd(i + 81) - 0.5) * 4, (rnd(i + 82) - 0.5) * 3); });
  const IX = 2, IY = 33, IZ = -60;
  put(makeProp(T, 'island'), sky, IX, IY, IZ);
  const sig = [['ring', -1.5, 1.75, -0.2], ['mirror', -0.3, 1.95, -0.6], ['book', 0.9, 1.35, 0.2], ['crystal', 1.9, 1.8, -0.4]].map(([k, x, y, z], i) => { const o = put(makeProp(T, k), sky, IX + x, IY + y, IZ + z); o.userData.y = IY + y; o.userData.ph = i; return o; });
  sig[2].rotation.x = 0.5;
  for (let i = 0; i < 4; i++) { const s = put(makeProp(T, 'spire'), sky, IX + (i - 1.5) * 1.5, IY - 2.6 - (i % 2) * 0.6, IZ + (i % 2 ? 0.8 : -0.6), 0.32 + (i % 2) * 0.1); s.rotation.y = i; }
  [[-11, 37, -50, 0.5], [13, 39, -82, 0.4], [-6, 42, -100, 0.3]].forEach(([x, y, z, s]) => put(makeProp(T, 'island'), sky, x, y, z, s));
  const petals = pts(sky, mobile ? 220 : 420, 0xffb7cf, 0.12, i => [(rnd(i + 200) - 0.5) * 40, 27 + rnd(i + 201) * 16, 4 - rnd(i + 202) * 80]);

  // 4 atmosphere, 5 moon
  const earth = put(makeProp(T, 'earth'), space, 0, -112, -170, 150); earth.rotation.set(0.3, 1.2, 0);
  const moon = put(makeProp(T, 'moon'), space, 9.5, 93, -152, 6); moon.rotation.y = -0.4;
  const hg = put(makeProp(T, 'satellite'), space, 4.5, 89.6, -196, 0.9); hg.rotation.set(0.25, -0.6, 0.15);
  const blink = hg.getObjectByName('blink');
  // 6 inner planets
  const ox = mobile ? 1.1 : 2;
  const STOP_PLANETS = ['mercury', 'venus', 'earth', 'mars', 'jupiter', 'saturn'];
  const orbs = STOP_PLANETS.map((pk, k) => { const o = put(makeProp(T, pk, { ps: 0.03, mobile }), space, (k % 2 ? 1 : -1) * ox, 90, -205 - k * 14); o.rotation.z = pk === 'saturn' ? 0.35 : 0.15; o.userData.base = o.position.clone(); return o; });
  const sparks = pts(space, mobile ? 260 : 520, 0x9fe3ff, 0.08, i => [(rnd(i + 400) - 0.5) * 34, 82 + rnd(i + 401) * 16, -180 - rnd(i + 402) * 120], true);
  // 7 asteroid belt
  const BZ = -315, BY = 90;
  const pebbles = []; for (let i = 0; i < 10; i++) { const p = makeProp(T, 'pebble', { i }); p.userData.a = i / 10 * Math.PI * 2; space.add(p); pebbles.push(p); }
  const belt = [];
  for (let i = 0; i < (mobile ? 22 : 46); i++) {
    let x = (rnd(i + 600) - 0.5) * 50, y = BY + (rnd(i + 601) - 0.5) * 18; const z = -282 - rnd(i + 602) * 70;
    if (Math.abs(x) < 4 && Math.abs(y - 90.5) < 3.5) x += x < 0 ? -6 : 6;
    const o = i % 5 === 4 ? makeProp(T, 'spire') : makeProp(T, 'pebble', { i });
    put(o, space, x, y, z, i % 5 === 4 ? 0.22 : 0.5 + rnd(i + 603) * 1.1); o.rotation.set(rnd(i + 604) * 6, rnd(i + 605) * 6, rnd(i + 606) * 6); o.userData.b = o.position.clone(); o.userData.ph = rnd(i + 607) * 6; belt.push(o);
  }
  // 8 gas giants
  const jup = put(makeProp(T, 'jupiter'), space, 29, 93, -384, 24); jup.rotation.z = 0.08;
  const SX = -18, SY = 88, SZ = -440, SR = 7;
  const sat = put(makeProp(T, 'saturn', { mobile, gap: [(0 - SX) / SR, 0], ps: 0.09 }), space, SX, SY, SZ, SR);
  const satRing = sat.getObjectByName('sand');
  // 9 outer edge, finale
  const ura = put(makeProp(T, 'uranus'), space, 14, 81, -492, 4);
  const nep = put(makeProp(T, 'neptune'), space, -13, 78, -515, 4.5);
  const OC = new T.Vector3(0, 72, -580);
  const orr = put(makeProp(T, 'orrery'), space, OC.x, OC.y, OC.z);
  const con = constellation(mobile ? 20 : 26); con.position.set(0, mobile ? 88 : 85.5, OC.z - 2); space.add(con);
  const warmL = new T.PointLight(0xffa04d, 0, 90, 1.4); warmL.position.copy(OC); scene.add(warmL);

  // camera keyframes: [t, pos, look, isStop]
  const V = (x, y, z) => new T.Vector3(x, y, z), fz = mobile ? 9.5 : 8.4;
  const K = [[0, V(0, 1.5, mobile ? 11 : 8.5), V(0, 1.3, 0), 1], [0.035, V(0, 6, 6.5), V(0, 9.5, -4), 0], [0.075, V(0, 21, 1), V(0, 30, -14), 0],
    [0.12, V(0, 34.5, -6), V(0, 35.3, -28), 1], [0.2, V(-2.5, 35.6, -46), V(-0.6, 34.4, -60), 1],
    [0.245, V(0, 62, -86), V(0, 47, -170), 0], [0.285, V(0, 90, -134), V(1, 90, -170), 0], [0.33, V(0, 91, -178), V(3, 89.4, -195), 1]];
  orbs.forEach((o, k) => K.push([STOPS_T[4 + k], V(o.position.x * 0.3, 90.5, o.position.z + fz), V(o.position.x * 0.85, 89.4, o.position.z), 1]));
  K.push([0.72, V(0, 90.6, -305), V(0, 90, -323), 1], [0.77, V(-1, 93, -376), V(9, 92.5, -406), 0], [0.815, V(0, SY, SZ), V(0, 84.5, -470), 0], [0.855, V(0, 80, -505), V(0, 76, -560), 0],
    [0.91, mobile ? V(-2, 82, -530) : V(-6, 80, -548), mobile ? V(-1, 73, -580) : V(-9, 72.5, -580), 1], [1, mobile ? V(0, 77, -516) : V(0, 75, -534), V(0, mobile ? 78 : 76.5, -580), 1]);
  const pc = new T.CatmullRomCurve3(K.map(k => k[1]), false, 'centripetal'), lc = new T.CatmullRomCurve3(K.map(k => k[2]), false, 'centripetal'), NK = K.length;
  function cameraAt(t) {
    let j = 0; while (j < NK - 2 && t >= K[j + 1][0]) j++;
    let f = (t - K[j][0]) / (K[j + 1][0] - K[j][0]); f = Math.max(0, Math.min(1, f));
    const a = K[j][3], b = K[j + 1][3];
    const e = a && b ? f * f * f * (f * (f * 6 - 15) + 10) : a ? 2 * f * f - f * f * f : b ? 1 - (2 * (1 - f) * (1 - f) - Math.pow(1 - f, 3)) : f;
    const u = (j + e) / (NK - 1);
    return { pos: pc.getPoint(u), look: lc.getPoint(u) };
  }

  const C = k => new T.Color(k), tmp = new T.Color();
  const pal = Object.fromEntries(Object.entries(PAL).map(([k, v]) => [k, { ...v, bg: C(v.bg), fog: C(v.fog), hs: C(v.hs), hg: C(v.hg), kc: C(v.kc) }]));
  const mix = (field, w) => { tmp.setRGB(0, 0, 0); for (const k in w) { const c = pal[k][field]; tmp.r += c.r * w[k]; tmp.g += c.g * w[k]; tmp.b += c.b * w[k]; } return tmp; };
  const mixN = (field, w) => { let s = 0; for (const k in w) s += pal[k][field] * w[k]; return s; };

  function update({ t, time, cam, orbProx = [], foot = 0 }) {
    const y = cam.position.y, z = cam.position.z;
    const dk = 1 - sm(6, 18, y), sp = sm(40, 72, y), wm = sp * sm(-500, -548, z);
    const w = { dusk: dk, pastel: (1 - dk) * (1 - sp), edge: sm(36, 50, y) * (1 - sm(54, 76, y)) * 1.6, space: sp * (1 - wm) * (1 - dk), warm: wm };
    let s = 0; for (const k in w) s += w[k]; for (const k in w) w[k] /= s || 1;
    scene.background.copy(mix('bg', w)); scene.fog.color.copy(mix('fog', w)); scene.fog.density = mixN('d', w);
    hemi.color.copy(mix('hs', w)); hemi.groundColor.copy(mix('hg', w)); hemi.intensity = mixN('hi', w);
    key.color.copy(mix('kc', w)); key.intensity = mixN('ki', w); renderer.toneMappingExposure = mixN('ex', w);
    warmL.intensity = w.warm * 70;
    ground.visible = y < 32; sky.visible = y < 72 && z > -150; earth.visible = y > 44;
    starG.position.copy(cam.position); stars.material.opacity = Math.min(1, w.dusk * 0.55 + sm(52, 80, y));
    duskG.material.opacity = 0.5 * w.dusk;
    mist.forEach((m, i) => { m.position.x += Math.sin(time * 0.2 + i) * 0.002; });
    pearl.rotation.y = time * 0.25; pearl.position.y = 1.42 + Math.sin(time * 0.8) * 0.05;
    const ring = pearl.getObjectByName('ring'); if (ring) ring.rotation.z = 0.3 + time * 0.35;
    ped.position.y = Math.sin(time * 0.8 + 0.4) * 0.04;
    const c = sm(0.075, 0.115, t);
    samples.children.forEach((q, i) => { q.position.copy(q.userData.far).lerp(q.userData.home, c); q.position.y += Math.sin(time * 1.2 + i) * 0.06 * (1 - c * 0.7); });
    samples.rotation.z = time * 0.1 * c;
    clouds.forEach(cl => { cl.position.y += Math.sin(time * 0.3 + cl.userData.ph) * 0.003; });
    sig.forEach(o => { o.position.y = o.userData.y + Math.sin(time * 0.9 + o.userData.ph) * 0.08; o.rotation.y = time * 0.3 + o.userData.ph; });
    ship.position.x = -10 + Math.sin(time * 0.05) * 5; ship.position.y = 41 + Math.sin(time * 0.6) * 0.2; const pr = ship.getObjectByName('prop'); if (pr) pr.rotation.x = time * 4;
    petals.position.y = -((time * 0.15) % 2);
    earth.rotation.y = 1.2 + time * 0.004;
    moon.rotation.y = -0.4 + Math.sin(time * 0.05) * 0.05;
    hg.rotation.y = -0.6 + Math.sin(time * 0.15) * 0.5; hg.rotation.z = 0.15 + Math.sin(time * 0.2) * 0.05; hg.position.y = 89.6 + Math.sin(time * 0.9) * 0.08;
    if (blink) blink.material.emissiveIntensity = 0.4 + (Math.sin(time * 2.4) > 0.6 ? 3 : 0);
    orbs.forEach((o, k) => { const p = orbProx[k] || 0; o.scale.setScalar(0.72 + 0.28 * p); o.position.y = o.userData.base.y + Math.sin(time * 0.8 + k) * 0.15; o.rotation.y = time * 0.12 + k; });
    sparks.position.y = Math.sin(time * 0.2) * 0.3;
    pebbles.forEach((p, i) => { const a = p.userData.a + time * 0.06; p.position.set(Math.cos(a) * 7.5, BY + Math.sin(time * 0.7 + i) * 0.35 + (i % 2 ? 2.6 : -2.4), BZ + Math.sin(a) * 7.5); p.scale.setScalar(0.75); p.rotation.set(time * 0.2 + i, time * 0.15, 0); });
    belt.forEach((o, i) => { o.position.y = o.userData.b.y + Math.sin(time * 0.3 + o.userData.ph) * 0.4; o.rotation.x += 0.0015; o.rotation.y += 0.001; });
    const fade = (o, near, far) => { const d = o.position.distanceTo(cam.position), k = 1 - sm(near, far, d); o.visible = k > 0.01; o.traverse(m => { if (m.material && !m.material.transmission && !m.material.isShaderMaterial) { if (m.material.userData.op === undefined) { m.material.userData.op = m.material.opacity; m.material.transparent = true; } m.material.opacity = m.material.userData.op * k; m.material.depthWrite = k > 0.98; } }); };
    fade(jup, 120, 175); fade(sat, 90, 140); fade(ura, 70, 110); fade(nep, 70, 110); fade(orr, 110, 160);
    jup.rotation.y = time * 0.025;
    if (satRing) satRing.rotation.y = time * 0.01;
    ura.rotation.y = time * 0.05; nep.rotation.y = -time * 0.04;
    orr.userData.update(time);
    con.userData.update(foot, time); con.visible = foot > 0.001;
    return { ...w, lum: scene.background.r * 0.3 + scene.background.g * 0.59 + scene.background.b * 0.11 };
  }
  return { scene, update, orbs, cameraAt, orrery: orr };
}
