// Draws a recorded flight. World axes: x east, y up, z south.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const $ = id => document.getElementById(id);
const bytes = s => Uint8Array.from(atob(s), c => c.charCodeAt(0));
const at = (n, e, h) => new THREE.Vector3(e, h, -n);
const TRACK = 0x1b64be, DET = 0xe8590c;
const COLOR = { grass: '#8fa76b', field: '#b9b071', forest: '#4f6f47', rock: '#9a948a', snow: '#f4f6f7', water: '#6f9fb8', sand: '#d8c99b',
  road: '#8fa76b', paved: '#70757a', town: '#b7aea3', soil: '#a58b68' };

const res = await fetch('./data/mission.json.gz');
if (!res.ok) { $('note').textContent = 'No recorded flight. Run: python -m radar.mission'; throw new Error('no data'); }
const M = await res.json(), F = M.frames, last = F.length - 1;
$('note').textContent = '';

const renderer = new THREE.WebGLRenderer({ canvas: $('world'), antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
const scene = new THREE.Scene();
scene.background = new THREE.Color('#cfd8dc');
scene.fog = new THREE.Fog('#cfd8dc', 5000, 11000);
const camera = new THREE.PerspectiveCamera(50, 1, 5, 20000);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true; controls.maxPolarAngle = 1.5;
scene.add(new THREE.HemisphereLight('#ffffff', '#8a8f80', 1.7));
const sun = new THREE.DirectionalLight('#fff4e0', 2.2); sun.position.set(-3000, 2600, 2000); scene.add(sun);

// ---- terrain
const T = M.terrain, N = T.n, step = 2 * T.half / (N - 1);
const ground = new Int16Array(bytes(T.ground).buffer), canopy = bytes(T.canopy), surface = bytes(T.surface), variant = bytes(T.variant);
function height(n, e) {
  const i = Math.min(Math.max((n + T.half) / step, 0), N - 1.001), j = Math.min(Math.max((e + T.half) / step, 0), N - 1.001);
  const a = i | 0, b = j | 0, x = i - a, y = j - b, g = (p, q) => ground[p * N + q] / 10;
  return (g(a, b) * (1 - x) + g(a + 1, b) * x) * (1 - y) + (g(a, b + 1) * (1 - x) + g(a + 1, b + 1) * x) * y;
}
{
  const pos = new Float32Array(N * N * 3), col = new Float32Array(N * N * 3), idx = [], c = new THREE.Color();
  for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
    const k = i * N + j;
    pos.set([j * step - T.half, (ground[k] + canopy[k]) / 10, T.half - i * step], 3 * k);
    c.set(COLOR[T.names[surface[k]]]).offsetHSL(0, 0, T.names[surface[k]] === 'field' ? (variant[k] % 5 - 2) * 0.025 : 0);
    col.set([c.r, c.g, c.b], 3 * k);
    if (i && j) idx.push(k - N - 1, k - N, k - 1, k - 1, k - N, k);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3)); g.setAttribute('color', new THREE.BufferAttribute(col, 3));
  g.setIndex(idx); g.computeVertexNormals();
  scene.add(new THREE.Mesh(g, new THREE.MeshLambertMaterial({ vertexColors: true, side: THREE.DoubleSide })));
  const b = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshLambertMaterial({ color: '#d9d2c7' }), M.buildings.length);
  const m = new THREE.Matrix4(), q = new THREE.Quaternion();
  M.buildings.forEach(([n, e, top, sn, se, sh], i) => b.setMatrixAt(i, m.compose(at(n, e, top - sh / 2), q, new THREE.Vector3(se, sh, sn))));
  scene.add(b);
}

// ---- roads, drawn wider than life
for (const { points, width } of M.roads) {
  const v = [], ix = [];
  const line = []; points.forEach((p, i) => { if (!i) return line.push(p); const a = points[i - 1], m = Math.ceil(Math.hypot(p[0] - a[0], p[1] - a[1]) / 15); for (let k = 1; k <= m; k++) line.push([a[0] + (p[0] - a[0]) * k / m, a[1] + (p[1] - a[1]) * k / m]); });
  line.forEach((p, i) => {
    const a = line[Math.max(i - 1, 0)], b = line[Math.min(i + 1, line.length - 1)], L = Math.hypot(b[0] - a[0], b[1] - a[1]), w = width;
    for (const s of [-w, w]) { const n = p[0] - (b[1] - a[1]) / L * s, e = p[1] + (b[0] - a[0]) / L * s; v.push(e, height(n, e) + 3, -n); }
    if (i) { const k = 2 * i; ix.push(k - 2, k - 1, k, k - 1, k + 1, k); }
  });
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(v, 3)); g.setIndex(ix);
  scene.add(new THREE.Mesh(g, new THREE.MeshBasicMaterial({ color: '#5d6064', side: THREE.DoubleSide })));
}

// ---- aircraft: a simple Aerosonde-like shape, drawn about 25 times life size so it can be seen
const plane = new THREE.Group();
{
  const mat = new THREE.MeshLambertMaterial({ color: '#f2f2ee' }), box = (x, y, z, ...p) => { const m = new THREE.Mesh(new THREE.BoxGeometry(x, y, z), mat); m.position.set(...p); plane.add(m); };
  box(1.5, .22, .22, 0, 0, 0); box(.25, .04, 2.9, .05, .12, 0); box(1.1, .04, .04, -.9, .05, .35); box(1.1, .04, .04, -.9, .05, -.35); box(.18, .03, .8, -1.4, .2, 0);
  const a = new THREE.Mesh(new THREE.BoxGeometry(.5, .16, .03), new THREE.MeshLambertMaterial({ color: TRACK })); a.position.set(.1, -.02, .13); plane.add(a);
  plane.scale.setScalar(25); scene.add(plane);
}
const path = new THREE.Line(new THREE.BufferGeometry().setFromPoints(F.map(f => at(f.p[0], f.p[1], -f.p[2]))), new THREE.LineBasicMaterial({ color: '#ffffff' }));
scene.add(path);

// ---- beam footprint, draped over the ground
const BN = 40, beamGeo = new THREE.BufferGeometry();
beamGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array((BN + 1) * 6), 3));
{ const ix = []; for (let i = 0; i < BN; i++) { const k = 2 * i; ix.push(k, k + 1, k + 2, k + 1, k + 3, k + 2); } beamGeo.setIndex(ix); }
const beam = new THREE.Mesh(beamGeo, new THREE.MeshBasicMaterial({ color: TRACK, transparent: true, opacity: .28, side: THREE.DoubleSide, depthWrite: false, depthTest: false }));
beam.frustumCulled = false; scene.add(beam);
function drape(p, nose, right, u0) {
  const P = beamGeo.attributes.position;
  for (let i = 0; i <= BN; i++) for (const s of [0, 1]) {
    const r = M.ranges[0] + (M.ranges[1] - M.ranges[0]) * i / BN, u = u0 + (s ? .055 : -.055), w = Math.sqrt(1 - u * u);
    const dn = nose[0] * u + right[0] * w, de = nose[1] * u + right[1] * w, k = Math.hypot(dn, de), g = Math.sqrt(Math.max(r * r - 350 * 350, 1));
    const n = p[0] + dn / k * g, e = p[1] + de / k * g, out = Math.abs(n) > T.half || Math.abs(e) > T.half;
    P.setXYZ(2 * i + s, e, (out ? 0 : height(n, e)) + 8, -n);
  }
  P.needsUpdate = true;
}

// ---- markers: constant size on screen
function dot(draw, px) {
  const c = document.createElement('canvas'); c.width = c.height = 64; draw(c.getContext('2d'));
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace;
  return () => { const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: t, sizeAttenuation: false, depthTest: false, transparent: true })); s.userData.px = px; s.renderOrder = 5; scene.add(s); return s; };
}
const disc = (fill, edge, r = 22, w = 9) => g => { g.beginPath(); g.arc(32, 32, r, 0, 7); g.fillStyle = fill; g.fill(); if (edge) { g.lineWidth = w; g.strokeStyle = edge; g.stroke(); } };
const ring = g => { for (const [w, c] of [[11, '#ffffff'], [5, '#1d2226']]) { g.beginPath(); g.arc(32, 32, 24, 0, 7); g.lineWidth = w; g.strokeStyle = c; g.stroke(); } };
const pool = make => { const all = []; return { begin() { this.n = 0; }, put(v) { const s = all[this.n] ??= make(); this.n++; s.visible = true; s.position.copy(v); return s; }, end() { for (let i = this.n; i < all.length; i++) all[i].visible = false; }, all }; };
const cars = pool(dot(ring, 30)), hidden = pool(dot(disc('#9aa3a8', null, 18), 10));
const dets = pool(dot(disc('#e8590c', null, 20), 9)), tracks = pool(dot(disc('#1b64be', '#ffffff', 22, 6), 17));
const trails = new Map(), trailMat = new THREE.LineBasicMaterial({ color: TRACK, depthTest: false, transparent: true });
for (const f of F) for (const [id] of f.tracks) if (!trails.has(id)) {
  const pts = []; F.forEach((g, t) => { const k = g.tracks.find(x => x[0] === id); if (k) pts.push([t, at(k[1], k[2], k[5] + 6)]); });
  const l = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts.map(p => p[1])), trailMat); l.renderOrder = 4; l.userData.t = pts.map(p => p[0]); scene.add(l); trails.set(id, l);
}

// ---- range-speed maps
const ramp = Array.from({ length: 256 }, (_, v) => { const s = [[255, 255, 255], [182, 213, 248], [37, 125, 224], [14, 61, 126]], x = v / 255 * 3, i = Math.min(2, x | 0), f = x - i; return s[i].map((a, k) => a + (s[i + 1][k] - a) * f); });
const [MH, MW] = M.map_shape, small = new OffscreenCanvas(MW, MH), sg = small.getContext('2d');
const dist = (f, c) => Math.hypot(f.p[0] - c[0], f.p[1] - c[1], -f.p[2] - c[2]);
function drawMap(cv, data, k) {
  const im = sg.createImageData(MW, MH);
  for (let y = 0; y < MH; y++) for (let x = 0; x < MW; x++) { const c = ramp[data[(MH - 1 - y) * MW + x]], o = 4 * (y * MW + x); im.data[o] = c[0]; im.data[o + 1] = c[1]; im.data[o + 2] = c[2]; im.data[o + 3] = 255; }
  sg.putImageData(im, 0, 0);
  const d = Math.min(devicePixelRatio, 2), w = cv.clientWidth * d, h = cv.clientHeight * d; cv.width = w; cv.height = h;
  const g = cv.getContext('2d'); g.imageSmoothingEnabled = false; g.drawImage(small, 0, 0, w, h);
  if (document.body.classList.contains('notruth')) return;
  const f = F[k], a = F[Math.max(k - 1, 0)], b = F[Math.min(k + 1, last)], dt = Math.min(k + 1, last) - Math.max(k - 1, 0);
  g.strokeStyle = '#e8590c'; g.lineWidth = 2 * d;
  f.cars.forEach((c, i) => {
    const r = dist(f, c), u = ((c[0] - f.p[0]) * f.nose[0] + (c[1] - f.p[1]) * f.nose[1] - (c[2] + f.p[2]) * f.nose[2]) / r;
    if (!c[3] || Math.abs(u - M.beams[f.beam]) > .06) return;
    let v = (dist(a, a.cars[i]) - dist(b, b.cars[i])) / dt; v = ((v + M.speed) % (2 * M.speed) + 2 * M.speed) % (2 * M.speed);
    g.beginPath(); g.arc(v / (2 * M.speed) * w, h * (1 - (r - M.ranges[0]) / (M.ranges[1] - M.ranges[0])), 7 * d, 0, 7); g.stroke();
  });
}

// ---- state and controls
const q = new URLSearchParams(location.search);
let t = +(q.get('t') || 0), playing = !q.has('paused'), rate = 1, view = q.get('view') || 'follow', shown = -1;
$('time').max = last;
const press = (box, key, val) => box.querySelectorAll('button').forEach(b => b.classList.toggle('on', b.dataset[key] === String(val)));
const setPlay = p => { playing = p; $('play').textContent = p ? 'Pause' : 'Play'; $('play').ariaLabel = p ? 'Pause' : 'Play'; };
$('play').onclick = () => { if (t >= last) t = 0; setPlay(!playing); };
$('time').oninput = e => { t = +e.target.value; setPlay(false); };
$('rate').onclick = e => { if (e.target.dataset.r) { rate = +e.target.dataset.r; press($('rate'), 'r', rate); } };
function setView(v) {
  view = v; press($('view'), 'v', v); base = null; scene.fog.far = v === 'map' ? 1e6 : 11000;
  if (v === 'map') { camera.position.set(-300, innerWidth < innerHeight ? 9200 : 6300, -500); controls.target.set(-300, 0, -900); }
}
$('view').onclick = e => e.target.dataset.v && setView(e.target.dataset.v);
$('truth').onclick = () => { const off = document.body.classList.toggle('notruth'); $('truth').setAttribute('aria-pressed', !off); shown = -1; };
addEventListener('keydown', e => { if (e.code === 'Space' && e.target.tagName !== 'BUTTON') { e.preventDefault(); $('play').click(); } });
let base = null;

const mix = (a, b, f) => a.map((x, i) => x + (b[i] - x) * f);
let before = performance.now();
function frame(now) {
  const dt = Math.min((now - before) / 1000, .1); before = now;
  if (playing) { t += dt * rate; if (t >= last) { t = last; setPlay(false); } }
  const k = Math.min(t | 0, last), f = t - k, A = F[k], B = F[Math.min(k + 1, last)];
  const p = mix(A.p, B.p, f), nose = mix(A.nose, B.nose, f), right = mix(A.right, B.right, f), here = at(p[0], p[1], -p[2]);
  plane.position.copy(here);
  const X = at(nose[0], nose[1], -nose[2]).normalize(), Z = at(right[0], right[1], -right[2]).normalize();
  plane.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(X, new THREE.Vector3().crossVectors(Z, X), Z));
  drape(p, nose, right, M.beams[playing && rate === 1 ? Math.min(f * M.beams.length | 0, M.beams.length - 1) : A.beam]);
  if (view === 'follow') {
    if (!base) { camera.position.copy(here).add(new THREE.Vector3(-800, 420, 560)); controls.target.copy(here).add(new THREE.Vector3(900, -330, 60)); }
    else { const d = here.clone().sub(base); camera.position.add(d); controls.target.add(d); }
    base = here.clone();
  }
  const truth = !document.body.classList.contains('notruth');
  for (const s of [cars, hidden, dets, tracks]) s.begin();
  if (truth) A.cars.forEach((c, i) => { const b = B.cars[i]; (c[3] ? cars : hidden).put(at(...mix(c.slice(0, 3), b.slice(0, 3), f)).add(new THREE.Vector3(0, 6, 0))); });
  A.dets.forEach(d => dets.put(at(d[0], d[1], d[2] + 6)));
  A.tracks.forEach(r => tracks.put(at(r[1] + r[3] * f, r[2] + r[4] * f, r[5] + 6)).material.opacity = r[7] ? .5 : 1);
  for (const s of [cars, hidden, dets, tracks]) s.end();
  for (const l of trails.values()) { let n = 0; for (const x of l.userData.t) if (x <= k) n++; l.visible = n > 1; l.geometry.setDrawRange(0, n); }
  const sz = 2 * Math.tan(camera.fov * Math.PI / 360) / innerHeight;
  for (const s of [cars, hidden, dets, tracks]) for (const m of s.all) m.scale.setScalar(m.userData.px * 64 / 50 * sz);
  if (shown !== k) {
    shown = k; drawMap($('before'), bytes(A.maps[0]), k); drawMap($('after'), bytes(A.maps[1]), k);
    const n = A.tracks.length; $('count').textContent = `${n} ${n === 1 ? 'track' : 'tracks'}, ${A.cars.filter(c => c[3]).length} cars in view`;
  }
  $('time').value = t; $('clock').textContent = `${k} s`;
  controls.update(); renderer.render(scene, camera); requestAnimationFrame(frame);
}
function size() { renderer.setSize(innerWidth, innerHeight, false); camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix(); shown = -1; }
addEventListener('resize', size); size(); setView(view); press($('rate'), 'r', 1); setPlay(playing);
document.body.dataset.ready = '1';
requestAnimationFrame(frame);
