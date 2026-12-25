// MATRIX: drone command center over the Ridgeview valley (the aerosim open world, 6 x 6 km, flat, no globe).
// World axes in three.js: x = east, y = up, z = south (so north is -z). Units: metres.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { toCreasedNormals } from "three/addons/utils/BufferGeometryUtils.js";

const $ = (id) => document.getElementById(id);
const D2R = Math.PI / 180;
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const V = (n, e, h) => new THREE.Vector3(e, h, -n);
const pretty = (k) => k.replace(/_/g, " ");

// ------------------------------------------------------------------ renderer, camera, light
const canvas = $("world");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, logarithmicDepthBuffer: true });
const phone = matchMedia("(max-width: 820px), (max-height: 500px)");
renderer.setPixelRatio(Math.min(devicePixelRatio, phone.matches ? 1.5 : 2));
const scene = new THREE.Scene();
const SKY = new THREE.Color(0xa9c6da);
scene.background = SKY;
scene.fog = new THREE.Fog(SKY, 2500, 13000);
const camera = new THREE.PerspectiveCamera(50, 1, 0.5, 40000);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.dampingFactor = 0.09;
controls.screenSpacePanning = false;
controls.minDistance = 2;
controls.maxDistance = 11000;
controls.maxPolarAngle = 88 * D2R;
scene.add(new THREE.HemisphereLight(0xdcecff, 0x45533a, 1.35));
const sun = new THREE.DirectionalLight(0xfff1dc, 2.4);
sun.position.set(-3000, 4200, 2200);
scene.add(sun);

// ------------------------------------------------------------------ world data
let W = null;                     // meta.json
let G = null, C = null, S = null; // ground, canopy, surface grids (row = north index, col = east index)
let N = 0, STEP = 10, HALF = 3000;

function sample(arr, n, e) {
  const fi = THREE.MathUtils.clamp((n + HALF) / STEP, 0, N - 1.001), fj = THREE.MathUtils.clamp((e + HALF) / STEP, 0, N - 1.001);
  const i = Math.floor(fi), j = Math.floor(fj), a = fi - i, b = fj - j, k = i * N + j;
  return (arr[k] * (1 - b) + arr[k + 1] * b) * (1 - a) + (arr[k + N] * (1 - b) + arr[k + N + 1] * b) * a;
}
function cell(n, e) {
  const i = Math.round(THREE.MathUtils.clamp((n + HALF) / STEP, 0, N - 1)), j = Math.round(THREE.MathUtils.clamp((e + HALF) / STEP, 0, N - 1));
  return i * N + j;
}
const ground = (n, e) => G ? Math.max(sample(G, n, e), W.surface_names[S[cell(n, e)]] === "water" ? W.water_level : -1e9) : 0;
const top = (n, e) => G ? Math.max(sample(G, n, e) + sample(C, n, e), ground(n, e)) : 0;
const surfaceAt = (n, e) => (G ? W.surface_names[S[cell(n, e)]] : "");

async function loadWorld() {
  const [meta, buf] = await Promise.all([fetch("/world/meta.json").then((r) => r.json()), fetch("/world/terrain.bin").then((r) => r.arrayBuffer())]);
  W = meta; N = meta.samples; STEP = meta.step_m; HALF = meta.size / 2;
  const nn = N * N;
  G = new Float32Array(buf, 0, nn);
  C = new Float32Array(buf, 4 * nn, nn);
  S = new Uint8Array(buf, 8 * nn, nn);
  const VAR = new Uint8Array(buf, 9 * nn, nn);
  buildTerrain(VAR);
  buildWater();
  buildTrees(VAR);
  buildObjects();
  buildPlaces();
  buildMinimap();
  $("worldName").textContent = meta.name.replace(/^Open world:\s*/, "");
}

function buildTerrain(VAR) {
  const pos = new Float32Array(N * N * 3), col = new Float32Array(N * N * 3);
  const cols = W.surface_colors.map((c) => new THREE.Color(c[0], c[1], c[2]));
  for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
    const k = i * N + j, n = -HALF + i * STEP, e = -HALF + j * STEP;
    pos.set([e, G[k], -n], 3 * k);
    const c = cols[S[k]] || cols[0], v = 0.9 + 0.2 * ((VAR[k] % 32) / 31);
    col.set([c.r * v, c.g * v, c.b * v], 3 * k);
  }
  const idx = new Uint32Array((N - 1) * (N - 1) * 6);
  let q = 0;
  for (let i = 0; i < N - 1; i++) for (let j = 0; j < N - 1; j++) {
    const a = i * N + j, b = a + 1, c = a + N, d = c + 1;
    idx.set([a, b, c, b, d, c], q); q += 6;
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  geo.setAttribute("color", new THREE.BufferAttribute(col, 3));
  geo.setIndex(new THREE.BufferAttribute(idx, 1));
  geo.computeVertexNormals();
  const mesh = new THREE.Mesh(geo, new THREE.MeshLambertMaterial({ vertexColors: true }));
  scene.add(mesh);
  // skirt: a dark border plane so the world's edge reads as an edge, not a cliff into the sky
  const skirt = new THREE.Mesh(new THREE.PlaneGeometry(60000, 60000), new THREE.MeshBasicMaterial({ color: 0x2f3d2a }));
  skirt.rotation.x = -Math.PI / 2; skirt.position.y = -40;
  scene.add(skirt);
}

function buildWater() {
  const wi = W.surface_names.indexOf("water"), pts = [], h = W.water_level;
  for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
    if (S[i * N + j] !== wi) continue;
    const n = -HALF + i * STEP, e = -HALF + j * STEP, r = STEP * 0.6;
    const a = [e - r, h, -(n - r)], b = [e + r, h, -(n - r)], c = [e + r, h, -(n + r)], d = [e - r, h, -(n + r)];
    pts.push(...a, ...b, ...c, ...a, ...c, ...d);
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(pts), 3));
  geo.computeVertexNormals();
  scene.add(new THREE.Mesh(geo, new THREE.MeshPhongMaterial({ color: 0x2b5f7e, specular: 0x99bbcc, shininess: 80, transparent: true, opacity: 0.9 })));
}

let trees = null;
function buildTrees(VAR) {
  const fi = W.surface_names.indexOf("forest"), list = [];
  for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
    const k = i * N + j;
    if (S[k] === fi && C[k] > 2 && ((i + j) & 1) === 0) list.push(k);
  }
  const geo = new THREE.ConeGeometry(1, 1, 7, 1);
  geo.translate(0, 0.5, 0);
  trees = new THREE.InstancedMesh(geo, new THREE.MeshLambertMaterial(), list.length);
  const m = new THREE.Matrix4(), q = new THREE.Quaternion(), s = new THREE.Vector3(), p = new THREE.Vector3(), c = new THREE.Color();
  list.forEach((k, idx) => {
    const i = Math.floor(k / N), j = k % N, v = VAR[k];
    const n = -HALF + i * STEP + ((v * 7) % 13 - 6) * 0.6, e = -HALF + j * STEP + ((v * 11) % 13 - 6) * 0.6;
    const h = C[k] * (0.85 + 0.3 * ((v % 17) / 16));
    p.set(e, sample(G, n, e) - 0.5, -n); s.set(3.4 + (v % 5) * 0.4, h + 0.5, 3.4 + (v % 5) * 0.4);
    q.setFromAxisAngle(new THREE.Vector3(0, 1, 0), v);
    trees.setMatrixAt(idx, m.compose(p, q, s));
    c.setRGB(0.07 + (v % 9) * 0.006, 0.19 + (v % 13) * 0.007, 0.08);
    trees.setColorAt(idx, c);
  });
  scene.add(trees);
}

// NED (north, east, down) basis expressed in three.js axes
const NED = new THREE.Matrix4().makeBasis(new THREE.Vector3(0, 0, -1), new THREE.Vector3(1, 0, 0), new THREE.Vector3(0, -1, 0));
function buildObjects() {
  const boxes = W.objects.filter((o) => o.kind === "box"), marks = W.objects.filter((o) => o.kind === "marker");
  const unit = new THREE.BoxGeometry(1, 1, 1);
  const make = (list, mat, lift) => {
    const im = new THREE.InstancedMesh(unit, mat, list.length);
    const m = new THREE.Matrix4(), r = new THREE.Matrix4(), q = new THREE.Quaternion(), c = new THREE.Color();
    list.forEach((o, i) => {
      q.set(o.q[1], o.q[2], o.q[3], o.q[0]);
      r.makeRotationFromQuaternion(q);
      m.copy(NED).multiply(r).scale(new THREE.Vector3(o.s[0], o.s[1], Math.max(o.s[2], 0.05)));
      m.setPosition(o.c[1], -o.c[2] + lift, -o.c[0]);
      im.setMatrixAt(i, m);
      im.setColorAt(i, c.setRGB(o.rgb[0], o.rgb[1], o.rgb[2]));
    });
    scene.add(im);
  };
  make(boxes, new THREE.MeshLambertMaterial(), 0);
  make(marks, new THREE.MeshLambertMaterial({ polygonOffset: true, polygonOffsetFactor: -4, polygonOffsetUnits: -4 }), 0.25);
}

const placeLabels = [];
function buildPlaces() {
  const box = $("places");
  box.innerHTML = "";
  Object.entries(W.places).filter(([k]) => k !== "ridgeview_lake").forEach(([k, [n, e]]) => {
    const b = document.createElement("button");
    b.textContent = pretty(k);
    b.onclick = () => flyTo(n, e, 900);
    box.appendChild(b);
    if (k === "centre" || k.endsWith("_pad") || k === "east_ridge") return;
    const l = document.createElement("div");
    l.className = "place"; l.textContent = pretty(k);
    $("labels").appendChild(l);
    placeLabels.push({ l, p: V(n, e, top(n, e) + 20) });
  });
}

// ------------------------------------------------------------------ minimap
const mini = $("mini"), mc = mini.getContext("2d");
let miniImg = null;
function buildMinimap() {
  const M = 240, img = mc.createImageData(M, M), cols = W.surface_colors;
  const lin2s = (x) => 255 * (x <= 0.0031308 ? 12.92 * x : 1.055 * Math.pow(x, 1 / 2.4) - 0.055);
  for (let y = 0; y < M; y++) for (let x = 0; x < M; x++) {
    const n = HALF - (y + 0.5) / M * 2 * HALF, e = -HALF + (x + 0.5) / M * 2 * HALF;
    const c = cols[S[cell(n, e)]], g = sample(G, n, e);
    const shade = THREE.MathUtils.clamp(1 + (sample(G, n + 20, e - 20) - g) * 0.025, 0.55, 1.35);
    const o = 4 * (y * M + x);
    img.data[o] = Math.min(255, lin2s(c[0]) * shade); img.data[o + 1] = Math.min(255, lin2s(c[1]) * shade);
    img.data[o + 2] = Math.min(255, lin2s(c[2]) * shade); img.data[o + 3] = 255;
  }
  miniImg = img;
}
const m2p = (n, e) => [(e + HALF) / (2 * HALF) * mini.width, (HALF - n) / (2 * HALF) * mini.height];
function drawMinimap() {
  if (!miniImg) return;
  mc.putImageData(miniImg, 0, 0);
  // camera footprint
  const t = controls.target, [cx, cy] = m2p(-t.z, t.x), [px, py] = m2p(-camera.position.z, camera.position.x);
  mc.strokeStyle = "rgba(255,255,255,.7)"; mc.lineWidth = 1;
  mc.beginPath(); mc.moveTo(px, py); mc.lineTo(cx, cy); mc.stroke();
  mc.beginPath(); mc.arc(cx, cy, 4, 0, 2 * Math.PI); mc.stroke();
  drones.forEach((d) => {
    const [x, y] = m2p(d.s.n, d.s.e);
    if (d.trailPts.length > 1) {
      mc.strokeStyle = colour(d.s.team); mc.globalAlpha = 0.45; mc.beginPath();
      d.trailPts.forEach((p, i) => { const [a, b] = m2p(p[0], p[1]); i ? mc.lineTo(a, b) : mc.moveTo(a, b); });
      mc.stroke(); mc.globalAlpha = 1;
    }
    mc.fillStyle = d.s.status !== "flying" ? "#777" : d.s.name === selected ? "#fff" : colour(d.s.team);
    mc.save(); mc.translate(x, y); mc.rotate(d.s.heading * D2R);
    mc.beginPath(); mc.moveTo(0, -6); mc.lineTo(4, 4); mc.lineTo(0, 2); mc.lineTo(-4, 4); mc.closePath(); mc.fill();
    mc.restore();
  });
  pendingWps.forEach(([n, e]) => { const [x, y] = m2p(n, e); mc.strokeStyle = "#ffcc33"; mc.strokeRect(x - 3, y - 3, 6, 6); });
}
function miniPick(ev) {
  const r = mini.getBoundingClientRect();
  return [HALF - (ev.clientY - r.top) / r.height * 2 * HALF, -HALF + (ev.clientX - r.left) / r.width * 2 * HALF];
}
mini.addEventListener("click", (ev) => { const [n, e] = miniPick(ev); if (action) act(n, e); else { flyTo(n, e); if (phone.matches) openSheet(null); } });

// ------------------------------------------------------------------ drones
const TEAM = { blue: 0x4da3ff, red: 0xff5a4d }, colour = (t) => (t ? `#${TEAM[t].toString(16)}` : "#00ff9c");
let stork = null;                 // the real airframe from its CAD mesh: [full, light] lists of parts; null = not built on this machine
async function loadStork() {      // layout: matrix/airframe.py
  const r = await fetch(`/models/stork.bin${location.search}`);
  if (!r.ok) { console.warn("Stork mesh unavailable, drawing the simple silhouette:", r.status); return; }
  const buf = await r.arrayBuffer(), hl = new DataView(buf).getUint32(0, true);
  const { lods } = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, hl)));
  let o = 4 + hl;
  stork = lods.map((parts) => parts.map((g) => {
    const v = new Float32Array(buf, o, 3 * g.nv), f = new Uint32Array(buf, o + 12 * g.nv, 3 * g.nf);
    o += 12 * (g.nv + g.nf);
    const rgb = new Uint8Array(buf, o, 3 * g.nf), accent = new Uint8Array(buf, o + 3 * g.nf, g.nf);
    o += 4 * g.nf;
    const pivot = g.pivot || [0, 0, 0], pos = new Float32Array(9 * g.nf);      // about the hinge, one vertex per corner
    for (let i = 0; i < 3 * g.nf; i++) for (let k = 0; k < 3; k++) pos[3 * i + k] = v[3 * f[i] + k] - pivot[k];
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    return { ...g, pivot, axis: g.axis && new THREE.Vector3(...g.axis), geo: toCreasedNormals(geo, 35 * D2R), rgb, accent, teams: {} };
  }));
}
const storkMat = new THREE.MeshPhongMaterial({ vertexColors: true, shininess: 40, specular: 0x222222 });
const storkLight = storkMat.clone();
storkLight.side = THREE.DoubleSide;                   // merging vertices can leave small gaps
const discMat = new THREE.MeshBasicMaterial({ color: 0x202020, transparent: true, opacity: 0.2, side: THREE.DoubleSide, depthWrite: false });
function storkGeo(g, team) {      // one shared geometry per part and team: CAD colours, with squad paint on control surfaces and hatches
  const key = team || "";
  if (!g.teams[key]) {
    const col = new Float32Array(9 * g.nf), c = new THREE.Color();
    for (let i = 0; i < g.nf; i++) {
      if (team && g.accent[i]) c.set(TEAM[team]);
      else c.setRGB(g.rgb[3 * i] / 255, g.rgb[3 * i + 1] / 255, g.rgb[3 * i + 2] / 255, THREE.SRGBColorSpace);
      for (let v = 0; v < 3; v++) c.toArray(col, 9 * i + 3 * v);
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", g.geo.attributes.position);
    geo.setAttribute("normal", g.geo.attributes.normal);
    geo.setAttribute("color", new THREE.BufferAttribute(col, 3));
    g.teams[key] = geo;
  }
  return g.teams[key];
}
function storkMesh(team) {
  const root = new THREE.Group();
  root.lods = stork.map((parts, l) => {
    const lod = new THREE.Group();
    lod.parts = {};
    for (const g of parts) {
      const m = new THREE.Mesh(storkGeo(g, team), l ? storkLight : storkMat);
      m.position.fromArray(g.pivot); m.axis = g.axis;
      lod.parts[g.name] = m; lod.add(m);
      if (g.name === "prop") {
        lod.disc = new THREE.Mesh(new THREE.CircleGeometry(g.radius, 32), discMat);
        lod.disc.rotation.y = Math.PI / 2; lod.disc.position.fromArray(g.pivot);
        lod.add(lod.disc);
      }
    }
    root.add(lod);
    return lod;
  });
  return root;
}
const SURFACES = ["aileron_L", "aileron_R", "ruddervator_L", "ruddervator_R"];
function animateStork(d, dt) {    // pose the level of detail in use: servo angles from the simulator, propeller from the throttle
  const [full, light] = d.body.lods, s = d.s, near = d.px > 110, lod = near ? full : light;
  full.visible = near; light.visible = !near;
  SURFACES.forEach((n, i) => {
    d.surf[i] += (s.surfaces[i] - d.surf[i]) * (1 - Math.exp(-dt * 15));
    lod.parts[n].quaternion.setFromAxisAngle(lod.parts[n].axis, d.surf[i] * D2R);
  });
  const turning = s.status === "flying" && s.throttle > 0.02 && warp > 0;
  if (turning) d.spin = (d.spin + dt * (15 + 25 * s.throttle)) % (2 * Math.PI);    // slowed down: the real one is a blur
  lod.parts.prop.rotation.x = d.spin;
  lod.disc.visible = turning;
}
function droneModel(team) {
  // metres, body axes: x forward, y right, z down
  if (stork) return storkMesh(team);
  const g = new THREE.Group();
  const m = new THREE.MeshPhongMaterial({ color: team === "blue" ? 0xbcd9ff : team === "red" ? 0xffc4bd : 0xeef3ef, emissive: 0x0a2a1a, shininess: 40 });
  const acc = new THREE.MeshPhongMaterial({ color: TEAM[team] || 0x00ff9c, emissive: TEAM[team] || 0x00994f, emissiveIntensity: team ? 0.6 : 1 });
  const box = (sx, sy, sz, x, y, z, mat = m) => { const b = new THREE.Mesh(new THREE.BoxGeometry(sx, sy, sz), mat); b.position.set(x, y, z); g.add(b); return b; };
  box(1.1, 0.11, 0.11, -0.1, 0, 0);
  box(0.19, 1.62, 0.025, 0.02, 0, -0.02);
  box(0.05, 0.3, 0.03, 0.0, 0.66, -0.02, acc);
  box(0.05, 0.3, 0.03, 0.0, -0.66, -0.02, acc);
  const t1 = box(0.14, 0.32, 0.015, -0.62, 0.11, -0.08); t1.rotation.x = -0.6;
  const t2 = box(0.14, 0.32, 0.015, -0.62, -0.11, -0.08); t2.rotation.x = 0.6;
  box(0.02, 0.26, 0.02, -0.67, 0, 0, acc);
  return g;
}

const drones = new Map(), attQ = new THREE.Quaternion();
let watch = null, watchZoom = true, flySeq = 0, sheet = null;
let selected = null, followCam = false, lastState = null, warp = 1;
const trailMats = Object.fromEntries([["", 0x00ff9c], ["blue", TEAM.blue], ["red", TEAM.red], ["down", 0x333333]]
  .map(([k, c]) => [k, new THREE.LineBasicMaterial({ color: c, transparent: true, opacity: 0.8 })]));
const dropMat = new THREE.LineBasicMaterial({ color: 0x00ff9c, transparent: true, opacity: 0.35 });

function ensureDrone(s) {
  let d = drones.get(s.name);
  if (d && d.s.id === s.id) return d;
  if (d) { const keep = selected; dropDrone(s.name); if (keep === s.name) selected = keep; }   // same name, new aircraft
  const frame = new THREE.Group();
  frame.matrixAutoUpdate = false;
  frame.matrix.copy(NED);
  const body = droneModel(s.team);
  frame.add(body);
  const holder = new THREE.Group();
  holder.add(frame);
  scene.add(holder);
  const lbl = document.createElement("div");
  lbl.className = "lbl";
  lbl.onclick = () => select(s.name, true);
  lbl.ondblclick = () => { select(s.name); setFollow(true); };
  $("labels").appendChild(lbl);
  const tg = new THREE.BufferGeometry();
  tg.setAttribute("position", new THREE.BufferAttribute(new Float32Array(3 * 1200), 3));
  tg.setDrawRange(0, 0);
  const trail = new THREE.Line(tg, trailMats[s.team || ""]);
  trail.frustumCulled = false;
  scene.add(trail);
  const dg = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]);
  const drop = new THREE.Line(dg, dropMat);
  drop.frustumCulled = false;
  scene.add(drop);
  d = { s, lbl, holder, body, trail, drop, trailPts: [], surf: [0, 0, 0, 0], spin: 0, err: new THREE.Vector3(), px: 0, pos: V(s.n, s.e, s.alt), vel: new THREE.Vector3(), at: performance.now() };
  drones.set(s.name, d);
  return d;
}
function dropDrone(name) {
  const d = drones.get(name);
  if (!d) return;
  scene.remove(d.holder, d.trail, d.drop); d.trail.geometry.dispose(); d.drop.geometry.dispose(); d.lbl.remove();
  drones.delete(name);
  if (selected === name) select(null);
}
function rebuildTrail(d) {
  const a = d.trail.geometry.attributes.position, pts = d.trailPts.slice(d.s.fighting ? -30 : -1200);      // short in a fight, or it is a tangle
  pts.forEach((p, i) => a.setXYZ(i, p[1], p[2], -p[0]));
  a.needsUpdate = true;
  d.trail.geometry.setDrawRange(0, pts.length);
}
function placeDrone(d, now, fdt) {
  const s = d.s;
  // dead-reckon between 10 Hz updates so the follow camera stays smooth
  const dt = s.status !== "crashed" ? Math.min((now - d.at) / 1000 * warp, 0.4 * Math.max(warp, 1)) : 0;
  d.err.multiplyScalar(Math.exp(-fdt * 6));            // each update's correction fades in instead of jumping
  d.pos.copy(V(s.n, s.e, s.alt)).addScaledVector(d.vel, dt).add(d.err);
  d.holder.position.copy(d.pos);
  attQ.set(s.q[1], s.q[2], s.q[3], s.q[0]);
  d.body.quaternion.slerp(attQ, d.placed ? 1 - Math.exp(-fdt * 12) : 1); d.placed = true;
  const dist = camera.position.distanceTo(d.pos);
  const scale = Math.max(1, dist * (followCam && s.name === selected ? 0.004 : watch ? 0.028 : 0.014));
  d.body.scale.setScalar(scale);
  d.px = 1.62 * scale / dist * innerHeight / (2 * Math.tan(camera.fov / 2 * D2R));   // wingspan on screen
  if (d.body.lods) animateStork(d, fdt);
  const a = d.drop.geometry.attributes.position;
  a.setXYZ(0, d.pos.x, d.pos.y, d.pos.z); a.setXYZ(1, d.pos.x, top(-d.pos.z, d.pos.x), d.pos.z); a.needsUpdate = true;
}

// tracers (extrapolated between updates) and the flash of a kill
const MAXR = 120, tracerGeo = new THREE.BufferGeometry();
tracerGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(MAXR * 6), 3));
tracerGeo.setAttribute("color", new THREE.BufferAttribute(new Float32Array(MAXR * 6), 3));
const tracers = new THREE.LineSegments(tracerGeo, new THREE.LineBasicMaterial({ vertexColors: true }));
tracers.frustumCulled = false;
scene.add(tracers);
let rounds = [], roundsAt = 0;
function drawTracers(now) {
  const p = tracerGeo.attributes.position, c = tracerGeo.attributes.color, t = Math.min((now - roundsAt) / 1000, 0.25) * warp;
  const n = Math.min(rounds.length, MAXR);
  for (let i = 0; i < n; i++) {
    const r = rounds[i], red = r[6] === 1;
    [t, t - 0.05].forEach((k, j) => {
      p.setXYZ(2 * i + j, r[1] + r[4] * k, r[2] + r[5] * k, -(r[0] + r[3] * k));
      red ? c.setXYZ(2 * i + j, 1, 0.45, 0.1) : c.setXYZ(2 * i + j, 0.3, 0.8, 1);
    });
  }
  tracerGeo.setDrawRange(0, 2 * n);
  p.needsUpdate = c.needsUpdate = true;
}
const flashes = [];
function flash(n, e, alt) {
  const m = new THREE.Mesh(new THREE.SphereGeometry(1, 16, 12), new THREE.MeshBasicMaterial({ color: 0xffa040, transparent: true, depthWrite: false }));
  m.position.copy(V(n, e, alt)); scene.add(m);
  flashes.push({ m, t0: performance.now(), r: Math.max(3, camera.position.distanceTo(m.position) * 0.035) });
}
function drawFlashes(now) {
  for (let i = flashes.length - 1; i >= 0; i--) {
    const f = flashes[i], k = (now - f.t0) / 1100;
    if (k >= 1) { scene.remove(f.m); f.m.geometry.dispose(); f.m.material.dispose(); flashes.splice(i, 1); continue; }
    f.m.scale.setScalar(f.r * (0.3 + 0.7 * Math.sqrt(k))); f.m.material.opacity = 0.9 * (1 - k);
  }
}

// overlays for the selected drone: target, orbit ring, mission, home
const overlay = new THREE.Group();
scene.add(overlay);
const ovMat = new THREE.LineBasicMaterial({ color: 0xffcc33 });
const homeMat = new THREE.LineBasicMaterial({ color: 0x66ccff });
function ring(n, e, r, h, mat, follow = false) {
  const pts = [];
  for (let i = 0; i <= 72; i++) {
    const a = i / 72 * 2 * Math.PI, pn = n + r * Math.cos(a), pe = e + r * Math.sin(a);
    pts.push(V(pn, pe, follow ? top(pn, pe) + 1.5 : h));
  }
  return new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), mat);
}
const line = (pts, mat) => new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), mat);
function drawOverlay() {
  overlay.children.forEach((c) => c.geometry.dispose());
  overlay.clear();
  const d = selected && drones.get(selected);
  const wpH = (n, e) => top(n, e) + (d ? d.s.alt_cmd : 120);
  if (pendingWps.length > 1) overlay.add(line(pendingWps.map(([n, e]) => V(n, e, wpH(n, e))), ovMat));
  pendingWps.forEach(([n, e]) => overlay.add(ring(n, e, 25, 0, ovMat, true)));
  if (!d) return;
  const s = d.s;
  overlay.add(ring(s.home[0], s.home[1], 40, 0, homeMat, true));
  if (["ORBIT", "GOTO", "RTL"].includes(s.mode)) {
    const t = s.mode === "RTL" ? s.home : s.target;
    overlay.add(ring(t[0], t[1], s.orbit_r, s.alt, ovMat));
    overlay.add(ring(t[0], t[1], 12, 0, ovMat, true));
    if (s.mode !== "ORBIT") overlay.add(line([V(s.n, s.e, s.alt), V(t[0], t[1], s.alt)], ovMat));
  }
  if (s.mode === "MISSION" && s.mission.length) {
    const rest = s.mission.slice(s.mission_i);
    overlay.add(line([V(s.n, s.e, s.alt), ...rest.map((w) => V(w[0], w[1], top(w[0], w[1]) + (w[2] ?? s.alt_cmd)))], ovMat));
    rest.forEach((w) => overlay.add(ring(w[0], w[1], 25, 0, ovMat, true)));
  }
}

// ------------------------------------------------------------------ server link
let ws = null, rid = 0;
const pending = new Map(), trailSeed = {};
function connect() {
  ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws${location.search}`);
  ws.onopen = () => { $("conn").classList.add("ok"); send("stream", { rate: 10 }); };
  ws.onclose = () => { $("conn").classList.remove("ok"); log("link lost, retrying", "err"); setTimeout(connect, 1500); };
  ws.onmessage = (m) => {
    const msg = JSON.parse(m.data);
    if (msg.type === "state") onState(msg);
    else if (msg.type === "event") onEvent(msg);
    else if (msg.type === "response") {
      const p = pending.get(msg.id); pending.delete(msg.id);
      if (p) msg.ok ? p.res(msg.result) : p.rej(msg.error);
    } else if (msg.type === "hello") {
      log("connected to Matrix · world: Ridgeview valley · type 'help'", "ok");
      for (const [n, pts] of Object.entries(msg.trails || {})) trailSeed[n] = pts;
      (msg.log || []).forEach((ev) => onEvent(ev, true));
    }
  };
}
function send(op, params = {}) {
  return new Promise((res, rej) => {
    if (!ws || ws.readyState !== 1) return rej({ message: "not connected" });
    const id = ++rid; pending.set(id, { res, rej });
    ws.send(JSON.stringify({ id, op, params }));
  });
}
async function cmd(name, c, extra = {}) {
  try { await send("command", { name, cmd: c, ...extra }); } catch (e) { log(`${name} ${c}: ${e.message}`, "err"); }
}

// ------------------------------------------------------------------ state
function fmtT(t) { const s = Math.floor(t); return [s / 3600, (s % 3600) / 60, s % 60].map((x) => String(Math.floor(x)).padStart(2, "0")).join(":"); }
let lastT = 0;
function onState(st) {
  const now = performance.now();
  lastState = st; warp = st.warp;
  $("simtime").textContent = fmtT(st.t);
  $("rate").textContent = `sim ×${st.warp} · running ×${st.rate}`;
  const names = new Set(st.drones.map((d) => d.name));
  for (const n of [...drones.keys()]) if (!names.has(n)) dropDrone(n);
  for (const s of st.drones) {
    const d = ensureDrone(s), prev = d.s;
    const dts = st.t - lastT;
    if (prev !== s && dts > 0 && dts < 5) d.vel.copy(V(s.n, s.e, s.alt)).sub(V(prev.n, prev.e, prev.alt)).divideScalar(dts);
    if (prev !== s) { d.err.copy(d.pos).sub(V(s.n, s.e, s.alt)); if (d.err.length() > 40) d.err.set(0, 0, 0); }
    d.s = s; d.at = now;
    d.trail.material = trailMats[s.status === "flying" ? s.team || "" : "down"];
    if (trailSeed[s.name]) { d.trailPts = trailSeed[s.name].slice(); delete trailSeed[s.name]; }
    const last = d.trailPts[d.trailPts.length - 1];
    if (!last || Math.hypot(last[0] - s.n, last[1] - s.e) > 8) {
      d.trailPts.push([s.n, s.e, s.alt]);
      if (d.trailPts.length > 1200) d.trailPts.shift();
    }
    rebuildTrail(d);
  }
  lastT = st.t;
  $("count").textContent = `${st.drones.length} drone${st.drones.length === 1 ? "" : "s"}`;
  renderCombat(st.combat);
  document.querySelectorAll("#warp button").forEach((b) => b.classList.toggle("on", +b.dataset.w === st.warp));
  renderFleet(st.drones);
  if (selected) renderDetail();
  drawOverlay();
}
function where(s) {
  let best = null, bd = 1e9;
  if (W) for (const [k, [n, e]] of Object.entries(W.places)) { const dd = Math.hypot(s.n - n, s.e - e); if (dd < bd) { bd = dd; best = k; } }
  return best && bd < 700 ? `near ${pretty(best)}` : `${s.n.toFixed(0)} N ${s.e.toFixed(0)} E`;
}
const cards = new Map();                     // kept between updates, so a tap never lands on a replaced element
function renderFleet(list) {
  const el = $("fleetList"), names = new Set(list.map((s) => s.name));
  for (const [n, c] of cards) if (!names.has(n)) { c.remove(); cards.delete(n); }
  for (const s of list) {
    let c = cards.get(s.name);
    if (!c) {
      c = document.createElement("div");
      c.onclick = () => select(s.name, true);
      c.ondblclick = () => { select(s.name); setFollow(true); };
      c.innerHTML = `<span class="n">${esc(s.name.toUpperCase())}</span><span class="m"></span><div class="s"></div><div class="bb"><i></i></div>`;
      cards.set(s.name, c); el.appendChild(c);
    }
    c.className = `card ${s.team || ""} ${s.name === selected ? "sel" : ""} ${s.status !== "flying" ? "crashed" : ""}`;
    c.children[1].textContent = s.status === "flying" ? modeText(s) : s.status.toUpperCase();
    c.children[2].textContent = `${s.agl.toFixed(0)} m AGL · ${s.airspeed.toFixed(1)} m/s · ${where(s)}`;
    const i = c.children[3].firstChild;
    i.style.width = `${s.battery}%`; i.style.background = s.battery < 20 ? "var(--bad)" : s.battery < 40 ? "var(--warn)" : "";
  }
}
const modeText = (s) => (s.shape && !s.fighting ? `${SHAPES[s.shape]}${s.leading ? " LEAD" : ""}` : s.mode);
let fighting = false;
function renderCombat(c) {
  fighting = !!(c && c.active);
  const b = $("combatBtn");
  b.classList.toggle("on", fighting); b.setAttribute("aria-checked", fighting);
  b.querySelector("b").textContent = fighting ? "ON" : "OFF";
  $("score").classList.toggle("hidden", !c);
  if (c) $("score").innerHTML = `<i style="color:${colour("blue")}">${c.alive.blue}</i> : <i style="color:${colour("red")}">${c.alive.red}</i>`
    + (fighting ? "" : ` <small>${c.winner ? `${c.winner.toUpperCase()} WINS` : "ENDED"}</small>`);
  rounds = c ? c.rounds : []; roundsAt = performance.now();
  if (!fighting && watch === "fight") setWatch(c && c.winner ? c.winner : "blue");
}
function select(name, show = false) {
  selected = name;
  if (show && phone.matches) openSheet("drone");
  $("detail").classList.toggle("hidden", !name);
  if (!name) { setFollow(false); drawOverlay(); return; }
  const d = drones.get(name);
  if (d) { $("detail").scrollTop = 0; $("inAlt").value = d.s.alt_cmd; $("inSpd").value = d.s.speed_cmd; }
  $("selLead").innerHTML = [...drones.keys()].filter((n) => n !== name).map((n) => `<option>${esc(n)}</option>`).join("");
  if (lastState) renderFleet(lastState.drones);
  renderDetail(); drawOverlay();
}
function renderDetail() {
  const d = drones.get(selected);
  if (!d) return;
  const s = d.s;
  $("dName").textContent = s.name.toUpperCase();
  $("dMode").textContent = s.status === "flying" ? s.mode + (s.follow ? ` → ${s.follow}` : "") : s.status.toUpperCase();
  const rows = [["NORTH", `${s.n.toFixed(0)} m`], ["EAST", `${s.e.toFixed(0)} m`], ["ALT", `${s.alt.toFixed(0)} m`], ["AGL", `${s.agl.toFixed(0)} m`],
    ["AIRSPD", `${s.airspeed.toFixed(1)} m/s`], ["GND SPD", `${s.groundspeed.toFixed(1)} m/s`], ["V/S", `${s.vs.toFixed(1)} m/s`],
    ["HDG", `${s.heading.toFixed(0)}°`], ["THR", `${(s.throttle * 100).toFixed(0)} %`], ["BATT V", `${s.volts.toFixed(2)} V`]];
  if (s.ammo != null || s.health < 100) rows.push(["HEALTH", `${s.health} %`], ["AMMO", s.ammo ?? "–"]);
  $("detail").classList.toggle("locked", s.fighting || s.status !== "flying");
  $("tele").innerHTML = rows.map(([k, v]) => `<span>${k}</span><span>${v}</span>`).join("");
  $("battBar").style.width = `${s.battery}%`;
  $("battTxt").textContent = `battery ${s.battery.toFixed(0)} %`;
  drawADI(s.roll, s.pitch);
}
function drawADI(roll, pitch) {
  const c = $("adi").getContext("2d"), Wd = 140, r = 64;
  c.clearRect(0, 0, Wd, Wd);
  c.save(); c.translate(Wd / 2, Wd / 2);
  c.beginPath(); c.arc(0, 0, r, 0, 2 * Math.PI); c.clip();
  c.rotate(-roll * D2R);
  const py = pitch * 2.2;
  c.fillStyle = "#0b4a7a"; c.fillRect(-100, -200 + py, 200, 200);
  c.fillStyle = "#4a3418"; c.fillRect(-100, py, 200, 200);
  c.strokeStyle = "#fff"; c.lineWidth = 1.5; c.beginPath(); c.moveTo(-100, py); c.lineTo(100, py); c.stroke();
  c.font = "9px monospace"; c.fillStyle = "#cfe";
  for (let p = -30; p <= 30; p += 10) { if (!p) continue; const y = py - p * 2.2; c.beginPath(); c.moveTo(-14, y); c.lineTo(14, y); c.stroke(); c.fillText(p, 17, y + 3); }
  c.restore();
  c.save(); c.translate(Wd / 2, Wd / 2);
  c.strokeStyle = "#00ff9c"; c.lineWidth = 3;
  c.beginPath(); c.moveTo(-34, 0); c.lineTo(-10, 0); c.lineTo(0, 7); c.lineTo(10, 0); c.lineTo(34, 0); c.stroke();
  c.beginPath(); c.arc(0, 0, r, 0, 2 * Math.PI); c.strokeStyle = "rgba(0,255,156,.5)"; c.lineWidth = 2; c.stroke();
  c.restore();
}
function onEvent(ev, replay = false) {
  const t = `<span class="t">[${fmtT(ev.t)}]</span> `;
  if (ev.kind === "drone") log(`${t}<b>${esc(ev.drone)}</b>: ${esc(ev.text)}`, /crash/.test(ev.text) ? "err" : "drone", true);
  else if (ev.kind === "kill") {
    log(`${t}<b>${esc(ev.drone)}</b> down: ${esc(ev.cause)}${ev.by ? ` (${esc(ev.by)})` : ""}`, "err", true);
    if (!replay) flash(ev.n, ev.e, ev.alt);
  } else if (ev.kind === "combat") {
    log(`${t}${esc(ev.text)}`, "drone", true);
    if (!replay) toast(ev.text);
  } else if (ev.kind === "formation") log(`${t}${esc(ev.group)}: ${ev.shape === "off" ? "formation broken up" : `${esc(ev.shape)} formation, ${ev.n} drones`}`, "ev", true);
  else if (ev.kind === "spawn") log(`${t}${esc(ev.drone)} ${ev.launch ? "hand-launched" : "spawned"} at ${esc(where(ev))}`, "ev", true);
  else if (ev.kind === "remove") log(`${t}${esc(ev.drone)} removed`, "ev", true);
  else if (ev.kind === "command") log(`${t}${esc(ev.drone)} ← ${esc(ev.cmd)} ${esc(JSON.stringify(ev.params))}`, "ev", true);
}
function log(html, cls = "", raw = false) {
  const div = document.createElement("div");
  div.className = cls;
  div.innerHTML = raw ? html : esc(html);
  const el = $("log"); el.appendChild(div);
  while (el.children.length > 300) el.firstChild.remove();
  el.scrollTop = el.scrollHeight;
}

// ------------------------------------------------------------------ interaction
let action = null, pendingWps = [];
function setAction(a) {
  action = a;
  document.querySelectorAll("[data-a]").forEach((b) => b.classList.toggle("active", b.dataset.a === a));
  $("spawnBtn").classList.toggle("active", a === "spawn");
  $("launchBtn").classList.toggle("active", a === "launch");
  const tap = phone.matches ? "tap" : "click";
  const hints = { goto: `${tap} the ground: fly there`, orbit: `${tap} the ground: orbit there`, mission: `${tap} to add waypoints, then SEND`,
    sethome: `${tap} the ground: new home`, spawn: `${tap} the ground: a new drone appears 120 m above it`,
    launch: `${tap} the ground: hand-launch a new drone from there` };
  $("hintTxt").textContent = hints[a] || "";
  if (a && phone.matches) openSheet(null);
  $("hint").classList.toggle("hidden", !a);
  $("missionBar").classList.toggle("hidden", a !== "mission");
  if (!a) { pendingWps = []; $("wpCount").textContent = 0; drawOverlay(); }
}
async function act(n, e) {
  if (Math.abs(n) > HALF - 50 || Math.abs(e) > HALF - 50) return log("that's outside the valley", "err");
  if (action === "spawn" || action === "launch") {
    try { const s = await send("spawn", { n, e, alt: 120, heading: 0, launch: action === "launch" }); select(s.name); } catch (er) { log(er.message, "err"); }
    setAction(null);
  } else if (!selected) log("select a drone first", "err");
  else if (action === "goto") { cmd(selected, "goto", { n, e }); setAction(null); }
  else if (action === "orbit") { cmd(selected, "orbit", { n, e, radius: +$("inRad").value || 120 }); setAction(null); }
  else if (action === "sethome") { cmd(selected, "sethome", { n, e }); setAction(null); }
  else if (action === "mission") { pendingWps.push([n, e]); $("wpCount").textContent = pendingWps.length; drawOverlay(); }
}
document.querySelectorAll("[data-a]").forEach((b) => b.onclick = () => setAction(action === b.dataset.a ? null : b.dataset.a));
document.querySelectorAll("[data-c]").forEach((b) => b.onclick = () => selected && cmd(selected, b.dataset.c));
$("spawnBtn").onclick = () => setAction(action === "spawn" ? null : "spawn");
$("launchBtn").onclick = () => setAction(action === "launch" ? null : "launch");
$("setAlt").onclick = () => selected && cmd(selected, "altitude", { alt: +$("inAlt").value });
$("setSpd").onclick = () => selected && cmd(selected, "speed", { speed: +$("inSpd").value });
$("setFollow").onclick = () => selected && $("selLead").value && cmd(selected, "follow", { leader: $("selLead").value });
$("removeBtn").onclick = async () => { if (selected && confirm(`Remove ${selected}?`)) { try { await send("remove", { name: selected }); } catch (e) { log(e.message, "err"); } } };
$("camBtn").onclick = () => setFollow(!followCam);
$("wpSend").onclick = async () => {
  if (!selected || !pendingWps.length) return;
  await cmd(selected, "mission", { waypoints: pendingWps.map(([n, e]) => [n, e, null]), loop: $("wpLoop").checked });
  setAction(null);
};
$("wpClear").onclick = () => { pendingWps = []; $("wpCount").textContent = 0; drawOverlay(); };
$("trees").onchange = () => { if (trees) trees.visible = $("trees").checked; };
addEventListener("keydown", (e) => { if (e.key === "Escape") setAction(null); });
$("hintCancel").onclick = () => setAction(null);

// ------------------------------------------------------------------ squads: formation, combat, watch cameras
const SHAPES = { v: "V", echelon: "ECHELON", line: "LINE", column: "COLUMN", diamond: "DIAMOND", ring: "RING", off: "BREAK UP" };
$("shapes").innerHTML = Object.entries(SHAPES).map(([k, l]) => `<button data-s="${k}">${l}</button>`).join("");
let group = "blue", shape = null;
async function form(s) {
  try {
    await send("formation", { shape: s, group, spacing: +$("spacing").value });
    shape = s === "off" ? null : s;
    if (shape) setWatch(group);
  } catch (e) { log(e.message, "err"); toast(e.message); }
}
document.querySelectorAll("#shapes button").forEach((b) => b.onclick = () => form(b.dataset.s));
document.querySelectorAll("#groups button").forEach((b) => b.onclick = () => {
  group = b.dataset.g; shape = null;
  document.querySelectorAll("#groups button").forEach((x) => x.classList.toggle("on", x === b));
});
$("spacing").oninput = () => { $("spacingTxt").textContent = `${$("spacing").value} m`; };
$("spacing").onchange = () => { if (shape) form(shape); };
document.querySelectorAll("#watch button").forEach((b) => b.onclick = () => {
  if (b.dataset.w2 === "fight" && !fighting) return toast("turn combat on first");
  setWatch(b.dataset.w2 === "fight" ? "fight" : group);
});
$("combatBtn").onclick = async () => {
  const on = !fighting;
  try { await send("combat", { on }); if (on) { fighting = true; setWatch("fight"); if (phone.matches) openSheet(null); } }
  catch (e) { log(e.message, "err"); toast(e.message); }
};
let toastT = 0;
function toast(text) {
  let el = $("toast");
  if (!el) { el = document.createElement("div"); el.id = "toast"; document.body.appendChild(el); }
  el.textContent = text; el.classList.add("show");
  clearTimeout(toastT); toastT = setTimeout(() => el.classList.remove("show"), 3500);
}

// watch: the camera tracks a formation's leader, or the middle of the fight; zooming by hand takes over the distance
function setWatch(w) {
  watch = w; watchZoom = true; flySeq++;
  followCam = false; $("camBtn").classList.remove("on");
}
controls.addEventListener("start", () => { watchZoom = false; });
function watched() {
  const all = [...drones.values()].filter((d) => d.s.status === "flying");
  if (watch === "fight") return all.filter((d) => d.s.fighting);
  return all.filter((d) => watch === "all" || (d.s.team || "fleet") === watch);
}
function watchStep(dt) {
  const ds = watched();
  if (!ds.length) return;
  const lead = watch !== "fight" && ds.find((d) => d.s.leading), at = new THREE.Vector3();
  if (lead) at.copy(lead.pos); else { ds.forEach((d) => at.add(d.pos)); at.divideScalar(ds.length); }
  let spread = 0;
  ds.forEach((d) => { const r = d.pos.distanceTo(at); if (!lead || r < 250) spread = Math.max(spread, r); });
  const k = 1 - Math.exp(-dt * 5), move = at.sub(controls.target).multiplyScalar(k);
  controls.target.add(move); camera.position.add(move);
  if (!watchZoom) return;
  const off = camera.position.clone().sub(controls.target), fit = 1.05 / (Math.tan(camera.fov / 2 * D2R) * Math.min(camera.aspect, 1));
  const want = THREE.MathUtils.clamp(spread * fit, 90, 1500);
  off.setLength(off.length() + (want - off.length()) * (1 - Math.exp(-dt * 1.8)));
  camera.position.copy(controls.target).add(off);
}

// ------------------------------------------------------------------ phone layout: one sheet at a time, opened from the tab bar
function openSheet(name) {
  sheet = name;
  document.body.dataset.sheet = name || "";
  document.querySelectorAll("#tabs button").forEach((b) => b.classList.toggle("on", b.dataset.tab === name));
  $("fleet").scrollTop = 0;
  if (name === "drone" && !selected && lastState && lastState.drones.length) select(lastState.drones[0].name);
  if (name === "log") $("log").scrollTop = $("log").scrollHeight;
  inset();
}
document.querySelectorAll("#tabs button").forEach((b) => b.onclick = () => openSheet(sheet === b.dataset.tab ? null : b.dataset.tab));
const sheetEl = () => (!phone.matches || !sheet ? null : $(sheet === "drone" ? "detail" : sheet === "log" ? "console" : "fleet"));
function inset() {                                   // keep the view centred in what the open sheet leaves visible
  const el = sheetEl(), r = el && el.getBoundingClientRect(), w = innerWidth, h = innerHeight;
  if (!r || !r.height) return camera.clearViewOffset();
  const side = r.width < w * 0.7;
  camera.setViewOffset(w, h, side ? (w - r.left) / 2 : 0, side ? 0 : (h - r.top) / 2, w, h);
}
new ResizeObserver(inset).observe($("fleet"));
new ResizeObserver(inset).observe($("detail"));
new ResizeObserver(inset).observe($("console"));
function layout() {
  const p = phone.matches;
  document.body.classList.toggle("phone", p);
  if (p) { $("sSquads").appendChild($("warp")); $("sMap").append(mini, $("treesLbl")); }
  else { $("top").insertBefore($("warp"), $("combatBtn")); document.body.appendChild(mini); $("legend").appendChild($("treesLbl")); }
  $("cmd").placeholder = p ? "type 'help'" : "type 'help' · e.g. goto alpha wind_farm · formation v all · combat on";
  openSheet(null);
}
phone.addEventListener("change", layout);
layout();
if (window.visualViewport) visualViewport.addEventListener("resize", () => {      // lift the sheet above the keyboard
  document.body.style.setProperty("--kb", `${Math.max(0, innerHeight - visualViewport.height)}px`);
});
document.querySelectorAll("#warp button").forEach((b) => b.onclick = async () => {
  try { await send("warp", { warp: +b.dataset.w }); }
  catch (e) { log(e.message, "err"); }
});

function setFollow(on) {
  followCam = on && !!selected;
  if (on) { watch = null; flySeq++; }
  $("camBtn").classList.toggle("on", followCam);
  const d = selected && drones.get(selected);
  if (followCam && d) {
    const h = d.s.heading * D2R;
    controls.target.copy(d.pos);
    camera.position.copy(d.pos).add(new THREE.Vector3(-Math.sin(h) * 8, 3, Math.cos(h) * 8));
  }
}
function flyTo(n, e, dist = 1200) {
  setFollow(false);
  watch = null;
  const seq = ++flySeq;
  const to = V(n, e, ground(n, e)), from = controls.target.clone();
  const off = camera.position.clone().sub(from).setLength(dist);
  const camFrom = camera.position.clone(), t0 = performance.now();
  const step = (now) => {
    if (seq !== flySeq) return;
    const k = Math.min(1, (now - t0) / 1200), s = k < 0.5 ? 2 * k * k : 1 - Math.pow(-2 * k + 2, 2) / 2;
    controls.target.lerpVectors(from, to, s);
    camera.position.lerpVectors(camFrom, to.clone().add(off), s);
    if (k < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

// picking: march the camera ray over the height field
const ray = new THREE.Raycaster(), mouse = new THREE.Vector2();
function pick(ev) {
  if (!G) return null;
  mouse.set((ev.clientX / innerWidth) * 2 - 1, -(ev.clientY / innerHeight) * 2 + 1);
  ray.setFromCamera(mouse, camera);
  const o = ray.ray.origin, d = ray.ray.direction, p = new THREE.Vector3();
  const above = (t) => { p.copy(o).addScaledVector(d, t); return p.y - top(-p.z, p.x); };
  let t0 = 0, t = 0;
  for (let i = 0; i < 6000 && t < 25000; i++) {
    const h = above(t);
    if (h <= 0) {
      let a = t0, b = t;
      for (let k = 0; k < 20; k++) { const m = (a + b) / 2; above(m) > 0 ? (a = m) : (b = m); }
      p.copy(o).addScaledVector(d, b);
      const n = -p.z, e = p.x;
      return Math.abs(n) <= HALF && Math.abs(e) <= HALF ? [n, e] : null;
    }
    t0 = t; t += Math.max(2, h * 0.5);
  }
  return null;
}
let down = null;
canvas.addEventListener("pointerdown", (e) => { down = e.isPrimary ? [e.clientX, e.clientY] : null; });    // a second finger is a pinch
canvas.addEventListener("pointerup", (e) => {
  if (!down || !e.isPrimary || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > (e.pointerType === "touch" ? 12 : 5)) return;
  const p = pick(e);
  if (p && action) act(p[0], p[1]);
});
let hoverT = 0;
canvas.addEventListener("pointermove", (e) => {
  const now = performance.now();
  if (now - hoverT < 120 || e.pointerType === "touch") return;
  hoverT = now;
  const p = pick(e);
  $("cursor").textContent = p ? `${p[0].toFixed(0)} N  ${p[1].toFixed(0)} E · ${surfaceAt(p[0], p[1])} · ground ${ground(p[0], p[1]).toFixed(0)} m` : "";
});

// console
const history = []; let hi = 0;
$("cmdForm").onsubmit = async (e) => {
  e.preventDefault();
  const text = $("cmd").value.trim();
  if (!text) return;
  history.push(text); hi = history.length;
  $("cmd").value = "";
  log(`matrix> ${text}`, "me");
  try {
    const r = await send("console", { text });
    if (r && r.help) r.help.split("\n").forEach((l) => log(l, "ok"));
    else if (Array.isArray(r)) log(`ok · ${r.length} drones`, "ok");
    else if (r && r.name) { log(`ok · ${r.name} ${r.mode}`, "ok"); select(r.name); }
    else if (r && r.airfield) log("places: " + Object.keys(r).map(pretty).join(", "), "ok");
    else log(`ok · ${JSON.stringify(r)}`, "ok");
  } catch (er) { log(er.message || String(er), "err"); }
};
$("cmd").addEventListener("keydown", (e) => {
  if (e.key === "ArrowUp" && hi > 0) { $("cmd").value = history[--hi]; e.preventDefault(); }
  if (e.key === "ArrowDown") { hi = Math.min(history.length, hi + 1); $("cmd").value = history[hi] || ""; }
});

// header digital rain
const rain = $("rain"), rc = rain.getContext("2d");
let drops = [];
function rainSize() { rain.width = rain.clientWidth; rain.height = rain.clientHeight; drops = Array(Math.ceil(rain.width / 12)).fill(0).map(() => Math.random() * 6); }
setInterval(() => {
  if (phone.matches) return;
  rc.fillStyle = "rgba(0,0,0,.25)"; rc.fillRect(0, 0, rain.width, rain.height);
  rc.fillStyle = "#00ff9c"; rc.font = "11px monospace";
  drops.forEach((y, i) => { rc.fillText(String.fromCharCode(0x30a0 + Math.random() * 96), i * 12, y * 12); drops[i] = y * 12 > rain.height && Math.random() > 0.9 ? 0 : y + 1; });
}, 90);

// ------------------------------------------------------------------ frame loop
function resize() {
  renderer.setSize(innerWidth, innerHeight, false); camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix(); inset(); rainSize();
}
addEventListener("resize", resize);
resize();
const tmp = new THREE.Vector3();
function project(p, el, yOff = 0) {
  tmp.copy(p).project(camera);
  if (tmp.z > 1 || Math.abs(tmp.x) > 1.1 || Math.abs(tmp.y) > 1.1) { el.style.display = "none"; return false; }
  el.style.display = "";
  el.style.left = `${(tmp.x + 1) / 2 * innerWidth}px`;
  el.style.top = `${(1 - tmp.y) / 2 * innerHeight + yOff}px`;
  return true;
}
let miniT = 0, frameT = 0;
function frame(now) {
  const dt = Math.min((now - frameT) / 1000, 0.1); frameT = now;
  requestAnimationFrame(frame);
  const prevTarget = controls.target.clone();
  drones.forEach((d) => placeDrone(d, now, dt));
  const d = selected && drones.get(selected);
  if (followCam && d) { camera.position.add(d.pos.clone().sub(prevTarget)); controls.target.copy(d.pos); }
  if (watch) watchStep(dt);
  drawTracers(now); drawFlashes(now);
  controls.update();
  // keep the camera above the ground
  const floor = top(-camera.position.z, camera.position.x) + 3;
  if (camera.position.y < floor) camera.position.y = floor;
  drones.forEach((dr) => {
    const s = dr.s;
    const big = dr.px > 14;                          // big enough to see: no dot over it, label above it
    if (!project(dr.pos, dr.lbl, big ? -dr.px * 0.25 : 0)) return;
    const cls = `lbl ${s.team || ""} ${s.name === selected ? "sel" : ""} ${s.status !== "flying" ? "crashed" : ""} ${followCam && s.name === selected ? "follow" : ""} ${big ? "big" : ""}`;
    const html = `${esc(s.name.toUpperCase())}<small>${s.status === "flying" ? s.mode : s.status} · ${s.agl.toFixed(0)}m</small>`;
    if (cls !== dr.cls) dr.lbl.className = dr.cls = cls;             // only on change, or taps get lost
    if (html !== dr.html) dr.lbl.innerHTML = dr.html = html;
  });
  const shown = [...drones.values()].filter((dr) => dr.lbl.style.display !== "none")
    .map((dr) => ({ dr, x: parseFloat(dr.lbl.style.left), y: parseFloat(dr.lbl.style.top) })).sort((a, b) => b.y - a.y);
  for (let i = 0; i < shown.length; i++) for (let j = 0; j < i; j++) {
    if (Math.abs(shown[i].x - shown[j].x) < 70 && Math.abs(shown[i].y - shown[j].y) < (phone.matches ? 16 : 30)) { shown[i].y = shown[j].y - (phone.matches ? 16 : 30); shown[i].dr.lbl.style.top = `${shown[i].y}px`; }
  }
  const camD = camera.position.distanceTo(controls.target);
  placeLabels.forEach(({ l, p }) => { if (project(p, l)) l.style.opacity = camera.position.distanceTo(p) < 9000 && camD > 150 ? 1 : 0; });
  if (now - miniT > 100 && (!phone.matches || sheet === "map")) { drawMinimap(); miniT = now; }
  renderer.render(scene, camera);
}

// start: overview of the valley from the south-east; deep links ?view=n,e,dist ?place=NAME ?follow=NAME
camera.position.set(2600, 2300, 4200);
controls.target.set(-200, 60, 200);
const qs = new URLSearchParams(location.search);
Promise.all([loadWorld(), loadStork().catch((e) => console.warn("Stork mesh failed to load:", e))]).then(() => {
  if (qs.get("view")) { const [n, e, dist] = qs.get("view").split(",").map(Number); controls.target.copy(V(n, e, ground(n, e))); camera.position.copy(controls.target).add(new THREE.Vector3(0.5, 0.45, 0.75).setLength(dist || 1200)); }
  if (qs.get("place") && W.places[qs.get("place")]) { const [n, e] = W.places[qs.get("place")]; controls.target.copy(V(n, e, ground(n, e))); camera.position.copy(controls.target).add(new THREE.Vector3(0.5, 0.45, 0.75).setLength(+qs.get("dist") || 900)); }
  if (qs.get("follow")) {
    const want = qs.get("follow");
    const wait = setInterval(() => { if (drones.get(want)) { select(want); setFollow(true); clearInterval(wait); } }, 200);
  }
  connect();
});
requestAnimationFrame(frame);
