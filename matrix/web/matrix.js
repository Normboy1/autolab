// MATRIX: drone command center over the Ridgeview valley (the aerosim open world, 6 x 6 km, flat, no globe).
// World axes in three.js: x = east, y = up, z = south (so north is -z). Units: metres.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const $ = (id) => document.getElementById(id);
const D2R = Math.PI / 180;
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const V = (n, e, h) => new THREE.Vector3(e, h, -n);
const pretty = (k) => k.replace(/_/g, " ");

// ------------------------------------------------------------------ renderer, camera, light
const canvas = $("world");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, logarithmicDepthBuffer: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
const scene = new THREE.Scene();
const SKY = new THREE.Color(0xa9c6da);
scene.background = SKY;
scene.fog = new THREE.Fog(SKY, 2500, 13000);
const camera = new THREE.PerspectiveCamera(50, 1, 0.5, 40000);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.dampingFactor = 0.09;
controls.screenSpacePanning = false;
controls.minDistance = 6;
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
      mc.strokeStyle = "rgba(0,255,156,.45)"; mc.beginPath();
      d.trailPts.forEach((p, i) => { const [a, b] = m2p(p[0], p[1]); i ? mc.lineTo(a, b) : mc.moveTo(a, b); });
      mc.stroke();
    }
    mc.fillStyle = d.s.status !== "flying" ? "#ff4d5e" : d.s.name === selected ? "#fff" : "#00ff9c";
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
mini.addEventListener("click", (ev) => { const [n, e] = miniPick(ev); action ? act(n, e) : flyTo(n, e); });

// ------------------------------------------------------------------ drones
function droneModel() {
  // Stork-like silhouette in metres, body axes: x forward, y right, z down
  const g = new THREE.Group();
  const m = new THREE.MeshPhongMaterial({ color: 0xeef3ef, emissive: 0x0a2a1a, shininess: 40 });
  const acc = new THREE.MeshPhongMaterial({ color: 0x00ff9c, emissive: 0x00994f });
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

const drones = new Map();
let selected = null, followCam = false, lastState = null, warp = 1;
const trailMat = new THREE.LineBasicMaterial({ color: 0x00ff9c, transparent: true, opacity: 0.8 });
const dropMat = new THREE.LineBasicMaterial({ color: 0x00ff9c, transparent: true, opacity: 0.35 });

function ensureDrone(s) {
  let d = drones.get(s.name);
  if (d) return d;
  const frame = new THREE.Group();
  frame.matrixAutoUpdate = false;
  frame.matrix.copy(NED);
  const body = droneModel();
  frame.add(body);
  const holder = new THREE.Group();
  holder.add(frame);
  scene.add(holder);
  const lbl = document.createElement("div");
  lbl.className = "lbl";
  lbl.onclick = () => select(s.name);
  lbl.ondblclick = () => { select(s.name); setFollow(true); };
  $("labels").appendChild(lbl);
  const tg = new THREE.BufferGeometry();
  tg.setAttribute("position", new THREE.BufferAttribute(new Float32Array(3 * 1200), 3));
  tg.setDrawRange(0, 0);
  const trail = new THREE.Line(tg, trailMat);
  trail.frustumCulled = false;
  scene.add(trail);
  const dg = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]);
  const drop = new THREE.Line(dg, dropMat);
  drop.frustumCulled = false;
  scene.add(drop);
  d = { s, lbl, holder, body, trail, drop, trailPts: [], pos: V(s.n, s.e, s.alt), vel: new THREE.Vector3(), at: performance.now() };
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
  const a = d.trail.geometry.attributes.position, pts = d.trailPts.slice(-1200);
  pts.forEach((p, i) => a.setXYZ(i, p[1], p[2], -p[0]));
  a.needsUpdate = true;
  d.trail.geometry.setDrawRange(0, pts.length);
}
function placeDrone(d, now) {
  const s = d.s;
  // dead-reckon between 10 Hz updates so the follow camera stays smooth
  const dt = s.status === "flying" ? Math.min((now - d.at) / 1000 * warp, 0.4 * Math.max(warp, 1)) : 0;
  d.pos.copy(V(s.n, s.e, s.alt)).addScaledVector(d.vel, dt);
  d.holder.position.copy(d.pos);
  d.body.rotation.set(s.roll * D2R, s.pitch * D2R, s.heading * D2R, "ZYX");
  const dist = camera.position.distanceTo(d.pos);
  d.body.scale.setScalar(Math.max(1, dist * (followCam && s.name === selected ? 0.004 : 0.011)));
  const a = d.drop.geometry.attributes.position;
  a.setXYZ(0, d.pos.x, d.pos.y, d.pos.z); a.setXYZ(1, d.pos.x, top(-d.pos.z, d.pos.x), d.pos.z); a.needsUpdate = true;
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
      (msg.log || []).forEach(onEvent);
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
    d.s = s; d.at = now;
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
  renderFleet(st.drones);
  if (selected) renderDetail();
  drawOverlay();
}
function where(s) {
  let best = null, bd = 1e9;
  if (W) for (const [k, [n, e]] of Object.entries(W.places)) { const dd = Math.hypot(s.n - n, s.e - e); if (dd < bd) { bd = dd; best = k; } }
  return best && bd < 700 ? `near ${pretty(best)}` : `${s.n.toFixed(0)} N ${s.e.toFixed(0)} E`;
}
function renderFleet(list) {
  const el = $("fleetList");
  el.innerHTML = list.map((s) => `<div class="card ${s.name === selected ? "sel" : ""} ${s.status !== "flying" ? "crashed" : ""}" data-n="${esc(s.name)}">
      <span class="n">${esc(s.name.toUpperCase())}</span><span class="m">${s.status === "flying" ? s.mode : s.status.toUpperCase()}</span>
      <div class="s">${s.agl.toFixed(0)} m AGL · ${s.airspeed.toFixed(1)} m/s · ${esc(where(s))}</div>
      <div class="bb"><i style="width:${s.battery}%;background:${s.battery < 20 ? "var(--bad)" : s.battery < 40 ? "var(--warn)" : ""}"></i></div></div>`).join("");
  el.querySelectorAll(".card").forEach((c) => { c.onclick = () => select(c.dataset.n); c.ondblclick = () => { select(c.dataset.n); setFollow(true); }; });
}
function select(name) {
  selected = name;
  $("detail").classList.toggle("hidden", !name);
  if (!name) { setFollow(false); drawOverlay(); return; }
  const d = drones.get(name);
  if (d) { $("inAlt").value = d.s.alt_cmd; $("inSpd").value = d.s.speed_cmd; }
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
function onEvent(ev) {
  const t = `<span class="t">[${fmtT(ev.t)}]</span> `;
  if (ev.kind === "drone") log(`${t}<b>${esc(ev.drone)}</b>: ${esc(ev.text)}`, /crash/.test(ev.text) ? "err" : "drone", true);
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
  const hints = { goto: "click the ground: fly there", orbit: "click the ground: orbit there", mission: "click to add waypoints, then SEND",
    sethome: "click the ground: new home", spawn: "click the ground: a new drone appears 120 m above it",
    launch: "click the ground: hand-launch a new drone from there" };
  $("hint").textContent = (hints[a] || "") + "  ·  Esc to cancel";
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
document.querySelectorAll("#warp button").forEach((b) => b.onclick = async () => {
  try { await send("warp", { warp: +b.dataset.w }); document.querySelectorAll("#warp button").forEach((x) => x.classList.toggle("on", x === b)); }
  catch (e) { log(e.message, "err"); }
});

function setFollow(on) {
  followCam = on && !!selected;
  $("camBtn").classList.toggle("on", followCam);
  const d = selected && drones.get(selected);
  if (followCam && d) {
    const h = d.s.heading * D2R;
    controls.target.copy(d.pos);
    camera.position.copy(d.pos).add(new THREE.Vector3(-Math.sin(h) * 30, 9, Math.cos(h) * 30));
  }
}
function flyTo(n, e, dist = 1200) {
  setFollow(false);
  const to = V(n, e, ground(n, e)), from = controls.target.clone();
  const off = camera.position.clone().sub(from).setLength(dist);
  const camFrom = camera.position.clone(), t0 = performance.now();
  const step = (now) => {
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
canvas.addEventListener("pointerdown", (e) => { down = [e.clientX, e.clientY]; });
canvas.addEventListener("pointerup", (e) => {
  if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 5) return;
  const p = pick(e);
  if (p && action) act(p[0], p[1]);
});
let hoverT = 0;
canvas.addEventListener("pointermove", (e) => {
  const now = performance.now();
  if (now - hoverT < 120) return;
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
  rc.fillStyle = "rgba(0,0,0,.25)"; rc.fillRect(0, 0, rain.width, rain.height);
  rc.fillStyle = "#00ff9c"; rc.font = "11px monospace";
  drops.forEach((y, i) => { rc.fillText(String.fromCharCode(0x30a0 + Math.random() * 96), i * 12, y * 12); drops[i] = y * 12 > rain.height && Math.random() > 0.9 ? 0 : y + 1; });
}, 90);

// ------------------------------------------------------------------ frame loop
function resize() {
  renderer.setSize(innerWidth, innerHeight, false); camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix(); rainSize();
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
let miniT = 0;
function frame(now) {
  requestAnimationFrame(frame);
  const prevTarget = controls.target.clone();
  drones.forEach((d) => placeDrone(d, now));
  const d = selected && drones.get(selected);
  if (followCam && d) { camera.position.add(d.pos.clone().sub(prevTarget)); controls.target.copy(d.pos); }
  controls.update();
  // keep the camera above the ground
  const floor = top(-camera.position.z, camera.position.x) + 3;
  if (camera.position.y < floor) camera.position.y = floor;
  drones.forEach((dr) => {
    const s = dr.s;
    if (!project(dr.pos, dr.lbl)) return;
    dr.lbl.className = `lbl ${s.name === selected ? "sel" : ""} ${s.status !== "flying" ? "crashed" : ""} ${followCam && s.name === selected ? "follow" : ""}`;
    dr.lbl.innerHTML = `${esc(s.name.toUpperCase())}<small>${s.status === "flying" ? s.mode : s.status} · ${s.agl.toFixed(0)}m</small>`;
  });
  const shown = [...drones.values()].filter((dr) => dr.lbl.style.display !== "none")
    .map((dr) => ({ dr, x: parseFloat(dr.lbl.style.left), y: parseFloat(dr.lbl.style.top) })).sort((a, b) => b.y - a.y);
  for (let i = 0; i < shown.length; i++) for (let j = 0; j < i; j++) {
    if (Math.abs(shown[i].x - shown[j].x) < 70 && Math.abs(shown[i].y - shown[j].y) < 30) { shown[i].y = shown[j].y - 30; shown[i].dr.lbl.style.top = `${shown[i].y}px`; }
  }
  const camD = camera.position.distanceTo(controls.target);
  placeLabels.forEach(({ l, p }) => { if (project(p, l)) l.style.opacity = camera.position.distanceTo(p) < 9000 && camD > 150 ? 1 : 0; });
  if (now - miniT > 100) { drawMinimap(); miniT = now; }
  renderer.render(scene, camera);
}

// start: overview of the valley from the south-east; deep links ?view=n,e,dist ?place=NAME ?follow=NAME
camera.position.set(2600, 2300, 4200);
controls.target.set(-200, 60, 200);
const qs = new URLSearchParams(location.search);
loadWorld().then(() => {
  if (qs.get("view")) { const [n, e, dist] = qs.get("view").split(",").map(Number); controls.target.copy(V(n, e, ground(n, e))); camera.position.copy(controls.target).add(new THREE.Vector3(0.5, 0.45, 0.75).setLength(dist || 1200)); }
  if (qs.get("place") && W.places[qs.get("place")]) { const [n, e] = W.places[qs.get("place")]; controls.target.copy(V(n, e, ground(n, e))); camera.position.copy(controls.target).add(new THREE.Vector3(0.5, 0.45, 0.75).setLength(+qs.get("dist") || 900)); }
  if (qs.get("follow")) {
    const want = qs.get("follow");
    const wait = setInterval(() => { if (drones.get(want)) { select(want); setFollow(true); clearInterval(wait); } }, 200);
  }
  connect();
});
requestAnimationFrame(frame);
