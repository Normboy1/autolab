// MATRIX — drone command center. Globe in km, centred at the origin; lat/lon mapped like three.js's
// SphereGeometry UVs so the equirectangular NASA texture lines up.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const R = 6371.0;                       // display radius, km
const RE = 6371008.8;                   // m, for local offsets
const $ = (id) => document.getElementById(id);
const D2R = Math.PI / 180;

// ------------------------------------------------------------------ scene
const canvas = $("globe");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, logarithmicDepthBuffer: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(45, 1, 0.005, 200000);
camera.position.set(-9000, 9000, 14000);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.minDistance = R + 0.5;
controls.maxDistance = 60000;
controls.enablePan = false;

let exag = 5;
const tex = new THREE.TextureLoader();
const earthMap = tex.load("/data/earth.jpg");
earthMap.colorSpace = THREE.SRGBColorSpace;
earthMap.anisotropy = 8;
const elevMap = tex.load("/data/elevation_web.png");
const earthMat = new THREE.MeshPhongMaterial({ map: earthMap, displacementMap: elevMap, displacementScale: 6.4 * exag,
  bumpMap: elevMap, bumpScale: 3, shininess: 6, specular: new THREE.Color(0x112233) });
const earth = new THREE.Mesh(new THREE.SphereGeometry(R, 720, 360), earthMat);
scene.add(earth);

// atmosphere: fresnel glow on a slightly larger back-faced sphere
const atmo = new THREE.Mesh(new THREE.SphereGeometry(R * 1.018, 128, 64), new THREE.ShaderMaterial({
  side: THREE.BackSide, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
  vertexShader: `varying vec3 vN; varying vec3 vP; void main(){ vN = normalize(normalMatrix*normal);
    vec4 p = modelViewMatrix*vec4(position,1.0); vP = p.xyz; gl_Position = projectionMatrix*p; }`,
  fragmentShader: `varying vec3 vN; varying vec3 vP; void main(){ float f = pow(0.72 - dot(vN, normalize(-vP)), 3.0);
    gl_FragColor = vec4(0.25, 0.7, 1.0, 1.0) * clamp(f, 0.0, 1.0) * 0.75; }`,
}));
scene.add(atmo);

// stars
{
  const n = 4000, p = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const v = new THREE.Vector3().randomDirection().multiplyScalar(90000 + Math.random() * 40000);
    p.set([v.x, v.y, v.z], i * 3);
  }
  const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.BufferAttribute(p, 3));
  scene.add(new THREE.Points(g, new THREE.PointsMaterial({ color: 0xbbddff, size: 1.3, sizeAttenuation: false })));
}

// sun at its real position for the current UTC time
const sun = new THREE.DirectionalLight(0xfff6e8, 3.0);
scene.add(sun);
scene.add(new THREE.AmbientLight(0x6688aa, 1.1));
let realSun = false;
function placeSun() {
  if (!realSun) {                                   // daylight wherever you look: sun over the camera's shoulder
    const c = camera.position.clone().normalize();
    sun.position.copy(c.add(new THREE.Vector3(0.3, 0.5, 0.2)).normalize().multiplyScalar(20));
    return;
  }
  const now = new Date();
  const start = Date.UTC(now.getUTCFullYear(), 0, 0);
  const doy = (now - start) / 864e5;
  const decl = -23.44 * Math.cos(2 * Math.PI / 365 * (doy + 10));
  const hrs = now.getUTCHours() + now.getUTCMinutes() / 60;
  sun.position.copy(ll2v(decl, -15 * (hrs - 12), 0).multiplyScalar(20));
}

// ------------------------------------------------------------------ coordinates
function ll2v(lat, lon, hKm = 0) {
  const th = (90 - lat) * D2R, ph = (lon + 180) * D2R, r = R + hKm;
  return new THREE.Vector3(-Math.cos(ph) * Math.sin(th) * r, Math.cos(th) * r, Math.sin(ph) * Math.sin(th) * r);
}
function v2ll(v) {
  const r = v.length();
  const lat = 90 - Math.acos(v.y / r) / D2R;
  let lon = Math.atan2(v.z, -v.x) / D2R - 180;
  lon = ((lon + 540) % 360) - 180;
  return [lat, lon];
}
const hDisp = (altM) => Math.max(altM, 0) * exag / 1000;          // displayed height, km
function offsetLL(lat, lon, n, e) {
  return [lat + n / RE / D2R, lon + e / (RE * Math.cos(lat * D2R)) / D2R];
}
function nedBasis(lat, lon) {                                       // local north/east/down as world vectors
  const up = ll2v(lat, lon).normalize();
  const ph = (lon + 180) * D2R;
  const east = new THREE.Vector3(Math.sin(ph), 0, Math.cos(ph));
  const north = new THREE.Vector3().crossVectors(up, east);
  return [north, east, up.clone().negate()];
}

// ------------------------------------------------------------------ drone visuals
function droneModel() {
  // Stork-like silhouette in metres, body axes x fwd, y right, z down
  const g = new THREE.Group();
  const m = new THREE.MeshPhongMaterial({ color: 0xe8f0ea, emissive: 0x0a2a1a, shininess: 30 });
  const acc = new THREE.MeshPhongMaterial({ color: 0x00ff9c, emissive: 0x00663f });
  const box = (sx, sy, sz, x, y, z, mat = m) => { const b = new THREE.Mesh(new THREE.BoxGeometry(sx, sy, sz), mat); b.position.set(x, y, z); g.add(b); return b; };
  box(1.1, 0.11, 0.11, -0.1, 0, 0);                 // fuselage
  box(0.19, 1.62, 0.025, 0.02, 0, -0.02);          // wing
  box(0.05, 0.3, 0.03, 0.0, 0.66, -0.02, acc);      // wingtip accents
  box(0.05, 0.3, 0.03, 0.0, -0.66, -0.02, acc);
  const t1 = box(0.14, 0.32, 0.015, -0.62, 0.11, -0.08); t1.rotation.x = -0.6;   // V-tail
  const t2 = box(0.14, 0.32, 0.015, -0.62, -0.11, -0.08); t2.rotation.x = 0.6;
  box(0.02, 0.26, 0.02, -0.67, 0, 0, acc);           // prop
  return g;
}

const drones = new Map();      // name -> {s, lbl, frame, body, trail, trailPts}
let selected = null, followCam = false, lastState = null;

function ensureDrone(s) {
  let d = drones.get(s.name);
  if (d) return d;
  const frame = new THREE.Group();
  const body = droneModel();
  frame.add(body);
  scene.add(frame);
  const lbl = document.createElement("div");
  lbl.className = "lbl";
  lbl.onclick = () => select(s.name);
  lbl.ondblclick = () => { select(s.name); setFollow(true); };
  $("labels").appendChild(lbl);
  const trailGeo = new THREE.BufferGeometry();
  trailGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(3 * 3000), 3));
  trailGeo.setDrawRange(0, 0);
  const trail = new THREE.Line(trailGeo, new THREE.LineBasicMaterial({ color: 0x00ff9c, transparent: true, opacity: 0.75 }));
  scene.add(trail);
  d = { s, lbl, frame, body, trail, trailPts: [] };
  drones.set(s.name, d);
  return d;
}

function dropDrone(name) {
  const d = drones.get(name);
  if (!d) return;
  scene.remove(d.frame); scene.remove(d.trail); d.lbl.remove();
  drones.delete(name);
  if (selected === name) select(null);
}

function rebuildTrail(d) {
  const a = d.trail.geometry.attributes.position;
  const pts = d.trailPts.slice(-3000);
  pts.forEach((p, i) => { const v = ll2v(p[0], p[1], hDisp(p[2])); a.setXYZ(i, v.x, v.y, v.z); });
  a.needsUpdate = true;
  d.trail.geometry.setDrawRange(0, pts.length);
  d.trail.geometry.computeBoundingSphere();
}

function placeDrone(d) {
  const s = d.s;
  const pos = ll2v(s.lat, s.lon, hDisp(s.alt));
  const [n, e, dn] = nedBasis(s.lat, s.lon);
  const M = new THREE.Matrix4().makeBasis(n, e, dn).setPosition(pos);
  d.frame.matrixAutoUpdate = false;
  d.frame.matrix.copy(M);
  d.body.rotation.set(s.roll * D2R, s.pitch * D2R, s.heading * D2R, "ZYX");
  const dist = camera.position.distanceTo(pos);
  const k = Math.max(1, dist * (followCam ? 0.03 : 0.014) / 0.0016) * 0.001;   // metres -> km, kept visible when far
  d.body.scale.setScalar(k);
  d.frame.visible = dist < 400;
  d.pos = pos;
}

// selected drone overlays: target, orbit ring, mission, home
const overlay = new THREE.Group();
scene.add(overlay);
const ovMat = new THREE.LineBasicMaterial({ color: 0xffcc33, transparent: true, opacity: 0.9 });
const homeMat = new THREE.LineBasicMaterial({ color: 0x66ccff });
function ringPts(lat, lon, rM, hM, mat) {
  const pts = [];
  for (let i = 0; i <= 64; i++) {
    const a = i / 64 * 2 * Math.PI;
    const [la, lo] = offsetLL(lat, lon, rM * Math.cos(a), rM * Math.sin(a));
    pts.push(ll2v(la, lo, hDisp(hM)));
  }
  return new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), mat);
}
function drawOverlay() {
  overlay.children.forEach((c) => c.geometry && c.geometry.dispose());
  overlay.clear();
  const d = selected && drones.get(selected);
  const pend = pendingWps.map((w) => ll2v(w[0], w[1], hDisp(w[2] ?? 1500)));
  if (pend.length > 1) overlay.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pend), new THREE.LineDashedMaterial({ color: 0xffcc33 })));
  pendingWps.forEach((w) => overlay.add(ringPts(w[0], w[1], 40 * Math.max(1, exag), w[2] ?? 1500, ovMat)));
  if (!d) return;
  const s = d.s, h = s.alt;
  overlay.add(ringPts(s.home[0], s.home[1], 60 * Math.max(1, exag), h, homeMat));
  if (["ORBIT", "GOTO", "RTL"].includes(s.mode)) {
    const t = s.mode === "RTL" ? s.home : s.target;
    overlay.add(ringPts(t[0], t[1], s.orbit_r, h, ovMat));
    if (s.mode !== "ORBIT") overlay.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints([d.pos, ll2v(t[0], t[1], hDisp(h))]), ovMat));
  }
  if (s.mode === "MISSION" && s.mission.length) {
    const pts = [d.pos, ...s.mission.slice(s.mission_i).map((w) => ll2v(w[0], w[1], hDisp(w[2] ?? s.alt_cmd + (s.alt - s.agl))))];
    overlay.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), ovMat));
  }
}

// ------------------------------------------------------------------ server link
let ws = null, rid = 0;
const pending = new Map();
function connect() {
  ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws${location.search}`);
  ws.onopen = () => { $("conn").classList.add("ok"); send("stream", { rate: 10 }); log("link up", "ok"); };
  ws.onclose = () => { $("conn").classList.remove("ok"); log("link lost — retrying", "err"); setTimeout(connect, 1500); };
  ws.onmessage = (m) => {
    const msg = JSON.parse(m.data);
    if (msg.type === "state") onState(msg);
    else if (msg.type === "event") onEvent(msg);
    else if (msg.type === "response") {
      const p = pending.get(msg.id); pending.delete(msg.id);
      if (p) msg.ok ? p.res(msg.result) : p.rej(msg.error);
    } else if (msg.type === "hello") {
      log(`connected to Matrix · elevation ${msg.elevation}`, "ok");
      for (const [n, pts] of Object.entries(msg.trails || {})) trailSeed[n] = pts;
      (msg.log || []).forEach(onEvent);
    }
  };
}
const trailSeed = {};
function send(op, params = {}) {
  return new Promise((res, rej) => {
    if (!ws || ws.readyState !== 1) return rej({ message: "not connected" });
    const id = ++rid; pending.set(id, { res, rej });
    ws.send(JSON.stringify({ id, op, params }));
  });
}
async function cmd(name, c, extra = {}) {
  try { await send("command", { name, cmd: c, ...extra }); }
  catch (e) { log(`${name} ${c}: ${e.message}`, "err"); }
}

// ------------------------------------------------------------------ state
function fmtT(t) { const s = Math.floor(t); return [s / 3600, (s % 3600) / 60, s % 60].map((x) => String(Math.floor(x)).padStart(2, "0")).join(":"); }
function onState(st) {
  lastState = st;
  $("simtime").textContent = fmtT(st.t);
  $("rate").textContent = `sim ×${st.warp} · running ×${st.rate}`;
  const names = new Set(st.drones.map((d) => d.name));
  for (const n of [...drones.keys()]) if (!names.has(n)) dropDrone(n);
  for (const s of st.drones) {
    const d = ensureDrone(s);
    d.s = s;
    if (trailSeed[s.name]) { d.trailPts = trailSeed[s.name].slice(); delete trailSeed[s.name]; rebuildTrail(d); }
    const last = d.trailPts[d.trailPts.length - 1];
    if (!last || Math.abs(last[0] - s.lat) + Math.abs(last[1] - s.lon) > 2e-5) {
      d.trailPts.push([s.lat, s.lon, s.alt]);
      if (d.trailPts.length > 3000) d.trailPts.shift();
      rebuildTrail(d);
    }
  }
  $("count").textContent = `${st.drones.length} drone${st.drones.length === 1 ? "" : "s"}`;
  renderFleet(st.drones);
  if (selected) renderDetail();
  drones.forEach(placeDrone);
  drawOverlay();
}

function renderFleet(list) {
  const el = $("fleetList");
  el.innerHTML = list.map((s) => `<div class="card ${s.name === selected ? "sel" : ""} ${s.status !== "flying" ? "crashed" : ""}" data-n="${esc(s.name)}">
      <span class="n">${esc(s.name.toUpperCase())}</span><span class="m">${s.status === "flying" ? s.mode : s.status.toUpperCase()}</span>
      <div class="s">${s.agl.toFixed(0)} m AGL · ${s.airspeed.toFixed(1)} m/s · ${s.lat.toFixed(3)}, ${s.lon.toFixed(3)}</div>
      <div class="bb"><i style="width:${s.battery}%;background:${s.battery < 20 ? "var(--bad)" : s.battery < 40 ? "var(--warn)" : ""}"></i></div></div>`).join("");
  el.querySelectorAll(".card").forEach((c) => { c.onclick = () => select(c.dataset.n); c.ondblclick = () => { select(c.dataset.n); setFollow(true); }; });
}
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function select(name) {
  selected = name;
  $("detail").classList.toggle("hidden", !name);
  if (!name) { setFollow(false); return; }
  const d = drones.get(name);
  if (d) { $("inAlt").value = d.s.alt_cmd; $("inSpd").value = d.s.speed_cmd; }
  const sel = $("selLead");
  sel.innerHTML = [...drones.keys()].filter((n) => n !== name).map((n) => `<option>${esc(n)}</option>`).join("");
  if (lastState) renderFleet(lastState.drones);
  renderDetail();
}

function renderDetail() {
  const d = drones.get(selected);
  if (!d) return;
  const s = d.s;
  $("dName").textContent = s.name.toUpperCase();
  $("dMode").textContent = s.status === "flying" ? s.mode + (s.follow ? ` → ${s.follow}` : "") : s.status.toUpperCase();
  const rows = [["LAT", s.lat.toFixed(5)], ["LON", s.lon.toFixed(5)], ["ALT MSL", `${s.alt.toFixed(0)} m`], ["AGL", `${s.agl.toFixed(0)} m`],
    ["AIRSPD", `${s.airspeed.toFixed(1)} m/s`], ["GND SPD", `${s.groundspeed.toFixed(1)} m/s`], ["V/S", `${s.vs.toFixed(1)} m/s`],
    ["HDG", `${s.heading.toFixed(0)}°`], ["THR", `${(s.throttle * 100).toFixed(0)} %`], ["BATT V", `${s.volts.toFixed(2)} V`]];
  $("tele").innerHTML = rows.map(([k, v]) => `<span>${k}</span><span>${v}</span>`).join("");
  $("battBar").style.width = `${s.battery}%`;
  $("battTxt").textContent = `battery ${s.battery.toFixed(0)} %`;
  drawADI(s.roll, s.pitch);
}

function drawADI(roll, pitch) {
  const c = $("adi").getContext("2d"), W = 140, r = 64;
  c.clearRect(0, 0, W, W);
  c.save(); c.translate(W / 2, W / 2);
  c.beginPath(); c.arc(0, 0, r, 0, 2 * Math.PI); c.clip();
  c.rotate(-roll * D2R);
  const py = pitch * 2.2;
  c.fillStyle = "#0b4a7a"; c.fillRect(-100, -200 + py, 200, 200);
  c.fillStyle = "#4a3418"; c.fillRect(-100, py, 200, 200);
  c.strokeStyle = "#fff"; c.lineWidth = 1.5; c.beginPath(); c.moveTo(-100, py); c.lineTo(100, py); c.stroke();
  c.font = "9px monospace"; c.fillStyle = "#cfe";
  for (let p = -30; p <= 30; p += 10) { if (!p) continue; const y = py - p * 2.2; c.beginPath(); c.moveTo(-14, y); c.lineTo(14, y); c.stroke(); c.fillText(p, 17, y + 3); }
  c.restore();
  c.save(); c.translate(W / 2, W / 2);
  c.strokeStyle = "#00ff9c"; c.lineWidth = 3;
  c.beginPath(); c.moveTo(-34, 0); c.lineTo(-10, 0); c.lineTo(0, 7); c.lineTo(10, 0); c.lineTo(34, 0); c.stroke();
  c.beginPath(); c.arc(0, 0, r, 0, 2 * Math.PI); c.strokeStyle = "rgba(0,255,156,.5)"; c.lineWidth = 2; c.stroke();
  c.restore();
}

function onEvent(ev) {
  const t = `<span class="t">[${fmtT(ev.t)}]</span> `;
  if (ev.kind === "drone") log(`${t}<b>${esc(ev.drone)}</b>: ${esc(ev.text)}`, "drone", true);
  else if (ev.kind === "spawn") log(`${t}${esc(ev.drone)} launched at ${(+ev.lat).toFixed(3)}, ${(+ev.lon).toFixed(3)}`, "ev", true);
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
  const hints = { goto: "click the globe: fly there", orbit: "click the globe: orbit there", mission: "click to add waypoints, then SEND",
    sethome: "click the globe: new home", spawn: "click the globe: launch a new drone there" };
  $("hint").textContent = (hints[a] || "") + "  ·  Esc to cancel";
  $("hint").classList.toggle("hidden", !a);
  $("missionBar").classList.toggle("hidden", a !== "mission");
}
document.querySelectorAll("[data-a]").forEach((b) => b.onclick = () => setAction(action === b.dataset.a ? null : b.dataset.a));
document.querySelectorAll("[data-c]").forEach((b) => b.onclick = () => selected && cmd(selected, b.dataset.c));
$("spawnBtn").onclick = () => setAction(action === "spawn" ? null : "spawn");
$("setAlt").onclick = () => selected && cmd(selected, "altitude", { alt: +$("inAlt").value });
$("setSpd").onclick = () => selected && cmd(selected, "speed", { speed: +$("inSpd").value });
$("setFollow").onclick = () => selected && $("selLead").value && cmd(selected, "follow", { leader: $("selLead").value });
$("removeBtn").onclick = async () => { if (selected && confirm(`Remove ${selected}?`)) { try { await send("remove", { name: selected }); } catch (e) { log(e.message, "err"); } } };
$("camBtn").onclick = () => setFollow(!followCam);
$("wpSend").onclick = async () => {
  if (!selected || !pendingWps.length) return;
  await cmd(selected, "mission", { waypoints: pendingWps.map((w) => [w[0], w[1], null]), loop: $("wpLoop").checked });
  pendingWps = []; $("wpCount").textContent = 0; setAction(null);
};
$("wpClear").onclick = () => { pendingWps = []; $("wpCount").textContent = 0; drawOverlay(); };
$("exag").onchange = () => setExag(+$("exag").value);
$("light").onchange = () => { realSun = $("light").value === "real"; placeSun(); };
addEventListener("keydown", (e) => { if (e.key === "Escape") { setAction(null); pendingWps = []; } });
document.querySelectorAll("#warp button").forEach((b) => b.onclick = async () => {
  try { await send("warp", { warp: +b.dataset.w }); document.querySelectorAll("#warp button").forEach((x) => x.classList.toggle("on", x === b)); }
  catch (e) { log(e.message, "err"); }
});

let exagSaved = null;
function setExag(v) {
  exag = v; earthMat.displacementScale = 6.4 * exag; $("exag").value = String(v);
  drones.forEach(rebuildTrail); drawOverlay();
}
function setFollow(on) {
  const was = followCam;
  followCam = on && !!selected;
  if (followCam && !was) { exagSaved = exag; setExag(1); drones.forEach(placeDrone); }
  if (!followCam && was && exagSaved) { setExag(exagSaved); exagSaved = null; }
  $("camBtn").classList.toggle("on", followCam);
  const d = selected && drones.get(selected);
  if (followCam && d && d.pos) {
    controls.minDistance = 0.02;
    const up = d.pos.clone().normalize();
    const [n] = nedBasis(d.s.lat, d.s.lon);
    const hdg = d.s.heading * D2R;
    const back = n.clone().applyAxisAngle(up, -hdg).multiplyScalar(-0.16);
    controls.target.copy(d.pos);
    camera.position.copy(d.pos).add(back).add(up.multiplyScalar(0.05));
    camera.up.copy(d.pos.clone().normalize());
  } else {
    controls.minDistance = R + 0.5;
    controls.target.set(0, 0, 0);
    camera.up.set(0, 1, 0);
    if (camera.position.length() < R + 300) camera.position.setLength(R + 2500);
  }
}

function flyTo(lat, lon, distKm = 900) {
  setFollow(false);
  const target = ll2v(lat, lon, distKm);
  const start = camera.position.clone(), t0 = performance.now();
  const step = (now) => {
    const k = Math.min(1, (now - t0) / 1400), e = k < 0.5 ? 2 * k * k : 1 - Math.pow(-2 * k + 2, 2) / 2;
    const p = start.clone().normalize().lerp(target.clone().normalize(), e).normalize()
      .multiplyScalar(THREE.MathUtils.lerp(start.length(), target.length(), e) + Math.sin(Math.PI * e) * 2500 * (1 - distKm / 9000));
    camera.position.copy(p);
    if (k < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}
const PLACES = [["Denver", 39.74, -104.99], ["Swiss Alps", 46.56, 7.98], ["SF Bay", 37.80, -122.45], ["Mt Fuji", 35.36, 138.73],
  ["London", 51.5, -0.12], ["Grand Canyon", 36.1, -112.1], ["Himalaya", 27.99, 86.93], ["Iceland", 64.9, -18.6], ["Sydney", -33.86, 151.2], ["Whole Earth", 20, -40, 14000]];
$("places").innerHTML = PLACES.map((p, i) => `<button data-i="${i}">${p[0]}</button>`).join("");
$("places").querySelectorAll("button").forEach((b) => b.onclick = () => { const p = PLACES[+b.dataset.i]; flyTo(p[1], p[2], p[3] || 900); });

// globe picking (plain sphere, ignores displacement)
const ray = new THREE.Raycaster(), mouse = new THREE.Vector2();
function pick(ev) {
  mouse.set((ev.clientX / innerWidth) * 2 - 1, -(ev.clientY / innerHeight) * 2 + 1);
  ray.setFromCamera(mouse, camera);
  const o = ray.ray.origin, dvec = ray.ray.direction;
  const b = o.dot(dvec), c = o.lengthSq() - R * R, disc = b * b - c;
  if (disc < 0) return null;
  const t = -b - Math.sqrt(disc);
  if (t < 0) return null;
  return v2ll(o.clone().add(dvec.clone().multiplyScalar(t)));
}
let down = null;
canvas.addEventListener("pointerdown", (e) => { down = [e.clientX, e.clientY]; });
canvas.addEventListener("pointerup", async (e) => {
  if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 5) return;
  const ll = pick(e);
  if (!ll || !action) return;
  const [lat, lon] = ll;
  if (action === "spawn") {
    try { const s = await send("spawn", { lat, lon, alt: 150 }); select(s.name); log(`launched ${s.name}`, "ok"); } catch (er) { log(er.message, "err"); }
    setAction(null);
  } else if (!selected) {
    log("select a drone first", "err");
  } else if (action === "goto") { cmd(selected, "goto", { lat, lon }); setAction(null); }
  else if (action === "orbit") { cmd(selected, "orbit", { lat, lon, radius: +$("inRad").value || 150 }); setAction(null); }
  else if (action === "sethome") { cmd(selected, "sethome", { lat, lon }); setAction(null); }
  else if (action === "mission") { pendingWps.push([lat, lon, null]); $("wpCount").textContent = pendingWps.length; drawOverlay(); }
});
let hoverT = 0;
canvas.addEventListener("pointermove", async (e) => {
  const now = performance.now();
  if (now - hoverT < 250) return;
  hoverT = now;
  const ll = pick(e);
  if (!ll) { $("cursor").textContent = ""; return; }
  try {
    const r = await send("elevation", { lat: ll[0], lon: ll[1] });
    $("cursor").textContent = `${ll[0].toFixed(4)}, ${ll[1].toFixed(4)} · ${r.raw < 0 ? "water" : `ground ${r.ground.toFixed(0)} m`}`;
  } catch { /* offline */ }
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
function rainStep() {
  rc.fillStyle = "rgba(0,0,0,.25)"; rc.fillRect(0, 0, rain.width, rain.height);
  rc.fillStyle = "#00ff9c"; rc.font = "11px monospace";
  drops.forEach((y, i) => {
    rc.fillText(String.fromCharCode(0x30a0 + Math.random() * 96), i * 12, y * 12);
    drops[i] = y * 12 > rain.height && Math.random() > 0.9 ? 0 : y + 1;
  });
}
setInterval(rainStep, 90);

// ------------------------------------------------------------------ frame loop
function resize() {
  const w = innerWidth, h = innerHeight;
  renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix(); rainSize();
}
addEventListener("resize", resize);
resize(); placeSun(); setInterval(placeSun, 60000);
const tmp = new THREE.Vector3();
function frame() {
  requestAnimationFrame(frame);
  drones.forEach(placeDrone);
  const d = selected && drones.get(selected);
  if (followCam && d && d.pos) {
    const delta = d.pos.clone().sub(controls.target);
    camera.position.add(delta);
    controls.target.copy(d.pos);
    camera.up.copy(d.pos.clone().normalize());
  }
  const alt = followCam ? 1 : camera.position.length() - R;
  controls.rotateSpeed = followCam ? 0.6 : THREE.MathUtils.clamp(alt / 8000, 0.03, 0.9);
  controls.zoomSpeed = 1.0;
  controls.update();
  // labels
  const W = innerWidth, H = innerHeight, cam = camera.position;
  drones.forEach((dr) => {
    if (!dr.pos) return;
    const n = tmp.copy(dr.pos).normalize();
    const vis = n.dot(cam.clone().sub(dr.pos)) > -0.5;
    const p = dr.pos.clone().project(camera);
    if (!vis || p.z > 1 || Math.abs(p.x) > 1.1 || Math.abs(p.y) > 1.1) { dr.lbl.style.display = "none"; return; }
    dr.lbl.style.display = "";
    dr.lbl.style.left = `${(p.x + 1) / 2 * W}px`;
    dr.lbl.style.top = `${(1 - p.y) / 2 * H}px`;
    const s = dr.s;
    dr.lbl.className = `lbl ${s.name === selected ? "sel" : ""} ${s.status !== "flying" ? "crashed" : ""} ${followCam && s.name === selected ? "follow" : ""}`;
    dr.lbl.innerHTML = `${esc(s.name.toUpperCase())}<small>${s.status === "flying" ? s.mode : s.status} · ${s.agl.toFixed(0)}m</small>`;
  });
  // stack labels that would overlap (formation flights)
  const shown = [...drones.values()].filter((dr) => dr.lbl.style.display !== "none")
    .map((dr) => ({ dr, x: parseFloat(dr.lbl.style.left), y: parseFloat(dr.lbl.style.top) })).sort((a, b) => b.y - a.y);
  for (let i = 0; i < shown.length; i++) for (let j = 0; j < i; j++) {
    if (Math.abs(shown[i].x - shown[j].x) < 70 && Math.abs(shown[i].y - shown[j].y) < 30) {
      shown[i].y = shown[j].y - 30; shown[i].dr.lbl.style.top = `${shown[i].y}px`;
    }
  }
  if (!realSun) placeSun();
  renderer.render(scene, camera);
}
// deep links: ?view=lat,lon,km  ?follow=name
const qs = new URLSearchParams(location.search);
if (qs.get("view")) { const [la, lo, km] = qs.get("view").split(",").map(Number); camera.position.copy(ll2v(la, lo, km || 900)); }
if (qs.get("follow")) {
  const want = qs.get("follow");
  const wait = setInterval(() => { const d = drones.get(want); if (d && d.pos) { select(want); setFollow(true); clearInterval(wait); } }, 200);
}
connect();
frame();
