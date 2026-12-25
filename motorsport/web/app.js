// Race viewer, live from the simulator or replaying a recorded race when there is none (the public web page).
// Simulation axes: x east, y north, heading anticlockwise from east. Scene: (x, up, -y).
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { buildCar, buildTrack, sky, weather, mind } from "./scene.js";

const $ = (id) => document.getElementById(id), post = (op, b = {}) => replay ? replay.call(op, b) : fetch("/api/" + op, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(b) });
const TEAMS = [["ASH", "#e8412b"], ["BOL", "#2f6fe0"], ["CRU", "#f2b01e"], ["DEX", "#12a07a"], ["EVE", "#f4f4f0"], ["FIN", "#8b4fd6"], ["GUS", "#ff7a1a"], ["HAL", "#22b8d6"], ["IDA", "#d6408f"], ["JAX", "#7a8a2a"], ["KIT", "#8a5a3a"], ["LEO", "#3a4550"]];
const small = matchMedia("(max-width: 820px)"), q = new URLSearchParams(location.search);
const renderer = new THREE.WebGLRenderer({ canvas: $("world"), antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, small.matches ? 1.5 : 2)); renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.NeutralToneMapping; renderer.toneMappingExposure = 1.0;
const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(50, 1, 0.15, 9000), sky3 = sky(scene, renderer), sun = sky3.sun, air = weather(scene, sky3), brain = mind(scene);
if (q.has("bare")) document.body.classList.add("bare");
const orbit = new OrbitControls(camera, renderer.domElement); orbit.enablePan = false; orbit.minDistance = 5; orbit.maxDistance = 400; orbit.maxPolarAngle = 1.5;

let track = null, world = null, cars = [], follow = null, cam = q.get("cam") || "TV director", replay = null, showMind = true, buf = [], offset = null, busy = false, first = true, showLine = false;
const lapText = (s) => s == null ? "–" : `${Math.floor(s / 60)}:${(s % 60).toFixed(3).padStart(6, "0")}`;

async function loadTrack() {
  if (busy) return; busy = true;
  try {
    const T = replay ? replay.track() : await (async () => { const r = await fetch("/api/track"); return r.ok ? r.json() : null; })(); if (!T) return; const same = track && track.name === T.name; track = T;
    if (!same) { if (world) { scene.remove(world.group); world.dispose(); } world = buildTrack(T); scene.add(world.group); world.line.visible = showLine; drawMapBase(); }
    if (first) { $("track").replaceChildren(...T.tracks.map(([v, t]) => new Option(t, v))); first = false; }
    $("track").value = T.name; buf = []; offset = null; follow = null;
  } finally { busy = false; }
}
// A recorded race, played back through the same path as live data
async function openReplay() {
  const shows = await (await fetch("./data/index.json")).json(), R = { id: 0, warp: 1, at: 0, D: null, t: 0, over: 0 };
  R.load = async (name) => { const D = await (await fetch(`./data/${name}.json`)).json(); D.track.tracks = shows.map((x) => [x.name, x.title]); R.D = D; R.id++; R.t = +(q.get("t") || 0); R.at = performance.now(); };
  R.track = () => ({ ...R.D.track, id: R.id });
  R.state = () => { const D = R.D, now = performance.now(), end = D.frames.at(-1)[0]; R.t += Math.min(0.5, (now - R.at) / 1000) * R.warp; R.at = now; if (R.t > end + 8) { const i = shows.findIndex((x) => x.name === D.track.name); R.load(shows[(i + 1) % shows.length].name); }
    const f = D.frames[Math.min(D.frames.length - 1, Math.floor(Math.max(0, R.t) * 10))], cars = f[7].map((c) => Object.fromEntries(D.keys.map((k, i) => [k, c[i]]))); return { id: R.id, t: f[0], wet: f[1], raining: !!f[2], surface: f[3], passes: f[4], contacts: f[5], over: !!f[6], hold: D.hold, laps: D.laps, warp: R.warp, cars }; };
  R.call = (op, b) => { if (op === "warp") R.warp = b.x; if (op === "restart") R.load(R.D.track.name); if (op === "track") R.load(b.name); };
  await R.load(shows.some((x) => x.name === q.get("track")) ? q.get("track") : shows[0].name); replay = R; $("about").hidden = false; $("rain").disabled = true; $("rain").title = "Works when you run the simulator yourself"; $("restart").textContent = "Restart";
}
async function poll() {
  try {
    const s = replay ? replay.state() : await (await fetch("/api/state")).json(); s.at = performance.now() / 1000; $("note").dataset.err = s.error || "";
    if (s.id && (!track || s.id !== track.id)) await loadTrack();
    if (s.id && track && s.id === track.id) { if (buf.length && s.t < buf.at(-1).t) buf = []; if (!buf.length || s.t > buf.at(-1).t || !s.warp) buf.push(s); if (buf.length > 30) buf.shift(); hud(s); }
    else note("Loading the circuit…");
  } catch { note("Lost connection to the race"); }
  setTimeout(poll, 45);
}
const note = (t) => { if ($("note").textContent !== t) $("note").textContent = t; };

// ---- panels
const rows = TEAMS.map(([n, c], i) => { const li = document.createElement("li"), b = document.createElement("button"); b.innerHTML = `<span></span><em style="background:${c}"></em><b>${n}</b><span></span>`; b.onclick = () => { follow = i; if (cam === "TV director") setCam("Chase"); }; li.append(b); return li; });
function hud(s) {
  if (follow === null || !s.cars.some((c) => c.i === follow)) follow = q.has("car") ? +q.get("car") : s.cars[Math.min(1, s.cars.length - 1)].i;
  const lead = s.cars[0]; $("lap").textContent = s.over ? "Finished" : `Lap ${Math.min(lead.lap, s.laps)} of ${s.laps}`;
  const m = Math.max(0, s.t - s.hold); $("clock").textContent = `${Math.floor(m / 60)}:${String(Math.floor(m % 60)).padStart(2, "0")}`;
  const want = s.cars.map((c) => rows[c.i]); if (want.some((r, i) => $("order").children[i] !== r) || $("order").children.length !== want.length) $("order").replaceChildren(...want);
  s.cars.forEach((c, p) => { const b = rows[c.i].firstChild; b.children[0].textContent = p + 1; b.children[3].textContent = p ? "+" + c.gap.toFixed(1) : c.done ? "Winner" : "Leader"; b.setAttribute("aria-current", c.i === follow); });
  const c = s.cars.find((x) => x.i === follow); $("who").textContent = `${TEAMS[c.i][0]}, P${s.cars.indexOf(c) + 1}`; $("speed").firstChild.textContent = Math.round(c.v * 3.6);
  $("thr").style.transform = `scaleX(${Math.min(1, Math.max(0, c.fx / Math.min(15000, 526937 / Math.max(c.v, 1)))).toFixed(2)})`; $("brk").style.transform = `scaleX(${Math.min(1, Math.max(0, -c.fx / 30000)).toFixed(2)})`;
  $("why").textContent = c.why + (c.drs ? ", DRS open" : "");
  const best = Math.min(...s.cars.map((x) => x.best || 1e9));
  $("real").innerHTML = `${(track.length / 1000).toFixed(2)} km<br>Best lap here <b>${best < 1e9 ? lapText(best) : "–"}</b>${track.real ? `<br>Real 2022 pole <b>${lapText(track.real)}</b>` : ""}`;
  const lit = s.t < s.hold ? Math.min(5, Math.floor(s.t / s.hold * 6)) : 0; $("lights").style.display = s.t < s.hold ? "flex" : "none"; [...$("lights").children].forEach((e, i) => e.classList.toggle("on", i < lit));
  note($("note").dataset.err || (s.over ? `${TEAMS[lead.i][0]} wins. ${s.passes} overtake${s.passes === 1 ? "" : "s"}, ${s.contacts} contact${s.contacts === 1 ? "" : "s"}. Next race soon.` : ""));
  for (const b of $("warps").children) b.setAttribute("aria-pressed", +b.dataset.x === s.warp);
  $("feel").textContent = Math.round(c.grip * 100) + "%"; $("true").textContent = Math.round(s.surface * 100) + "%"; $("sees").textContent = c.sees.length; $("rain").setAttribute("aria-pressed", s.raining); wet = s.wet; raining = s.raining;
  drawMap(s);
}
let wet = 0, raining = false;
const map = $("map").getContext("2d"), base = document.createElement("canvas"); base.width = 360; base.height = 300; let M = null;
function drawMapBase() {
  const xs = track.mid.map((p) => p[0]), ys = track.mid.map((p) => p[1]), x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys), k = Math.min(316 / (x1 - x0), 256 / (y1 - y0));
  M = (x, y) => [180 + (x - (x0 + x1) / 2) * k, 150 - (y - (y0 + y1) / 2) * k]; const g = base.getContext("2d"); g.clearRect(0, 0, 360, 300); g.lineJoin = "round"; g.strokeStyle = "#e9ebe6"; g.lineWidth = 6; g.beginPath(); track.mid.forEach((p) => g.lineTo(...M(...p))); g.closePath(); g.stroke();
  const [x, y, h] = track.start, [a, b] = M(x, y); g.strokeStyle = "#e8412b"; g.lineWidth = 4; g.beginPath(); g.moveTo(a - 11 * Math.sin(h), b - 11 * Math.cos(h)); g.lineTo(a + 11 * Math.sin(h), b + 11 * Math.cos(h)); g.stroke();
}
function drawMap(s) { map.clearRect(0, 0, 360, 300); map.drawImage(base, 0, 0); for (const c of [...s.cars].sort((a, b) => (a.i === follow) - (b.i === follow))) { const [x, y] = M(c.x, c.y), me = c.i === follow; map.beginPath(); map.arc(x, y, me ? 11 : 8, 0, 7); map.fillStyle = TEAMS[c.i][1]; map.fill(); map.lineWidth = me ? 4 : 2; map.strokeStyle = me ? "#fff" : "#15181b"; map.stroke(); } }

// ---- controls
const CAMS = ["TV director", "Chase", "Onboard", "Trackside", "Helicopter"];
const setCam = (c) => { cam = c; snap = true; for (const b of $("cams").children) b.setAttribute("aria-pressed", b.textContent === c); };
for (const c of CAMS) { const b = document.createElement("button"); b.textContent = c; b.onclick = () => setCam(c); $("cams").append(b); }
for (const x of [0, 1, 2, 4]) { const b = document.createElement("button"); b.dataset.x = x; b.textContent = x ? x + "×" : "Pause"; b.onclick = () => post("warp", { x }); $("warps").append(b); }
$("line").onclick = () => { showLine = !showLine; $("line").setAttribute("aria-pressed", showLine); if (world) world.line.visible = showLine; };
$("mindb").onclick = () => { showMind = !showMind; $("mindb").setAttribute("aria-pressed", showMind); }; $("rain").onclick = () => post("rain", { on: !raining });
$("restart").onclick = () => post("restart"); $("track").onchange = () => { note("Loading the circuit…"); post("track", { name: $("track").value }); $("track").blur(); };

// ---- drawing: shown slightly behind the newest data, so motion between updates is smooth
const mix = (a, b, w) => a + (b - a) * w, ang = (a, b, w) => a + Math.atan2(Math.sin(b - a), Math.cos(b - a)) * w;
let last = performance.now() / 1000, snap = true, look = new THREE.Vector3(), yaw = 0, fov = 50, post_ = null, orbitBase = new THREE.Vector3();
function frame() {
  requestAnimationFrame(frame); const now = performance.now() / 1000, dt = Math.min(0.1, now - last); last = now;
  if (buf.length < 2 || !world) return renderer.render(scene, camera);
  const newest = buf.at(-1), warp = newest.warp, o = newest.t - newest.at * warp; if (offset === null || Math.abs(o - offset) > 0.5 * Math.max(1, warp)) offset = o; else offset = mix(offset, o, 0.04);
  const t = Math.max(buf[0].t, Math.min(newest.t, now * warp + offset - 0.12 * warp)); let k = buf.length - 2; while (k > 0 && buf[k].t > t) k--; const A = buf[k], B = buf[k + 1], w = B.t > A.t ? Math.min(1, Math.max(0, (t - A.t) / (B.t - A.t))) : 1;
  const byA = Object.fromEntries(A.cars.map((c) => [c.i, c])); let me = null;
  for (const c of cars) c.group.visible = false;
  for (const b of B.cars) {
    const a = byA[b.i]; let c = cars[b.i]; if (!c) { c = cars[b.i] = buildCar(TEAMS[b.i][1], b.i + 1); scene.add(c.group); }
    const s = { x: mix(a.x, b.x, w), y: mix(a.y, b.y, w), h: ang(a.h, b.h, w), v: mix(a.v, b.v, w), st: mix(a.st, b.st, w), ax: mix(a.ax, b.ax, w), ay: mix(a.ay, b.ay, w), fx: b.fx, drs: b.drs, slip: b.slip, s: mix(a.s, b.s, w), lane: mix(a.lane, b.lane, w), goal: b.goal, sees: b.sees, i: b.i, grip: b.grip };
    c.group.visible = !(cam === "Onboard" && b.i === follow && false); c.pose(s, dt * warp); c.now = s; air.emit(s, wet, dt * warp); if (b.i === follow) me = s;
  }
  if (cam === "TV director") direct(B, now); if (me) { view(me, dt); brain.update(showMind && !(shot === "Trackside" && cam === "TV director") ? me : null, cars, track); } air.update(dt, wet, raining, camera, world); renderer.render(scene, camera);
}
// The TV director: finds the closest fight, stays with it, and changes camera every few seconds
let shot = "Chase", until = 0, turnAt = 0; const SHOTS = ["Trackside", "Chase", "Helicopter", "Trackside", "Onboard", "Chase"];
function direct(S, now) {
  if (now < until) return; until = now + 6 + 3 * Math.random(); turnAt++; shot = SHOTS[turnAt % SHOTS.length];
  let best = 1e9; if (!q.has("car")) S.cars.forEach((c, p) => { if (!p || c.done) return; const d = S.cars[p - 1].s - c.s, k = d + p * 1.5 + 12 * Math.random() - (c.why === "Overtaking" || c.why === "Side by side" ? 25 : 0); if (k < best) { best = k; follow = c.i; } }); snap = true;
}
function view(s, dt) {
  const mode = cam === "TV director" ? shot : cam;
  const p = new THREE.Vector3(s.x, 0, -s.y), f = new THREE.Vector3(Math.cos(s.h), 0, -Math.sin(s.h)); orbit.enabled = cam === "Helicopter" && !q.has("bare"); let want = 50;
  if (snap) { yaw = s.h; post_ = null; }
  if (mode === "Chase") { yaw = ang(yaw, s.h, 1 - Math.exp(-dt * 7)); const g = new THREE.Vector3(Math.cos(yaw), 0, -Math.sin(yaw)); camera.position.copy(p).addScaledVector(g, -7.6 - s.v * 0.012).setY(2.35); look.copy(p).addScaledVector(g, 7).setY(0.75); camera.lookAt(look); want = 50 + s.v * 0.2; }
  else if (mode === "Onboard") { camera.position.copy(p).addScaledVector(f, -0.62).setY(1.24); look.copy(p).addScaledVector(f, 12).setY(0.45); camera.lookAt(look); want = 74; }
  else if (mode === "Trackside") { if (!post_ || post_.distanceTo(p) > 190) post_ = world.post(p); camera.position.copy(post_); look.lerp(p.clone().setY(0.6), snap ? 1 : 1 - Math.exp(-dt * 14)); camera.lookAt(look); want = Math.max(6, Math.min(46, 2 * Math.atan(9 / post_.distanceTo(p)) * 57.3)); }
  else if (cam === "TV director") { const a = performance.now() / 9000; camera.position.copy(p).add(new THREE.Vector3(Math.cos(a) * 46, 34, Math.sin(a) * 46)); camera.lookAt(p); want = 46; }
  else { if (snap) camera.position.copy(p).add(new THREE.Vector3(-55, 62, 55)); else camera.position.add(p.clone().sub(orbitBase)); orbit.target.copy(p); orbit.update(); }
  orbitBase.copy(p); fov = snap ? want : mix(fov, want, 1 - Math.exp(-dt * 5)); camera.fov = fov * (camera.aspect < 1 ? 1.25 : 1); camera.updateProjectionMatrix(); snap = false;
  const phone = small.matches && !q.has("bare") ? 0.1 : 0; if (phone) camera.setViewOffset(innerWidth, innerHeight, 0, innerHeight * phone, innerWidth, innerHeight); else camera.clearViewOffset();
  sun.position.copy(p).add(new THREE.Vector3(-60, 85, 45)); sun.target.position.copy(p); world.sky.position.copy(camera.position);
}
const size = () => { renderer.setSize(innerWidth, innerHeight, false); camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix(); }; addEventListener("resize", size); size();
setCam(CAMS.includes(cam) ? cam : "TV director");
(async () => { try { if (!["127.0.0.1", "localhost"].includes(location.hostname)) throw 0; const r = await fetch("/api/state"); if (!r.ok || !(r.headers.get("Content-Type") || "").includes("json")) throw 0; } catch { await openReplay(); } poll(); frame(); })();
