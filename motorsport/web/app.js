// Race viewer. Simulation axes: x east, y north, heading anticlockwise from east. Scene: (x, up, -y).
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { buildCar, buildTrack, sky } from "/scene.js";

const $ = (id) => document.getElementById(id), post = (op, b = {}) => fetch("/api/" + op, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(b) });
const TEAMS = [["ASH", "#e8412b"], ["BOL", "#2f6fe0"], ["CRU", "#f2b01e"], ["DEX", "#12a07a"], ["EVE", "#f4f4f0"], ["FIN", "#8b4fd6"], ["GUS", "#ff7a1a"], ["HAL", "#22b8d6"], ["IDA", "#d6408f"], ["JAX", "#7a8a2a"], ["KIT", "#8a5a3a"], ["LEO", "#3a4550"]];
const small = matchMedia("(max-width: 820px)"), q = new URLSearchParams(location.search);
const renderer = new THREE.WebGLRenderer({ canvas: $("world"), antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, small.matches ? 1.5 : 2)); renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.NeutralToneMapping; renderer.toneMappingExposure = 1.0;
const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(50, 1, 0.15, 9000), sun = sky(scene, renderer);
const orbit = new OrbitControls(camera, renderer.domElement); orbit.enablePan = false; orbit.minDistance = 5; orbit.maxDistance = 400; orbit.maxPolarAngle = 1.5;

let track = null, world = null, cars = [], follow = null, cam = q.get("cam") || "Chase", buf = [], offset = null, busy = false, first = true, showLine = false;
const lapText = (s) => s == null ? "–" : `${Math.floor(s / 60)}:${(s % 60).toFixed(3).padStart(6, "0")}`;

async function loadTrack() {
  if (busy) return; busy = true;
  try {
    const r = await fetch("/api/track"); if (!r.ok) return;
    const T = await r.json(), same = track && track.name === T.name; track = T;
    if (!same) { if (world) { scene.remove(world.group); world.dispose(); } world = buildTrack(T); scene.add(world.group); world.line.visible = showLine; drawMapBase(); }
    if (first) { $("track").replaceChildren(...T.tracks.map(([v, t]) => new Option(t, v))); first = false; }
    $("track").value = T.name; buf = []; offset = null; follow = null;
  } finally { busy = false; }
}
async function poll() {
  try {
    const s = await (await fetch("/api/state")).json(); s.at = performance.now() / 1000; $("note").dataset.err = s.error || "";
    if (s.id && (!track || s.id !== track.id)) await loadTrack();
    if (s.id && track && s.id === track.id) { if (buf.length && s.t < buf.at(-1).t) buf = []; buf.push(s); if (buf.length > 30) buf.shift(); hud(s); }
    else note("Loading the circuit…");
  } catch { note("Lost connection to the race"); }
  setTimeout(poll, 45);
}
const note = (t) => { if ($("note").textContent !== t) $("note").textContent = t; };

// ---- panels
const rows = TEAMS.map(([n, c], i) => { const li = document.createElement("li"), b = document.createElement("button"); b.innerHTML = `<span></span><em style="background:${c}"></em><b>${n}</b><span></span>`; b.onclick = () => { follow = i; }; li.append(b); return li; });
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
  drawMap(s);
}
const map = $("map").getContext("2d"), base = document.createElement("canvas"); base.width = 360; base.height = 300; let M = null;
function drawMapBase() {
  const xs = track.mid.map((p) => p[0]), ys = track.mid.map((p) => p[1]), x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys), k = Math.min(316 / (x1 - x0), 256 / (y1 - y0));
  M = (x, y) => [180 + (x - (x0 + x1) / 2) * k, 150 - (y - (y0 + y1) / 2) * k]; const g = base.getContext("2d"); g.clearRect(0, 0, 360, 300); g.lineJoin = "round"; g.strokeStyle = "#e9ebe6"; g.lineWidth = 6; g.beginPath(); track.mid.forEach((p) => g.lineTo(...M(...p))); g.closePath(); g.stroke();
  const [x, y, h] = track.start, [a, b] = M(x, y); g.strokeStyle = "#e8412b"; g.lineWidth = 4; g.beginPath(); g.moveTo(a - 11 * Math.sin(h), b - 11 * Math.cos(h)); g.lineTo(a + 11 * Math.sin(h), b + 11 * Math.cos(h)); g.stroke();
}
function drawMap(s) { map.clearRect(0, 0, 360, 300); map.drawImage(base, 0, 0); for (const c of [...s.cars].sort((a, b) => (a.i === follow) - (b.i === follow))) { const [x, y] = M(c.x, c.y), me = c.i === follow; map.beginPath(); map.arc(x, y, me ? 11 : 8, 0, 7); map.fillStyle = TEAMS[c.i][1]; map.fill(); map.lineWidth = me ? 4 : 2; map.strokeStyle = me ? "#fff" : "#15181b"; map.stroke(); } }

// ---- controls
const CAMS = ["Chase", "Onboard", "Trackside", "Helicopter"];
const setCam = (c) => { cam = c; snap = true; for (const b of $("cams").children) b.setAttribute("aria-pressed", b.textContent === c); };
for (const c of CAMS) { const b = document.createElement("button"); b.textContent = c; b.onclick = () => setCam(c); $("cams").append(b); }
for (const x of [0, 1, 2, 4]) { const b = document.createElement("button"); b.dataset.x = x; b.textContent = x ? x + "×" : "Pause"; b.onclick = () => post("warp", { x }); $("warps").append(b); }
$("line").onclick = () => { showLine = !showLine; $("line").setAttribute("aria-pressed", showLine); if (world) world.line.visible = showLine; };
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
    const s = { x: mix(a.x, b.x, w), y: mix(a.y, b.y, w), h: ang(a.h, b.h, w), v: mix(a.v, b.v, w), st: mix(a.st, b.st, w), ax: mix(a.ax, b.ax, w), ay: mix(a.ay, b.ay, w), fx: b.fx, drs: b.drs };
    c.group.visible = !(cam === "Onboard" && b.i === follow && false); c.pose(s, dt * warp); if (b.i === follow) me = s;
  }
  if (me) view(me, dt); renderer.render(scene, camera);
}
function view(s, dt) {
  const p = new THREE.Vector3(s.x, 0, -s.y), f = new THREE.Vector3(Math.cos(s.h), 0, -Math.sin(s.h)); orbit.enabled = cam === "Helicopter"; let want = 50;
  if (snap) { yaw = s.h; post_ = null; }
  if (cam === "Chase") { yaw = ang(yaw, s.h, 1 - Math.exp(-dt * 7)); const g = new THREE.Vector3(Math.cos(yaw), 0, -Math.sin(yaw)); camera.position.copy(p).addScaledVector(g, -7.6 - s.v * 0.012).setY(2.35); look.copy(p).addScaledVector(g, 7).setY(0.75); camera.lookAt(look); want = 50 + s.v * 0.2; }
  else if (cam === "Onboard") { camera.position.copy(p).addScaledVector(f, -0.62).setY(1.24); look.copy(p).addScaledVector(f, 12).setY(0.45); camera.lookAt(look); want = 74; }
  else if (cam === "Trackside") { if (!post_ || post_.distanceTo(p) > 190) post_ = world.post(p); camera.position.copy(post_); look.lerp(p.clone().setY(0.6), snap ? 1 : 1 - Math.exp(-dt * 14)); camera.lookAt(look); want = Math.max(6, Math.min(46, 2 * Math.atan(9 / post_.distanceTo(p)) * 57.3)); }
  else { if (snap) camera.position.copy(p).add(new THREE.Vector3(-55, 62, 55)); else camera.position.add(p.clone().sub(orbitBase)); orbit.target.copy(p); orbit.update(); }
  orbitBase.copy(p); fov = snap ? want : mix(fov, want, 1 - Math.exp(-dt * 5)); camera.fov = fov * (camera.aspect < 1 ? 1.25 : 1); camera.updateProjectionMatrix(); snap = false;
  sun.position.copy(p).add(new THREE.Vector3(-60, 85, 45)); sun.target.position.copy(p); world.sky.position.copy(camera.position);
}
const size = () => { renderer.setSize(innerWidth, innerHeight, false); camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix(); }; addEventListener("resize", size); size();
setCam(CAMS.includes(cam) ? cam : "Chase"); poll(); frame();
