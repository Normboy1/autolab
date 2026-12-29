import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const $ = (id) => document.getElementById(id);
const post = (op, p = {}) => fetch("./api/" + op, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(p) }).catch(() => {});

const renderer = new THREE.WebGLRenderer({ canvas: $("world"), antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2)); renderer.shadowMap.enabled = true; renderer.toneMapping = THREE.ACESFilmicToneMapping;
const scene = new THREE.Scene(); scene.background = new THREE.Color(0xc9d0d2); scene.fog = new THREE.Fog(0xc9d0d2, 14, 45);
const room = new THREE.Scene(); room.add(new THREE.Mesh(new THREE.SphereGeometry(20), new THREE.MeshBasicMaterial({ color: 0xdfe6e8, side: THREE.BackSide })), new THREE.Mesh(new THREE.BoxGeometry(12, 0.5, 5).translate(0, 9, 0), new THREE.MeshBasicMaterial({ color: new THREE.Color(9, 9, 9) })));
scene.environment = new THREE.PMREMGenerator(renderer).fromScene(room, 0.03).texture; scene.environmentIntensity = 0.75;
const sun = new THREE.DirectionalLight(0xfff4e2, 2.9); sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048); sun.shadow.normalBias = 0.01;
Object.assign(sun.shadow.camera, { left: -2.5, right: 2.5, top: 2.5, bottom: -2.5, near: 1, far: 14 }); scene.add(sun, sun.target);
const camera = new THREE.PerspectiveCamera(38, 1, 0.05, 200); camera.position.set(3.4, 1.7, 3.2).multiplyScalar(innerWidth < innerHeight ? 1.5 : 1);
const orbit = new OrbitControls(camera, renderer.domElement); orbit.target.set(0, 0.95, 0); orbit.enablePan = false; orbit.minDistance = 1.6; orbit.maxDistance = 14; orbit.maxPolarAngle = 1.55; orbit.enableDamping = true;

// the simulation has z up; everything from it goes in here
const world = new THREE.Group(); world.rotation.x = -Math.PI / 2; scene.add(world);
const tile = document.createElement("canvas"); tile.width = tile.height = 256; const g = tile.getContext("2d");
g.fillStyle = "#727b7d"; g.fillRect(0, 0, 256, 256); g.strokeStyle = "#4d5557"; g.lineWidth = 4; g.strokeRect(0, 0, 256, 256);
const tiles = new THREE.CanvasTexture(tile); tiles.colorSpace = THREE.SRGBColorSpace; tiles.wrapS = tiles.wrapT = THREE.RepeatWrapping; tiles.repeat.set(120, 120); tiles.anisotropy = 16;
const floor = new THREE.Mesh(new THREE.PlaneGeometry(120, 120), new THREE.MeshStandardMaterial({ map: tiles, roughness: 0.95, envMapIntensity: 0.35 })); floor.receiveShadow = true; world.add(floor);
const flag = new THREE.Mesh(new THREE.RingGeometry(0.2, 0.25, 40), new THREE.MeshBasicMaterial({ color: 0xc8371f })); flag.visible = false; world.add(flag);
const arrow = new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(), 0.8, 0xc8371f, 0.2, 0.13); arrow.visible = false; world.add(arrow);

const parts = [];
async function load() {
  const buf = await (await fetch("./api/body")).arrayBuffer(), n = new DataView(buf).getUint32(0, true), list = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, n)));
  let at = 4 + n; const take = (k) => { const a = new Float32Array(buf, at, k); at += 4 * k; return a; }, seen = {}, loader = new THREE.TextureLoader();
  const skin = (f) => { if (!f) return null; if (!seen[f]) { seen[f] = loader.load("./texture/" + f); seen[f].colorSpace = THREE.SRGBColorSpace; seen[f].anisotropy = 4; } return seen[f]; };
  for (const p of list) {
    const geo = new THREE.BufferGeometry();
    for (const [name, k] of [["position", 3], ["normal", 3], ["uv", 2]]) geo.setAttribute(name, new THREE.BufferAttribute(take(p.corners * k), k));
    const map = skin(p.texture), m = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ map, color: map ? 0xffffff : 0x9aa2ab, metalness: 0.35, roughness: 0.5 }));
    m.castShadow = m.receiveShadow = true; m.frustumCulled = false; world.add(m); parts.push(m);
  }
}

const names = [["Forward", "m/s"], ["Left", "m/s"], ["Turning", "rad/s"]], sign = (x) => (x < -0.049 ? "−" : x > 0.049 ? "+" : "") + Math.abs(x).toFixed(1);
$("rows").innerHTML = names.map(([a, u]) => `<tr><th scope="row">${a}, ${u}</th><td></td><td></td></tr>`).join(""); const cells = [...$("rows").querySelectorAll("tr")].map((r) => r.querySelectorAll("td"));
const kinds = { shove: "Shove", wind: "Wind", ice: "Slippery floor", pack: "Heavy pack", knee: "Weak knee", surprise: "Surprise (B)" }, buttons = {};
for (const [k, w] of Object.entries(kinds)) { const b = buttons[k] = document.createElement("button"); b.textContent = w; b.onclick = () => { post("trouble", { kind: k }); b.blur(); }; $("trouble").append(b); }
$("restart").onclick = () => { post("restart"); $("restart").blur(); };

let last = null, first = true; const focus = new THREE.Vector3();
function show(s) {
  parts.forEach((m, i) => { const p = s.parts, k = 7 * i; m.position.set(p[k], p[k + 1], p[k + 2]); m.quaternion.set(p[k + 4], p[k + 5], p[k + 6], p[k + 3]); });
  s.asked.forEach((x, i) => { cells[i][0].textContent = sign(x); cells[i][1].textContent = sign(s.doing[i]); });
  $("up").textContent = s.up.toFixed(0) + " s"; $("best").textContent = s.best.toFixed(0) + " s"; $("falls").textContent = s.falls;
  const w = s.trouble.map((t) => `<div>${t.words}<span>${t.left.toFixed(0)} s</span></div>`).join(""); if ($("wrong").innerHTML !== w) $("wrong").innerHTML = w;
  for (const k in buttons) { buttons[k].classList.toggle("on", s.trouble.some((t) => t.kind === k)); buttons[k].disabled = s.down; }
  $("note").textContent = s.down ? "It fell. Starting again from here." : "";
  flag.visible = !!s.goal; if (s.goal) flag.position.set(s.goal[0], s.goal[1], 0.006);
  const push = s.trouble.find((t) => t.kind === "shove" || t.kind === "wind"); arrow.visible = !!push;
  if (push) { const d = new THREE.Vector3(push.way[0], push.way[1], 0); arrow.setDirection(d); arrow.position.set(s.at[0], s.at[1], 1.25).addScaledVector(d, -1.15); }
  floor.position.set(Math.round(s.at[0]), Math.round(s.at[1]), 0);
  focus.set(s.at[0], 0.95, -s.at[1]); if (first) { camera.position.add(focus).sub(orbit.target.clone()); orbit.target.copy(focus); first = false; }
  last = s;
}
async function follow() {
  for (;;) {
    try { show(await (await fetch("./api/state")).json()); await new Promise(requestAnimationFrame); }
    catch { $("note").textContent = "The simulation has stopped. Run python -m humanoid.app again."; await new Promise((r) => setTimeout(r, 1000)); }
  }
}

// keys and the touch pad
const held = new Set(); let sent = "";
const same = { arrowup: "w", arrowdown: "s", arrowleft: "a", arrowright: "d" }, drive = "wasdqe";
function send(force) {
  const on = (k) => +held.has(k), fast = held.has("shift"), p = { forward: on("w") * (fast ? 1 : 0.6) - on("s") * 0.4, left: (on("q") - on("e")) * 0.3, turn: (on("a") - on("d")) * (fast ? 0.8 : 0.6) }, t = JSON.stringify(p);
  if (t !== sent || (force && (p.forward || p.left || p.turn))) post("drive", p); sent = t;
}
addEventListener("keydown", (e) => {
  if (e.metaKey || e.ctrlKey || e.altKey) return; const k = same[e.key.toLowerCase()] || e.key.toLowerCase();
  if (drive.includes(k) || k === "shift") { held.add(k); send(); if (k !== "shift") e.preventDefault(); } else if (k === "b" && !e.repeat) post("trouble", { kind: "surprise" });
});
addEventListener("keyup", (e) => { held.delete(same[e.key.toLowerCase()] || e.key.toLowerCase()); send(); });
addEventListener("blur", () => { held.clear(); send(); });
for (const b of $("pad").children) { const k = b.dataset.k; b.onpointerdown = (e) => { b.setPointerCapture(e.pointerId); held.add(k); send(); }; b.onpointerup = b.onpointercancel = () => { held.delete(k); send(); }; }
setInterval(() => send(true), 300);

// a click, not a drag, on the floor sends it there
let from = null; const ray = new THREE.Raycaster();
$("world").addEventListener("pointerdown", (e) => (from = [e.clientX, e.clientY]));
$("world").addEventListener("pointerup", (e) => {
  if (!from || Math.hypot(e.clientX - from[0], e.clientY - from[1]) > 5) return;
  ray.setFromCamera(new THREE.Vector2(2 * e.clientX / innerWidth - 1, 1 - 2 * e.clientY / innerHeight), camera); const hit = ray.intersectObject(floor)[0];
  if (hit && hit.distance < 40) post("go", { x: hit.point.x, y: -hit.point.z });
});

function size() { renderer.setSize(innerWidth, innerHeight, false); camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix(); }
addEventListener("resize", size); size();
renderer.setAnimationLoop(() => {
  if (last) { const d = focus.clone().sub(orbit.target).multiplyScalar(0.12); orbit.target.add(d); camera.position.add(d); }
  sun.target.position.copy(orbit.target); sun.position.copy(orbit.target).add(new THREE.Vector3(3, 6, 2.5)); orbit.update(); renderer.render(scene, camera);
});
load().then(follow, () => { $("note").textContent = "The robot could not be loaded. Reload the page."; });
