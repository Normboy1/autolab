// Replay of a simulated drive. Sim axes: x east, y north, heading anticlockwise from east. Scene: (x, up, -y).
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";

const $ = (id) => document.getElementById(id), Q = new URLSearchParams(location.search);
const R = await (await fetch("/replay.json")).json(), F = R.frames, END = (F.length - 1) * R.dt;
const TYRE_R = 0.3015;
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
document.body.prepend(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0xb9c6d2);
scene.fog = new THREE.Fog(0xb9c6d2, 120, 420);
const env = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), 0.04).texture;
const camera = new THREE.PerspectiveCamera(50, 1, 0.1, 900);
const orbit = new OrbitControls(camera, renderer.domElement);
orbit.maxPolarAngle = 1.52;
scene.add(new THREE.HemisphereLight(0xdfeaff, 0x77736a, 1.6));
const sun = new THREE.DirectionalLight(0xfff1dc, 2.6);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
Object.assign(sun.shadow.camera, { left: -45, right: 45, top: 45, bottom: -45, near: 1, far: 160 });
sun.shadow.bias = -0.0004; sun.shadow.normalBias = 0.03;
scene.add(sun, sun.target);

const flat = (color, lift) => new THREE.MeshStandardMaterial({ color, roughness: 1, side: THREE.DoubleSide,
  polygonOffset: true, polygonOffsetFactor: -lift, polygonOffsetUnits: -lift });
function ribbon(lines, width, mat, y) {       // strips along polylines, merged into one mesh
  if (!lines.length) return;
  const P = [], I = [];
  for (const L of lines) {
    const base = P.length / 3;
    L.forEach((p, i) => {
      const a = L[Math.max(0, i - 1)], b = L[Math.min(L.length - 1, i + 1)];
      const dx = b[0] - a[0], dy = b[1] - a[1], n = Math.hypot(dx, dy) || 1, ox = -dy / n * width / 2, oy = dx / n * width / 2;
      P.push(p[0] + ox, y, -p[1] - oy, p[0] - ox, y, -p[1] + oy);
      if (i) { const k = base + 2 * i; I.push(k - 2, k - 1, k, k, k - 1, k + 1); }
    });
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(P, 3));
  g.setAttribute("normal", new THREE.Float32BufferAttribute(P.map((_, i) => +(i % 3 === 1)), 3));
  g.setIndex(I);
  const m = new THREE.Mesh(g, mat); m.receiveShadow = true; scene.add(m);
}
const ground = new THREE.Mesh(new THREE.PlaneGeometry(2400, 2400).rotateX(-Math.PI / 2), new THREE.MeshStandardMaterial({ color: 0x8e9088, roughness: 1 }));
ground.position.y = -0.03; ground.receiveShadow = true; scene.add(ground);
ribbon(R.lanes, 4.2, flat(0x3c4046, 1), 0);
const bars = [];
for (const [x, y, h, hw] of R.crosswalks) for (let u = -hw + 0.4; u < hw; u += 1.1) {
  const cx = x - Math.sin(h) * u, cy = y + Math.cos(h) * u, c = Math.cos(h) * 1.4, s = Math.sin(h) * 1.4;
  bars.push([[cx - c, cy - s], [cx + c, cy + s]]);
}
ribbon(bars, 0.5, flat(0xd9d9d4, 2), 0.01);
ribbon(R.dashes || [], 0.13, flat(0xdedede, 2), 0.01);
ribbon([R.path], 0.35, flat(0x2f86e0, 3), 0.02);
const wall = [0xa39a8d, 0x9a8172, 0x8f959b, 0xb3aa9a, 0x87796c].map((c) => new THREE.MeshStandardMaterial({ color: c, roughness: 0.95 }));
R.buildings.forEach((b, i) => {
  const s = new THREE.Shape(b.p.map(([x, y]) => new THREE.Vector2(x, y)));
  const m = new THREE.Mesh(new THREE.ExtrudeGeometry(s, { depth: b.h, bevelEnabled: false }).rotateX(-Math.PI / 2), wall[i % wall.length]);
  m.castShadow = m.receiveShadow = true; scene.add(m);
});

const LAMP = { R: 0xff2a1a, Y: 0xffb400, G: 0x19e05a }, pole = new THREE.MeshStandardMaterial({ color: 0x2b2e31 });
const lamps = R.lights.map(([x, y, h, kerb = 1]) => {          // one signal head per lane, hung over it; the post stands at the kerb
  const g = new THREE.Group();
  g.position.set(x, 0, -y); g.rotation.y = h;
  if (kerb) { const post = new THREE.Mesh(new THREE.CylinderGeometry(0.08, 0.11, 6), pole); post.position.set(0, 3, 2.6); g.add(post); }
  const arm = new THREE.Mesh(new THREE.BoxGeometry(0.1, 0.1, kerb ? 4.4 : 3.4), pole); arm.position.set(0, 5.95, kerb ? 0.45 : 0);
  const box = new THREE.Mesh(new THREE.BoxGeometry(0.3, 1.1, 0.4), pole); box.position.set(0, 5.35, 0);
  g.add(arm, box);
  const on = {};
  "RYG".split("").forEach((k, i) => {
    on[k] = new THREE.Mesh(new THREE.SphereGeometry(0.15, 12, 8), new THREE.MeshBasicMaterial({ color: LAMP[k] }));
    on[k].position.set(-0.13, 5.69 - i * 0.34, 0); g.add(on[k]);
  });
  scene.add(g); return on;
});

const PAINT = [0x8c1c1c, 0x23406e, 0xd8d8d6, 0x1d1f22, 0x7f858b, 0x2f5a42, 0xb8a888, 0x55606c];
const glass = new THREE.MeshStandardMaterial({ color: 0x14181c, roughness: 0.2 }), rubber = new THREE.MeshStandardMaterial({ color: 0x151515 });
const paint = PAINT.map((c) => new THREE.MeshStandardMaterial({ color: c, roughness: 0.45, metalness: 0.2 }));
function box(w, h, d, x, y, z, m) { const o = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), m); o.position.set(x, y, z); o.castShadow = true; return o; }
function wheelsAt(g, xs, z, r) {
  for (const x of xs) for (const s of z ? [z, -z] : [0]) {
    const w = new THREE.Mesh(new THREE.CylinderGeometry(r, r, 0.22, 18).rotateX(Math.PI / 2), rubber); w.position.set(x, r, s); g.add(w);
  }
}
const white = new THREE.MeshStandardMaterial({ color: 0xe6e6e2, roughness: 0.6 }), orange = new THREE.MeshStandardMaterial({ color: 0xd9541e, roughness: 0.5 });
function vehicle(color, l, w, h) {
  const g = new THREE.Group(), p = paint[color % 8];
  if (l > 10) {                                                    // city bus
    g.add(box(l, h - 0.4, w, 0, (h + 0.4) / 2, 0, orange), box(l - 0.6, 0.9, w + 0.02, 0, 1.95, 0, glass), box(0.04, 1.4, w - 0.3, l / 2, 1.9, 0, glass));
    wheelsAt(g, [l * 0.28, -l * 0.25], w / 2 - 0.1, 0.48);
  } else if (l > 6) {                                              // box truck
    g.add(box(l * 0.7, h - 0.7, w, -l * 0.15, (h + 0.7) / 2, 0, white), box(l * 0.27, h * 0.62, w - 0.15, l * 0.36, 0.5 + h * 0.31, 0, p), box(0.05, 0.7, w - 0.4, l / 2 - 0.03, 1.6, 0, glass));
    wheelsAt(g, [l * 0.34, -l * 0.3], w / 2 - 0.12, 0.42);
  } else if (l < 3) {                                              // motorcycle and rider
    g.add(box(1.4, 0.4, 0.3, 0, 0.7, 0, p), box(0.35, 0.7, 0.42, -0.15, 1.2, 0, rubber));
    const hd = new THREE.Mesh(new THREE.SphereGeometry(0.16, 12, 10), white); hd.position.set(-0.1, 1.65, 0); g.add(hd);
    wheelsAt(g, [0.75, -0.75], 0, 0.32);
  } else { const c = traffic(color); c.scale.set(l / 4.6, h / 1.5, w / 1.85); return c; }
  return g;
}
function traffic(color) {
  const g = new THREE.Group(), cab = box(2.3, 0.55, 1.5, -0.2, 1.15, 0, glass);
  g.add(box(4.6, 0.6, 1.8, 0, 0.6, 0, paint[color % 8]), cab, box(1.7, 0.06, 1.45, -0.25, 1.45, 0, paint[color % 8]));
  for (const x of [1.4, -1.4]) for (const z of [0.82, -0.82]) {
    const w = new THREE.Mesh(new THREE.CylinderGeometry(0.32, 0.32, 0.2, 18).rotateX(Math.PI / 2), rubber); w.position.set(x, 0.32, z); g.add(w);
  }
  return g;
}
function walker(id) {
  const g = new THREE.Group(), b = new THREE.Mesh(new THREE.CapsuleGeometry(0.22, 1.0, 4, 10), paint[id % 8]);
  b.position.y = 0.75; const hd = new THREE.Mesh(new THREE.SphereGeometry(0.14, 12, 10), new THREE.MeshStandardMaterial({ color: 0xb98a6a }));
  hd.position.y = 1.6; b.castShadow = hd.castShadow = true; g.add(b, hd); return g;
}

const car = new THREE.Group(), wheels = {}, panes = [];
scene.add(car);
try {
  const { scene: m } = await new GLTFLoader().loadAsync("/civic.glb");
  m.traverse((o) => { if (o.isMesh) { o.castShadow = !o.material.transparent; o.receiveShadow = true; o.material.envMap = env; } });
  for (const k of ["FL", "FR", "RL", "RR"]) { wheels[k] = m.getObjectByName("wheel_" + k); wheels[k].rotation.order = "YXZ"; }
  m.traverse((o) => { if (o.isMesh && o.material.name === "civ_glass") panes.push(o); });
  car.add(m);
} catch (e) { console.warn("Civic model unavailable, drawing a box:", e); car.add(traffic(2)); }

const rolled = [0];
for (let i = 1; i < F.length; i++) rolled.push(rolled[i - 1] + (F[i].e[3] + F[i - 1].e[3]) / 2 * R.dt / TYRE_R);
const mix = (a, b, w) => a + (b - a) * w, turn = (a, b, w) => a + Math.atan2(Math.sin(b - a), Math.cos(b - a)) * w;
const others = new Map(), old = new THREE.Vector3();
let t = +(Q.get("t") || 0), playing = !Q.has("t"), cam = "", last = performance.now();

const SAY = [[/^light R/, "Stopping for red light"], [/^light Y/, "Stopping for yellow light"], [/^stop sign/, "Stop sign"], [/^yield sign|^yield approach/, "Giving way"],
  [/^(yield|hold) ped/, "Waiting for pedestrian"], [/^kerb caution/, "Slowing: person at the kerb"], [/^(yield|hold)/, "Waiting for vehicle"], [/^follow/, "Following traffic"],
  [/^merge/, "Merging"], [/^gap/, "Looking for a gap to change lanes"], [/^squeeze/, "Passing slowly"], [/^keep clear/, "Keeping the crossing clear"], [/^obstacle/, "Obstacle ahead"], [/^cruise/, "Driving"]];
const say = (w) => (SAY.find(([re]) => re.test(w)) || [0, w])[1];

function pose() {
  const i = Math.min(F.length - 2, Math.floor(t / R.dt)), w = Math.min(1, t / R.dt - i), A = F[i], B = F[i + 1];
  old.copy(car.position);
  car.position.set(mix(A.e[0], B.e[0], w), 0, -mix(A.e[1], B.e[1], w));
  car.rotation.y = turn(A.e[2], B.e[2], w);
  for (const k in wheels) wheels[k].rotation.set(0, k[0] === "F" ? mix(A.e[4], B.e[4], w) : 0, -mix(rolled[i], rolled[i + 1], w));
  const next = new Map(B.a.map((a) => [a[0], a])), seen = new Set();
  for (const a of A.a) {
    const b = next.get(a[0]) || a;
    let o = others.get(a[0]);
    if (!o) { o = a[1] ? walker(a[0]) : vehicle(a[5], a[6] || 4.6, a[7] || 1.85, a[8] || 1.5); others.set(a[0], o); scene.add(o); }
    o.visible = true; seen.add(a[0]);
    o.position.set(mix(a[2], b[2], w), 0, -mix(a[3], b[3], w)); o.rotation.y = turn(a[4], b[4], w);
  }
  for (const [id, o] of others) if (!seen.has(id)) o.visible = false;
  lamps.forEach((on, k) => { for (const c in on) on[c].visible = A.s[k] === c; });
  sun.target.position.copy(car.position); sun.position.copy(car.position).add(new THREE.Vector3(35, 60, 25));
  $("spd").innerHTML = `${(mix(A.e[3], B.e[3], w) * 2.23694).toFixed(0)} <small>mph</small>`;
  $("why").textContent = say(A.why); $("time").textContent = `${t.toFixed(0)} / ${END.toFixed(0)} s`; $("seek").value = t;
}
const at = (x, y, z) => car.localToWorld(new THREE.Vector3(x, y, z));
const CAMS = { Chase: 1, Orbit: 1, Driver: 1, Top: 1 };
function look(snap) {
  car.updateMatrixWorld();
  const k = snap ? 1 : 0.12;
  orbit.enabled = cam === "Orbit";
  camera.up.set(0, 1, 0);
  if (cam === "Orbit") {
    if (snap) { camera.position.copy(at(4.6, 1.7, 4.2)); orbit.target.copy(at(0, 0.65, 0)); }
    else { const d = car.position.clone().sub(old); camera.position.add(d); orbit.target.add(d); }
    orbit.update();
  } else if (cam === "Chase") { camera.position.lerp(at(-8.5, 3.3, 0), k); camera.lookAt(at(3, 1, 0)); }
  else if (cam === "Driver") { camera.position.copy(at(-0.1, 1.16, -0.36)); camera.lookAt(at(20, 0.2, -0.36)); }
  else { camera.position.copy(at(0, 60, 0)); camera.up.set(Math.cos(car.rotation.y), 0, -Math.sin(car.rotation.y)); camera.lookAt(at(0, 0, 0)); }
}
function setCam(c) { cam = c; for (const p of panes) p.visible = c !== "Driver";      // tinted glass is too dark to look out through
  for (const b of $("cams").children) b.classList.toggle("on", b.textContent === c); look(true); }
for (const c in CAMS) { const b = document.createElement("button"); b.textContent = c; b.onclick = () => setCam(c); $("cams").append(b, " "); }
$("seek").max = END;
$("seek").oninput = (e) => { t = +e.target.value; pose(); look(cam !== "Orbit"); };
$("play").onclick = () => { if (t >= END) t = 0; playing = !playing; label(); };
const label = () => { $("play").textContent = playing ? "Pause" : "Play"; };
const tally = {};
for (const e of R.result.infractions) tally[e.kind] = (tally[e.kind] || 0) + 1;
const NAMES = { collision_ped: "pedestrian contact", collision_car: "car collision", collision_static: "building collision" };
const bad = Object.entries(tally).map(([k, n]) => (NAMES[k] || k.replaceAll("_", " ")) + (n > 1 ? ` ×${n}` : ""));
$("res").textContent = R.title || `Route ${R.route}: score ${R.result.driving_score.toFixed(2)}, ${Math.round(R.result.completion * 100)}% completed, ${bad.length ? bad.join(", ") : "no infractions"}`;
function size() { renderer.setSize(innerWidth, innerHeight); camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix(); }
addEventListener("resize", size); size(); label(); pose(); setCam(CAMS[Q.get("cam")] ? Q.get("cam") : "Chase");
renderer.setAnimationLoop((now) => {
  const dt = Math.min(0.1, (now - last) / 1000); last = now;
  if (playing) { t = Math.min(END, t + dt); if (t >= END) { playing = false; label(); } }
  pose(); look(false); renderer.render(scene, camera);
});
