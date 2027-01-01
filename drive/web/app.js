// The in-car screen. World axes: x east, y north, heading anticlockwise from east. Scene: (x, up, -y).
// The car's position is the middle of its rear axle; the 3D model's origin is its centre of mass.
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";

const $ = (id) => document.getElementById(id), COG = 1.605, FRONT = 3.754, TYRE_R = 0.3342;
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
document.body.prepend(renderer.domElement);
renderer.domElement.setAttribute("aria-hidden", "true");
const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(42, 1, 0.1, 400);
scene.background = new THREE.Color();
scene.fog = new THREE.Fog(0, 28, 75);
scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), 0.04).texture;
const sky = new THREE.HemisphereLight(0xffffff, 0xcfd4da, 1), sun = new THREE.DirectionalLight(0xffffff, 1.4);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
Object.assign(sun.shadow.camera, { left: -14, right: 14, top: 14, bottom: -14, near: 1, far: 60 });
sun.shadow.normalBias = 0.03; sun.shadow.radius = 6;
scene.add(sky, sun, sun.target);
const ground = new THREE.Mesh(new THREE.PlaneGeometry(600, 600).rotateX(-Math.PI / 2), new THREE.MeshBasicMaterial());
ground.position.y = -0.02;
const shade = new THREE.Mesh(ground.geometry, new THREE.ShadowMaterial({ opacity: 0.22 }));
shade.receiveShadow = true;
let grid;
scene.add(ground, shade);

const routeMat = new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.9, side: THREE.DoubleSide });
const doneMat = new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.35, side: THREE.DoubleSide });
const wallMat = new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.55, side: THREE.DoubleSide, depthWrite: false });
const thingMat = new THREE.MeshStandardMaterial({ roughness: 0.6 });
const todo = new THREE.Mesh(new THREE.BufferGeometry(), routeMat), done = new THREE.Mesh(new THREE.BufferGeometry(), doneMat);
todo.frustumCulled = done.frustumCulled = false;
todo.position.y = 0.02; done.position.y = 0.01;
const wall = new THREE.Mesh(new THREE.PlaneGeometry(2.3, 0.5).rotateY(-Math.PI / 2), wallMat);
wall.position.y = 0.25;
const flag = new THREE.Mesh(new THREE.RingGeometry(0.75, 1.0, 48).rotateX(-Math.PI / 2), routeMat);
flag.position.y = 0.03;
scene.add(todo, done, wall, flag);

const PALETTE = {
  light: { bg: 0xe9ebee, grid: 0xd3d7dc, blue: 0x2f7dff, past: 0x9aa6b4, thing: 0x59636e, warn: 0xe08a00, sky: 1.0 },
  dark: { bg: 0x0e1114, grid: 0x20262d, blue: 0x4a92ff, past: 0x46505b, thing: 0xb9c3cd, warn: 0xffa733, sky: 0.45 } };
function theme(name) {
  document.documentElement.dataset.theme = name;
  const p = PALETTE[name];
  scene.background.set(p.bg); scene.fog.color.set(p.bg); ground.material.color.set(p.bg); ground.material.toneMapped = false;
  scene.environmentIntensity = name === "dark" ? 0.45 : 0.9;
  if (grid) scene.remove(grid);
  grid = new THREE.GridHelper(400, 100, p.grid, p.grid); grid.position.y = -0.01; scene.add(grid);
  routeMat.color.set(p.blue); doneMat.color.set(p.past); thingMat.color.set(p.thing); wallMat.color.set(p.warn); sky.intensity = p.sky;
  $("theme").textContent = name === "dark" ? "Day colours" : "Night colours";
}
theme(new URLSearchParams(location.search).get("theme") || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"));
$("theme").onclick = () => theme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");

const car = new THREE.Group(), wheels = {};
scene.add(car);
new GLTFLoader().loadAsync("/lexus.glb").then(({ scene: m }) => {
  m.position.x = COG;
  m.traverse((o) => { if (o.isMesh) o.castShadow = !o.material.transparent; });
  for (const k of ["FL", "FR", "RL", "RR"]) { wheels[k] = m.getObjectByName("wheel_" + k); wheels[k].rotation.order = "YXZ"; }
  car.add(m);
}).catch(() => {
  const b = new THREE.Mesh(new THREE.BoxGeometry(4.85, 1.3, 1.82), new THREE.MeshStandardMaterial({ color: 0xf2f3f4 }));
  b.position.set(1.33, 0.75, 0); b.castShadow = true; car.add(b);
});

let route = { id: 0, pts: [] }, S = null, fresh = 0, loading = false;
function strip(mesh, pts, w) {
  const P = [], I = [];
  pts.forEach((p, i) => {
    const a = pts[Math.max(0, i - 1)], b = pts[Math.min(pts.length - 1, i + 1)], dx = b[0] - a[0], dy = b[1] - a[1], n = Math.hypot(dx, dy) || 1;
    P.push(p[0] - dy / n * w, 0, -p[1] - dx / n * w, p[0] + dy / n * w, 0, -p[1] + dx / n * w);
    if (i) { const k = 2 * i; I.push(k - 2, k - 1, k, k, k - 1, k + 1); }
  });
  mesh.geometry.dispose();
  mesh.geometry = new THREE.BufferGeometry();
  mesh.geometry.setAttribute("position", new THREE.Float32BufferAttribute(P, 3));
  mesh.geometry.setIndex(I);
  mesh.visible = pts.length > 1;
}
async function getRoute() {
  loading = true;
  try {
    route = await (await fetch("/route")).json();
    const e = route.pts.at(-1); flag.position.set(e[0], 0.03, -e[1]); drawn = -1;
  } finally { loading = false; }
}
let drawn = -1;
const things = [], pose = { x: 0, y: 0, h: 0, v: 0, steer: 0, roll: 0, set: false };
function show(s) {
  const jump = S && Math.hypot(s.x - S.x, s.y - S.y) > 3;
  S = s; fresh = performance.now(); $("lost").style.display = "none";
  if (jump) pose.set = false;
  if (s.route_id !== route.id && !loading) getRoute();
  const text = (el, v) => { if (el.textContent !== v) el.textContent = v; };
  text($("speed").firstChild, String(Math.round(s.v * 2.23694)));
  if ($("main").dataset.tone !== s.tone) { $("main").dataset.tone = s.tone; if (s.tone === "alert") chime(); }
  text($("title"), s.title); text($("detail"), s.detail); text($("msg"), s.message);
  const h = (id, ok, good, bad) => { $(id).className = ok ? "" : "bad"; text($(id).lastChild, ok ? good : bad); };
  h("hg", s.gps, `Good, ${s.gps_cm} cm`, "Lost"); h("hl", s.lidar, "Good", "Lost"); h("hc", s.computer, "Good", "Not responding");
  const rec = s.recording !== null, min = Math.floor(s.left_s / 60);
  text($("eta").firstElementChild, rec ? `${(s.recording / 10).toFixed(0)} s` : s.left_m < 1 ? "At the end" : min ? `${min} min ${s.left_s % 60} s` : `${s.left_s} s`);
  text($("eta").lastElementChild, rec ? "recorded" : `${Math.round(s.left_m)} m to go`);
  $("fill").style.width = rec ? "0" : `${100 * (1 - s.left_m / s.total)}%`;
  $("stop").disabled = s.mode !== 1;
  document.querySelector("[data-do=start]").disabled = !((s.mode === 0 || (s.mode === 3 && !s.estop)) && s.v < 0.1 && !rec);
  text(document.querySelector("[data-do=start]"), s.mode === 3 ? "Brake + start to reset" : "Brake + start button");
  $("rec").disabled = s.mode !== 0 || rec; $("save").disabled = !rec;
  $("estop").setAttribute("aria-pressed", s.estop); text($("estop"), s.estop ? "Pull the button out" : "Emergency stop button");
  for (const b of document.querySelectorAll("[data-t]")) b.setAttribute("aria-pressed", !s[b.dataset.t]);
  if (route.pts.length && drawn !== s.i) { drawn = s.i; strip(todo, route.pts.slice(s.i), 0.28); strip(done, route.pts.slice(0, s.i + 1), 0.1); }
  s.things.forEach((o, k) => {
    if (!things[k]) { things[k] = new THREE.Mesh(new THREE.CapsuleGeometry(0.5, 1, 6, 20), thingMat); things[k].castShadow = true; scene.add(things[k]); }
    const w = Math.max(o[2], 0.5); things[k].scale.set(w, 0.85, w); things[k].position.set(o[0], 0.85, -o[1]);
  });
  todo.visible = flag.visible = !rec; done.visible = !rec;
  things.forEach((m, k) => { m.visible = k < s.things.length; });
  const stopAt = s.mode === 1 && s.free !== null && s.tone === "warn" && route.pts.length;
  wall.visible = !!stopAt;
  if (stopAt) {                                             // where the front bumper will come to rest
    const k = Math.min(route.pts.length - 2, s.i + Math.round((Math.max(0, s.free - 1.5) + FRONT) / 0.25)), a = route.pts[k], b = route.pts[k + 1];
    wall.position.set(a[0], 0.25, -a[1]); wall.rotation.y = Math.atan2(b[1] - a[1], b[0] - a[0]);
  }
}
const stream = new EventSource("/events");
stream.onmessage = (e) => show(JSON.parse(e.data));
setInterval(() => { if (performance.now() - fresh > 1500) $("lost").style.display = "grid"; }, 500);

let audio;
addEventListener("pointerdown", () => { audio ||= new AudioContext(); }, { once: true });
function chime() {
  if (!audio) return;
  for (const [i, f] of [880, 660, 880, 660].entries()) {
    const o = audio.createOscillator(), g = audio.createGain(), t = audio.currentTime + i * 0.18;
    o.frequency.value = f; g.gain.setValueAtTime(0.16, t); g.gain.exponentialRampToValueAtTime(0.001, t + 0.16);
    o.connect(g).connect(audio.destination); o.start(t); o.stop(t + 0.17);
  }
}
const act = (o) => fetch("/act", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(o) }).catch(() => {});
$("stop").onclick = () => act({ do: "stop" });
for (const b of document.querySelectorAll("[data-do]")) b.onclick = () => act({ do: b.dataset.do === "start" && S?.mode === 3 ? "reset" : b.dataset.do });
for (const b of document.querySelectorAll("[data-t]")) b.onclick = () => act({ do: b.dataset.t, on: S[b.dataset.t] });
$("estop").onclick = () => act({ do: "estop", on: !S.estop });
$("rec").onclick = () => { act({ do: "record" }); $("rec").blur(); };

const held = new Set(), KEYS = { ArrowUp: "gas", ArrowDown: "brake", " ": "brake", ArrowLeft: "left", ArrowRight: "right" };
let hand = 0, sent = "";
const drive = (force) => {
  const o = { do: "drive", steer: hand, gas: +held.has("gas"), brake: held.has("brake"), grab: held.has("grab") }, k = JSON.stringify(o);
  if (k !== sent || force) { sent = k; act(o); }
};
addEventListener("keydown", (e) => {
  if (e.key === "Escape") return act({ do: "estop", on: true });
  if (e.key === " " && e.target.closest?.("button,summary")) return;      // Space still presses a focused button
  if (KEYS[e.key]) { held.add(KEYS[e.key]); e.preventDefault(); drive(); }
});
addEventListener("keyup", (e) => { if (KEYS[e.key]) { held.delete(KEYS[e.key]); drive(); } });
addEventListener("blur", () => { held.clear(); drive(); });
for (const [id, k] of [["foot", "brake"], ["grab", "grab"]]) {
  const b = $(id), up = () => { if (held.delete(k)) drive(); };
  b.onpointerdown = (e) => { b.setPointerCapture(e.pointerId); held.add(k); drive(); };
  b.onpointerup = b.onpointercancel = up;
  b.onkeydown = (e) => { if (e.key === "Enter") { held.add(k); drive(); } };
  b.onkeyup = up; b.onblur = up;
}
setInterval(() => {                                           // the wheel turns while an arrow is held and centres after
  const want = held.has("left") - held.has("right"), was = hand;
  hand += Math.max(-0.08, Math.min(0.08, want - hand));
  if (Math.abs(hand) < 0.01 && !want) hand = 0;
  if (hand !== was) drive();
}, 50);

const size = () => { renderer.setSize(innerWidth, innerHeight); camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix(); };
addEventListener("resize", size); size();
const eye = new THREE.Vector3(), aim = new THREE.Vector3(), at = new THREE.Vector3();
let last = performance.now();
renderer.setAnimationLoop((now) => {
  const dt = Math.min(0.1, (now - last) / 1000); last = now;
  if (S) {
    const k = pose.set ? 1 - Math.exp(-dt * 10) : 1;
    pose.x += (S.x - pose.x) * k; pose.y += (S.y - pose.y) * k; pose.v += (S.v - pose.v) * k; pose.steer += (S.steer - pose.steer) * k;
    pose.h += Math.atan2(Math.sin(S.h - pose.h), Math.cos(S.h - pose.h)) * k;
    pose.roll -= pose.v * dt / TYRE_R;
    car.position.set(pose.x, 0, -pose.y); car.rotation.y = pose.h; car.updateMatrixWorld();
    for (const w in wheels) wheels[w].rotation.set(0, w[0] === "F" ? pose.steer : 0, pose.roll);
    const narrow = innerWidth < 820, c = pose.set ? 1 - Math.exp(-dt * 3) : 1;
    eye.lerp(at.set(narrow ? -11 : -7.5, narrow ? 7.5 : 4.6, 0).applyMatrix4(car.matrixWorld), c);
    aim.lerp(at.set(narrow ? 2.5 : 5.5, 0, 0).applyMatrix4(car.matrixWorld), c);
    camera.position.copy(eye); camera.lookAt(aim);
    sun.position.copy(car.position).add(at.set(6, 16, 5)); sun.target.position.copy(car.position);
    pose.set = true;
  }
  renderer.render(scene, camera);
});
