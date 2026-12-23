// flightsim world viewer: live 3D scene, URDF rendering, fleet control over WebSocket.
//
// Frames: the server speaks NED (north, east, down, metres from home) and quaternions
// body FRD -> NED. URDF models are FLU (REP-103). Everything 3D lives under `ned`, a group
// whose matrix maps NED onto Three.js's Y-up frame, so the rest of the code stays in NED.

import * as THREE from "three";
import { icon } from "./icons.js";
import { showInstruments, telemetry } from "./instruments.js";
import { missionPanel } from "./mission.js";
import { alpineWeather } from "./weather.js";
import { alpineRange, dressPad, dressOffice, dressGate } from "./landscape.js";
import { equipAirframe, rotorBlur } from "./airframe.js";
import { lamps, lightPool } from "./lighting.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { CSS2DRenderer, CSS2DObject } from "three/addons/renderers/CSS2DRenderer.js";
import { STLLoader } from "three/addons/loaders/STLLoader.js";
import { OBJLoader } from "three/addons/loaders/OBJLoader.js";
import { ColladaLoader } from "three/addons/loaders/ColladaLoader.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { PLYLoader } from "three/addons/loaders/PLYLoader.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";

const $ = (id) => document.getElementById(id);
const fmt = (v, d = 1) => (v == null || Number.isNaN(v) ? "-" : Number(v).toFixed(d));

// ------------------------------------------------------------------------------ auth token
const QS = new URLSearchParams(location.search);     // ?vehicle=alpha&cam=follow|top|orbit
const urlToken = QS.get("token");
if (urlToken) {
  document.cookie = `flightsim_token=${encodeURIComponent(urlToken)}; path=/; SameSite=Strict`;
  QS.delete("token");
  history.replaceState(null, "", location.pathname + (QS.toString() ? `?${QS}` : ""));
}

// ------------------------------------------------------------------------------ connection
const conn = {
  ws: null, nextId: 1, pending: new Map(), retry: 500,
  connect() {
    const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
    this.ws = ws;
    setConn("connecting", "");
    ws.onopen = () => { this.retry = 500; setConn("live", "ok"); ws.send(JSON.stringify({ op: "stream", params: { rate: 30 } })); };
    ws.onmessage = (e) => onMessage(JSON.parse(e.data));
    ws.onclose = () => {
      setConn("offline - retrying", "bad");
      for (const p of this.pending.values()) p.reject(new Error("connection lost"));
      this.pending.clear();
      setTimeout(() => this.connect(), this.retry);
      this.retry = Math.min(this.retry * 2, 8000);
    };
  },
  call(op, params = {}) {
    return new Promise((resolve, reject) => {
      if (!this.ws || this.ws.readyState !== 1) return reject(new Error("not connected"));
      const id = this.nextId++;
      this.pending.set(id, { resolve, reject });
      this.ws.send(JSON.stringify({ id, op, params }));
    });
  },
};
function setConn(text, cls) { $("conn-text").textContent = text; $("conn-dot").className = cls; }

async function api(op, params, okMsg) {
  try {
    const r = await conn.call(op, params);
    if (okMsg) toast(okMsg);
    return r;
  } catch (e) { toast(e.message, true); return null; }
}

function toast(msg, err = false) {
  const d = document.createElement("div");
  d.textContent = msg; if (err) d.className = "err";
  $("toast").appendChild(d); setTimeout(() => d.remove(), 4000);
}

// ------------------------------------------------------------------------------ scene
const host = $("canvas-host");
const renderer = new THREE.WebGLRenderer({ antialias: true, logarithmicDepthBuffer: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
host.appendChild(renderer.domElement);
const labels = new CSS2DRenderer();
labels.domElement.style.position = "absolute"; labels.domElement.style.inset = "0"; labels.domElement.style.pointerEvents = "none";
host.appendChild(labels.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x445363);
scene.fog = new THREE.Fog(0x445363, 300, 1100);
scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), 0.04).texture;
scene.environmentIntensity = 0.4;
let dome, weather;
const camera = new THREE.PerspectiveCamera(58, 1, 0.012, 5000);
camera.position.set(-18, 14, 22);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true; controls.dampingFactor = 0.12; controls.maxPolarAngle = Math.PI * 0.495;
controls.target.set(0, 2, 0);

const ambient = new THREE.HemisphereLight(0xd3e6ff, 0x8b7965, 1.15);
scene.add(ambient);
const sun = new THREE.DirectionalLight(0xffefd4, 2.35);
sun.position.set(-60, 120, 40); sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
sun.shadow.bias = -0.00002;
sun.shadow.normalBias = 0.003;
Object.assign(sun.shadow.camera, { left: -12, right: 12, top: 12, bottom: -12, near: 1, far: 400 });
scene.add(sun, sun.target);

// NED -> three (x = east, y = up, z = south)
const ned = new THREE.Group();
ned.matrixAutoUpdate = false;
ned.matrix.set(0, 1, 0, 0, 0, 0, -1, 0, -1, 0, 0, 0, 0, 0, 0, 1);
scene.add(ned);
const nedToThree = (n, e, d) => new THREE.Vector3(e, -d, -n);

// ground, grid, compass
const ground = new THREE.Mesh(new THREE.PlaneGeometry(4000, 4000),
  new THREE.MeshStandardMaterial({ color: 0x3b434b, roughness: 1 }));
ground.rotation.x = Math.PI;        // plane normal +z (down) -> up
ground.receiveShadow = true;
const gridScene = new THREE.Group(); ned.add(gridScene); gridScene.add(ground);
function grid(size, div, color, opacity) {
  const g = new THREE.GridHelper(size, div, color, color);
  g.material.transparent = true; g.material.opacity = opacity; g.material.depthWrite = false;
  g.rotation.x = Math.PI / 2; g.position.z = -0.005;   // XZ grid -> NED horizontal plane
  return g;
}
gridScene.add(grid(1000, 100, 0x56616c, 0.35), grid(1000, 20, 0x7d8994, 0.45));
const north = new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(0, 0, -0.02), 6, 0xf2b33d, 0.8, 0.5);
gridScene.add(north);
const nLabel = new CSS2DObject(Object.assign(document.createElement("div"), { className: "label3d scenery", textContent: "N" }));
nLabel.position.set(7, 0, -0.02); gridScene.add(nLabel);

// ------------------------------------------------------------------------------ model loading (URDF)
const meshCache = new Map();
const loaders = { stl: new STLLoader(), obj: new OBJLoader(), dae: new ColladaLoader(), gltf: new GLTFLoader(), ply: new PLYLoader() };
function material(color) {
  const c = color || [0.62, 0.65, 0.7, 1];
  return new THREE.MeshStandardMaterial({ color: new THREE.Color(c[0], c[1], c[2]).convertSRGBToLinear(),
    roughness: 0.65, metalness: 0.15, transparent: c[3] < 1, opacity: c[3] });
}
function loadMesh(url, format) {
  if (!meshCache.has(url)) {
    meshCache.set(url, new Promise((resolve, reject) => {
      loaders[format].load(url, (res) => {
        let obj;
        if (format === "stl" || format === "ply") {
          res.computeVertexNormals();
          obj = new THREE.Mesh(res); obj.userData.plain = true;
        } else if (format === "dae") {
          obj = res.scene;
          // ColladaLoader turns Z_UP files Y-up; URDF frames are Z-up, so undo it (or convert Y_UP files)
          if (Math.abs(obj.rotation.x) > 1e-6) obj.rotation.set(0, 0, 0); else obj.rotation.set(Math.PI / 2, 0, 0);
        } else if (format === "gltf") {
          obj = res.scene; obj.rotation.set(Math.PI / 2, 0, 0);      // glTF is Y-up
        } else obj = res;
        obj.traverse(child => {
          if (child.geometry) child.geometry.userData.shared = true;
          if (child.material) {
            for (const mat of [child.material].flat()) mat.userData.shared = true;
          }
        });
        resolve(obj);
      }, undefined, () => reject(new Error(`failed to load ${url}`)));
    }));
  }
  return meshCache.get(url).then((o) => o.clone(true));
}
function setRPY(obj, o) { obj.position.fromArray(o.xyz); obj.rotation.set(o.rpy[0], o.rpy[1], o.rpy[2], "ZYX"); }

// Build a URDF description into a THREE.Group (frame FLU). Returns {root, joints, ready}.
function buildModel(desc) {
  const links = {}, joints = {}, loads = [];
  for (const [name, link] of Object.entries(desc.links)) {
    const g = new THREE.Group(); g.name = name; links[name] = g;
    for (const v of link.visuals) {
      const holder = new THREE.Group(); setRPY(holder, v.origin); g.add(holder);
      const geo = v.geometry;
      if (geo.type === "mesh") {
        loads.push(loadMesh(geo.url, geo.format).then((obj) => {
          obj.scale.multiply(new THREE.Vector3().fromArray(geo.scale));
          obj.traverse((m) => {
            if (!m.isMesh) return;
            m.castShadow = m.receiveShadow = true;
            if (obj.userData.plain || v.color || !m.material) m.material = material(v.color);
          });
          holder.add(obj);
        }).catch((e) => toast(e.message, true)));
      } else {
        let g3;
        if (geo.type === "box") g3 = new THREE.BoxGeometry(...geo.size);
        else if (geo.type === "sphere") g3 = new THREE.SphereGeometry(geo.radius, 24, 16);
        else { g3 = new THREE.CylinderGeometry(geo.radius, geo.radius, geo.length, 28); g3.rotateX(Math.PI / 2); }
        const m = new THREE.Mesh(g3, material(v.color)); m.castShadow = m.receiveShadow = true; holder.add(m);
      }
    }
  }
  for (const j of desc.joints) {
    const origin = new THREE.Group(); setRPY(origin, j.origin);
    const motion = new THREE.Group();
    motion.userData = { axis: new THREE.Vector3().fromArray(j.axis).normalize(), type: j.type, angle: 0 };
    links[j.parent].add(origin); origin.add(motion); motion.add(links[j.child]);
    joints[j.name] = motion;
  }
  return { root: links[desc.root], joints, ready: Promise.all(loads) };
}

function fallbackQuad() {        // vehicles spawned without a model: simple quad-X in FLU
  const links = { base: { visuals: [{ origin: { xyz: [0, 0, 0], rpy: [0, 0, 0] }, geometry: { type: "box", size: [0.18, 0.18, 0.07] }, color: [0.25, 0.27, 0.3, 1] },
    { origin: { xyz: [0, 0, 0], rpy: [0, 0, Math.PI / 4] }, geometry: { type: "box", size: [0.5, 0.025, 0.02] }, color: [0.2, 0.2, 0.22, 1] },
    { origin: { xyz: [0, 0, 0], rpy: [0, 0, -Math.PI / 4] }, geometry: { type: "box", size: [0.5, 0.025, 0.02] }, color: [0.2, 0.2, 0.22, 1] },
    { origin: { xyz: [0, 0, -0.09], rpy: [0, 0, 0] }, geometry: { type: "box", size: [0.2, 0.14, 0.01] }, color: [0.2, 0.2, 0.22, 1] }] } };
  const joints = [], hubs = [[0.177, -0.177], [-0.177, 0.177], [0.177, 0.177], [-0.177, -0.177]];
  hubs.forEach(([x, y], i) => {
    links[`rotor_${i}`] = { visuals: [{ origin: { xyz: [0, 0, 0], rpy: [0, 0, 0] }, geometry: { type: "box", size: [0.24, 0.02, 0.004] }, color: [0.07, 0.07, 0.08, 1] }] };
    joints.push({ name: `rotor_${i}_joint`, type: "continuous", parent: "base", child: `rotor_${i}`, origin: { xyz: [x, y, 0.03], rpy: [0, 0, 0] }, axis: [0, 0, 1] });
  });
  return { desc: { name: "quad", root: "base", links, joints },
    rotors: [0, 1, 2, 3].map((i) => ({ joint: `rotor_${i}_joint`, motor: i, direction: i < 2 ? "ccw" : "cw" })) };
}

// ------------------------------------------------------------------------------ world objects
const S = { info: null, revision: -1, vehicles: new Map(), models: new Map(), selected: null, state: null,
  cam: "orbit", trails: true, labels: true, pick: null, log: [], paused: false, speed: 1 };

const FRD_TO_FLU = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), Math.PI);

function labelEl(text, cls) {
  const d = document.createElement("div"); d.className = `label3d ${cls || ""}`; d.textContent = text; return d;
}

class VehicleView {
  constructor(info) {
    this.name = info.name;
    this.group = new THREE.Group();                  // NED position + attitude
    const flu = new THREE.Group(); flu.quaternion.copy(FRD_TO_FLU); this.group.add(flu);
    let desc = info.model, rotors = info.rotors;
    if (!desc) { const f = fallbackQuad(); desc = f.desc; rotors = f.rotors; }
    const m = buildModel(desc);
    const com = info.com || [0, 0, 0];
    m.root.position.set(-com[0], -com[1], -com[2]);
    flu.add(m.root);
    const equipped = dome && desc.name === "x500";
    if (equipped) {
      equipAirframe(m.root);
      this.spill = lightPool(ned,0xff0c23,.34,.75,.64);
      this.spill.rotation.x = Math.PI;
    }

    this.rotors = (rotors || []).map((r) => ({ ...r, obj: m.joints[r.joint] })).filter((r) => r.obj);
    this.gear = 0.15;
    m.ready.then(() => {              // landing gear height: lowest point below the centre of mass
      if (equipped) for (const r of this.rotors) r.blur = rotorBlur(r.obj);
      // Measure in airframe coordinates. World-aligned bounds would change the
      // gear height if the model finished loading while banking or yawing.
      flu.updateWorldMatrix(true,true);
      const inv = flu.matrixWorld.clone().invert();
      const relative = new THREE.Matrix4();
      const bounds = new THREE.Box3();
      const local = new THREE.Box3();
      m.root.traverse(obj => {
        if (!obj.isMesh) return;
        if (!obj.geometry.boundingBox) obj.geometry.computeBoundingBox();
        relative.multiplyMatrices(inv,obj.matrixWorld);
        local.union(bounds.copy(obj.geometry.boundingBox).applyMatrix4(relative));
      });
      if (Number.isFinite(local.min.z)) this.gear = Math.max(0, -local.min.z) + (dome ? 0.025 : 0);
    });
    this.el = labelEl(info.name); this.el.onclick = () => select(this.name);
    this.label = new CSS2DObject(this.el); ned.add(this.label);
    ned.add(this.group);
    // trail
    this.trailMax = 4000; this.trailN = 0;
    this.trailPos = new Float32Array(this.trailMax * 3);
    const tg = new THREE.BufferGeometry(); tg.setAttribute("position", new THREE.BufferAttribute(this.trailPos, 3));
    tg.setDrawRange(0, 0);
    this.trail = new THREE.Line(tg, new THREE.LineBasicMaterial({ color: 0xf9d9a9, transparent: true, opacity: 0.7 }));
    this.trail.frustumCulled = false; ned.add(this.trail);
    this.sp = new THREE.Mesh(new THREE.TorusGeometry(0.35, 0.015, 6, 40), new THREE.MeshBasicMaterial({ color: 0xff4b56, transparent: true, opacity: 0.8 }));
    this.sp.visible = false; ned.add(this.sp);
    this.hist = { t: [], alt: [], spd: [], bat: [], tilt: [] };
    this.lastHist = -1;
  }
  update(s, dt) {
    this.s = s;
    const p = s.pos;
    this.group.position.set(p[0], p[1], p[2] - this.gear);
    this.group.quaternion.set(s.q[1], s.q[2], s.q[3], s.q[0]);
    if (this.spill) {
      this.spill.position.set(p[0],p[1],-.0265);
      this.spill.material.opacity = .37 / (1 + p[2]*p[2]*20);
      this.spill.visible = p[2] > -1.5;
    }
    this.label.position.set(p[0], p[1], p[2] - this.gear - 0.55);
    for (const r of this.rotors) {
      const w = s.rotor_speed[r.motor] || 0, dir = r.direction === "cw" ? -1 : 1;
      r.blur?.(w);
      r.obj.userData.angle = (r.obj.userData.angle + dir * Math.min(w * 0.09, 45) * dt) % (2*Math.PI);
      r.obj.quaternion.setFromAxisAngle(r.obj.userData.axis, r.obj.userData.angle);
    }
    // trail
    const last = this.trailN ? this.trailPos.subarray((this.trailN - 1) * 3, this.trailN * 3) : null;
    const pz = p[2] - this.gear;
    if (!s.on_ground && (!last || Math.hypot(last[0] - p[0], last[1] - p[1], last[2] - pz) > 0.25)) {
      if (this.trailN === this.trailMax) { this.trailPos.copyWithin(0, 3); this.trailN--; }
      this.trailPos.set([p[0], p[1], pz], this.trailN * 3); this.trailN++;
      this.trail.geometry.setDrawRange(0, this.trailN); this.trail.geometry.attributes.position.needsUpdate = true;
    }
    this.trail.visible = S.trails && (S.cam !== "fpv" || this.name !== S.selected);
    if (S.trails && ["top","orbit"].includes(S.cam) && s.setpoint?.every(Number.isFinite) && s.armed) {
      this.sp.visible = true; this.sp.position.set(s.setpoint[0], s.setpoint[1], -s.setpoint[2] - this.gear);
    } else this.sp.visible = false;
    // label
    const bad = s.crashed || s.fsw_error;
    this.el.className = `label3d ${S.selected === this.name ? "sel" : ""} ${bad ? "bad" : ""}`;
    this.el.innerHTML = `${esc(this.name)}<small>${bad ? (s.crashed ? "CRASHED" : "FSW ERROR") : esc(s.mode || "")}</small>`;
    if (S.cam === "top") {
      this.el.textContent = this.name.slice(0,2);
      this.el.title = this.name;
      this.el.classList.add("compact");
    }
    this.label.visible = !S.pick && S.labels && (S.selected !== this.name || !["follow", "fpv"].includes(S.cam));
    // history for sparklines (10 Hz sim time)
    if (s.t - this.lastHist >= 0.1 || s.t < this.lastHist) {
      if (s.t < this.lastHist) for (const k in this.hist) this.hist[k].length = 0;
      this.lastHist = s.t;
      const h = this.hist, v = s.vel, q = s.q;
      h.t.push(s.t); h.alt.push(-p[2]); h.spd.push(Math.hypot(v[0], v[1], v[2])); h.bat.push(s.battery.soc * 100);
      h.tilt.push(Math.acos(Math.min(1, 1 - 2 * (q[1] * q[1] + q[2] * q[2]))) * 180 / Math.PI);
      if (h.t.length > 900) for (const k in h) h[k].shift();
    }
  }
  dispose() {
    ned.remove(this.group, this.label);
    this.label.element.remove();
    for (const obj of [this.trail, this.sp, this.spill]) {
      if (!obj) continue;
      obj.removeFromParent();
      obj.geometry.dispose();
      obj.material.dispose();
    }
    releaseModel(this.group);
  }
}

// Loaded meshes, light textures and the X500 kit are shared across instances.
function releaseModel(group) {
  group.traverse(obj => {
    if (!obj.isMesh && !obj.isPoints) return;
    if (!obj.geometry.userData.shared) obj.geometry.dispose();
    const materials = Array.isArray(obj.material) ? obj.material : [obj.material];
    for (const material of materials) {
      if (material.userData.shared) continue;
      if (material.map?.userData.local) material.map.dispose();
      material.dispose();
    }
  });
}

class ModelView {
  constructor(info) {
    this.name = info.name; this.key = JSON.stringify([info.path, info.model.name]);
    this.group = new THREE.Group();
    const flu = new THREE.Group(); flu.quaternion.copy(FRD_TO_FLU); this.group.add(flu);
    flu.add(buildModel(info.model).root);
    if (dome && info.model.name === "building") dressOffice(this.group);
    if (dome && info.model.name === "landing_pad") dressPad(this.group);
    if (dome && info.model.name === "radio_tower") lamps(this.group, [[0,0,-44.38]], 6, 0xff2531);
    if (dome && info.model.name === "inspection_gate") {
      flu.traverse(m => { if (m.isMesh) m.material.color.setHex(0x513237); });
      dressGate(this.group);
    }
    ned.add(this.group);
    this.place(info);
  }
  place(info) {
    this.group.position.set(info.pos[0], info.pos[1], -info.pos[2]);
    this.group.rotation.set(0, 0, info.yaw_deg * Math.PI / 180);
  }
  dispose() { ned.remove(this.group); releaseModel(this.group); }
}

// ------------------------------------------------------------------------------ messages
function onMessage(m) {
  if (m.type === "state") return onState(m);
  if (m.type === "response") {
    const p = conn.pending.get(m.id); if (!p) return;
    conn.pending.delete(m.id);
    m.ok ? p.resolve(m.result) : p.reject(new Error(m.error.message));
    return;
  }
  if (m.type === "hello") {
    $("log-body").innerHTML = ""; S.log = [];
    for (const e of m.recent_events || []) addLog(e, true);
    return applyInfo(m.world);
  }
  if (m.type === "world_changed") {
    if (m.what === "vehicle_restarted") {
      S.vehicles.get(m.name)?.dispose();
      S.vehicles.delete(m.name);
    }
    addLog({ world_t: S.state?.t, vehicle: "world", kind: "world", name: m.what, detail: m.name });
    return refreshInfo();
  }
  if (m.type === "event") return addLog(m);
}

let infoBusy = false, infoAgain = false;
async function refreshInfo() {
  if (infoBusy) { infoAgain = true; return; }
  infoBusy = true;
  try { applyInfo(await conn.call("world.info")); } catch (e) { /* reconnect handles it */ }
  infoBusy = false;
  if (infoAgain) { infoAgain = false; refreshInfo(); }
}

function applyInfo(info) {
  S.info = info; S.revision = info.revision;
  if (!dome && info.landscape === "alpine") {
    gridScene.visible = false;
    dome = alpineRange(scene);
    ambient.color.setHex(0xb7d9ff);
    ambient.groundColor.setHex(0x412b34);
    ambient.intensity = 0.65;
    const key = new THREE.DirectionalLight(0xcae2ff,1.45);
    key.position.set(3,5,-2);
    const rim = new THREE.DirectionalLight(0x9bccff,0.75);
    rim.position.set(1,2,4);
    scene.add(key,rim);
    weather = alpineWeather(scene, dome, sun, key, rim, QS.get("weather"));
  }
  $("world-name").textContent = info.name;
  const legacy = !info.landscape;
  $("legacy").classList.toggle("hidden",!legacy);
  for (const id of ["launch","reload","reset","train"]) $(id).disabled = legacy;
  $("d-name").replaceChildren(...info.vehicles.map(v=>new Option(v.name,v.name)));
  const vnames = new Set(info.vehicles.map((v) => v.name));
  for (const [n, v] of S.vehicles) if (!vnames.has(n)) { v.dispose(); S.vehicles.delete(n); if (S.selected === n) select(null); }
  for (const v of info.vehicles) if (!S.vehicles.has(v.name)) S.vehicles.set(v.name, new VehicleView(v));
  const mnames = new Set(info.models.map((m) => m.name));
  for (const [n, m] of S.models) if (!mnames.has(n)) { m.dispose(); S.models.delete(n); }
  for (const m of info.models) {
    const cur = S.models.get(m.name);
    if (cur) cur.place(m); else S.models.set(m.name, new ModelView(m));
  }
  renderModelList(); renderVehicleList();
  fillFaultTypes();
  if (!S.selected && info.vehicles.length) {
    const want = QS.get("vehicle");
    select(info.vehicles.some((v) => v.name === want) ? want : info.vehicles[0].name);
    if (!S.camInit) { S.camInit = true; setCam(QS.get("cam") || (dome ? "follow" : "orbit")); }
  }
  if (S.selected) renderDetailStatic();
}

let lastFrameT = null;
function onState(m) {
  S.state = m; S.paused = m.paused; S.speed = m.speed;
  if (m.revision !== S.revision) refreshInfo();
  $("sim-t").textContent = clock(m.t);
  $("rtf").textContent = m.paused ? "PAUSED" : `RTF ${fmt(m.rtf, 2)}×`;
  const w = m.wind; $("wind").textContent = `${fmt(Math.hypot(w[0], w[1]), 1)} m/s ${dirDeg(w)}`;
  if ($("btn-step").disabled === m.paused || lastFrameT == null) {
    $("btn-pause").innerHTML = icon(m.paused ? "play" : "pause");
    $("btn-step").disabled = !m.paused;
  }
  if (Number($("speed").value) !== m.speed) $("speed").value = m.speed === 0.5 ? ".5" : String(m.speed);
  const dt = lastFrameT == null ? 0 : Math.max(0, Math.min(0.2, m.t - lastFrameT)) / Math.max(m.speed, 1e-3);
  lastFrameT = m.t;
  for (const s of m.vehicles) S.vehicles.get(s.name)?.update(s, m.paused ? 0 : dt);
  if ($("world-dialog").open) updateVehicleCards();
  updateDetail(); updateMission();
}
const clock = (t) => { t = Math.round(t * 10) / 10; const mm = Math.floor(t / 60), ss = t - mm * 60; return `${String(mm).padStart(2, "0")}:${ss.toFixed(1).padStart(4, "0")}`; };
const dirDeg = (w) => { if (Math.hypot(w[0], w[1]) < 0.05) return ""; const from = (Math.atan2(-w[1], -w[0]) * 180 / Math.PI + 360) % 360; return `from ${from.toFixed(0)}°`; };

// ------------------------------------------------------------------------------ fleet list
function renderVehicleList() {
  const list = $("vehicle-list"); list.innerHTML = "";
  for (const v of S.info.vehicles) {
    const c = document.createElement("div"); c.className = "vcard"; c.dataset.name = v.name;
    c.innerHTML = `<div class="top"><span class="nm">${esc(v.name)}</span><span class="mode off">-</span></div>
      <div class="meta"><span class="alt">alt -</span><span class="spd">- m/s</span><span class="bat">-%</span></div><div class="bar"><i></i></div>`;
    c.onclick = () => { select(v.name); $("world-dialog").close(); };
    list.appendChild(c);
  }
  if (!S.info.vehicles.length) list.innerHTML = `<p class="hint">No vehicles. Use the Spawn tab.</p>`;
}
function modeClass(s) { return s.crashed || s.fsw_error ? "bad" : s.armed ? "armed" : s.mode === "DISARMED" ? "off" : ""; }
function updateVehicleCards() {
  for (const c of document.querySelectorAll(".vcard")) {
    const v = S.vehicles.get(c.dataset.name); if (!v || !v.s) continue;
    const s = v.s;
    c.classList.toggle("sel", S.selected === v.name);
    const md = c.querySelector(".mode"); md.textContent = s.crashed ? "CRASHED" : s.fsw_error ? "FSW ERR" : (s.mode || "-"); md.className = `mode ${modeClass(s)}`;
    c.querySelector(".alt").textContent = `alt ${fmt(-s.pos[2])}`;
    c.querySelector(".spd").textContent = `${fmt(Math.hypot(...s.vel))} m/s`;
    c.querySelector(".bat").textContent = `${fmt(s.battery.soc * 100, 0)}%`;
    const bar = c.querySelector(".bar i"); bar.style.width = `${s.battery.soc * 100}%`;
    bar.style.background = s.battery.soc > 0.3 ? "var(--green)" : s.battery.soc > 0.15 ? "var(--accent)" : "var(--red)";
  }
}
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

// ------------------------------------------------------------------------------ selected vehicle
function select(name) {
  if (S.pick) cancelPick();
  S.selected = name;
  if (!name && S.cam === "fpv") setCam("orbit");
  $("detail").classList.toggle("hidden", !name); $("detail-empty").classList.toggle("hidden", !!name);
  showInstruments(!!name);
  if (name) renderDetailStatic();
  updateVehicleCards();
}
function renderDetailStatic() {
  const info = S.info?.vehicles.find((v) => v.name === S.selected); if (!info) return;
  $("d-name").value = info.name;
  $("model").textContent = (info.model?.name || info.vehicle.preset || "Quad-X").toUpperCase() + " · " + fmt(info.vehicle.mass,2) + " kg";
  $("fsw").value = info.fsw === S.info.default_fsw ? "" : info.fsw;
  $("fsw").title = info.fsw;
  $("d-warn").textContent = (info.warnings || []).join(" ");
}
$("d-name").onchange = e => select(e.target.value);
const sampleAge = (s,k) => s.sensors?.[k] ? fmt(s.t - s.sensors[k].t,2) + " s" : "—";
const KV = [["IMU AGE",s=>sampleAge(s,"imu")],["GNSS AGE",s=>sampleAge(s,"gps")],["GNSS FIX",s=>s.sensors?.gps?.fix ? s.sensors.gps.sats+" sats" : "No fix"],["BAROMETER AGE",s=>sampleAge(s,"baro")],
  ["MAG AGE",s=>sampleAge(s,"mag")],["MOTORS %",s=>s.motor_cmd.map(v=>Math.round(v*100)).join(" / ")],["ALT", (s) => `${fmt(-s.pos[2])} m`], ["SPEED", (s) => `${fmt(Math.hypot(...s.vel))} m/s`],
  ["N / E", (s) => `${fmt(s.pos[0])} / ${fmt(s.pos[1])}`], ["HEADING", (s) => `${fmt(yawDeg(s.q), 0)}°`],
  ["BATTERY", (s) => `${fmt(s.battery.v, 2)} V ${fmt(s.battery.soc * 100, 0)}%`], ["CURRENT", (s) => `${fmt(s.battery.a, 1)} A`],
  ["FAULTS", (s) => (s.faults.length ? s.faults.join(", ") : "none")], ["STATUS", (s) => s.crashed ? `crash: ${s.crash_reason}` : s.fsw_error ? s.fsw_error.kind : s.on_ground ? "on ground" : "airborne"]];
const yawDeg = (q) => ((Math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] * q[2] + q[3] * q[3])) * 180 / Math.PI) + 360) % 360;
function updateDetail() {
  const v = S.vehicles.get(S.selected); if (!v || !v.s) return;
  const s = v.s;
  const md = $("d-mode"); md.textContent = s.crashed ? "CRASHED" : s.fsw_error ? "FSW ERROR" : (s.mode || "-"); md.className = `mode ${modeClass(s)}`;
  telemetry(s, yawDeg(s.q), S.labels ? S.cam : null, camera.fov);
  $("ground-status").textContent = s.fsw_error ? "Controller error" : s.crashed ? "Crashed" : s.on_ground ? "On ground" : "Airborne";
  $("ground-status").title = s.fsw_error?.message || s.crash_reason || "";
  const arm = document.querySelector(".cmds button");
  const next = s.armed ? "disarm" : "arm";
  if (arm.dataset.cmd !== next) {
    arm.dataset.cmd = next;
    arm.innerHTML = icon("power") + (s.armed ? "Disarm" : "Arm");
  }
  if (!$("history").offsetWidth) return;
  $("d-kv").innerHTML = KV.map(([k, f]) => `<div><label>${k}</label><span>${esc(f(s))}</span></div>`).join("");
  spark("sp-alt", v.hist.alt, 0x4fc3d9); spark("sp-spd", v.hist.spd, 0xf2b33d); spark("sp-bat", v.hist.bat, 0x4fd48a, 0, 100); spark("sp-tilt", v.hist.tilt, 0xa68cf5, 0);
}
function spark(id, data, color, lo, hi) {
  const cv = $(id), dpr = devicePixelRatio || 1, W = cv.clientWidth, H = cv.clientHeight;
  if (cv.width !== W * dpr) { cv.width = W * dpr; cv.height = H * dpr; }
  const g = cv.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
  const hex = `#${color.toString(16).padStart(6, "0")}`;
  g.font = "600 9px ui-monospace, Menlo, monospace"; g.fillStyle = "#a2aebd"; g.fillText(cv.dataset.label, 6, 12);
  if (data.length < 2) return;
  let mn = lo ?? Math.min(...data), mx = hi ?? Math.max(...data);
  if (mx - mn < 1e-6) { mx += 1; mn -= 1; }
  g.fillStyle = hex; g.textAlign = "right"; g.fillText(fmt(data[data.length - 1], 1), W - 6, 12); g.textAlign = "left";
  g.beginPath(); g.strokeStyle = hex; g.lineWidth = 1.5;
  data.forEach((v, i) => { const x = (i / (data.length - 1)) * (W - 4) + 2, y = H - 4 - ((v - mn) / (mx - mn)) * (H - 20); i ? g.lineTo(x, y) : g.moveTo(x, y); });
  g.stroke();
}

// commands
document.querySelectorAll("[data-cmd]").forEach((b) => b.onclick = () => {
  const cmd = b.dataset.cmd, p = { name: S.selected, cmd };
  if (cmd === "takeoff") p.alt = Number($("c-alt").value);
  api("vehicle.command", p, `${S.selected}: ${cmd}`);
});
document.querySelectorAll("[data-all]").forEach((b) => b.onclick = () => {
  const cmd = b.dataset.all; api("vehicle.command", { name: "*", cmd }, `all: ${cmd}`);
});
$("c-goto").onclick = () => startPick(`Click the map: goto for ${S.selected} at ${$("c-alt").value} m`, false, ([pt]) => {
  api("vehicle.command", { name: S.selected, cmd: "goto", n: round2(pt.n), e: round2(pt.e), alt: Number($("c-alt").value), speed: Number($("c-speed").value) },
    `${S.selected}: goto ${fmt(pt.n)}, ${fmt(pt.e)}`);
});
$("d-remove").onclick = () => { if (confirm(`Remove ${S.selected}?`)) api("vehicle.remove", {name:S.selected}); };
$("reset").onclick = () => api("vehicle.restart", { name:S.selected }, "Vehicle reset");
$("reload").onclick = () => api("vehicle.restart", {name:S.selected, fsw:$("fsw").value.trim()}, "Controller restarted at spawn");
const round2 = (x) => Math.round(x * 100) / 100;

// faults
const FAULTS = {
  motor_failure: [["motor", "int", 0, "0 FR · 1 RL · 2 FL · 3 RR"], ["efficiency", "num", 0, "0 = dead, 0.7 = damaged"]],
  sensor_dropout: [["sensor", "sensor", "gps"]], gps_dropout: [], sensor_stuck: [["sensor", "sensor", "baro"]],
  sensor_bias: [["sensor", "sensor", "baro"], ["bias", "json", "2.0", "number or [x,y,z]"]],
  gps_glitch: [["offset", "json", "[15, 0, 0]", "[n, e, d] m"]], sensor_noise: [["sensor", "sensor", "gyro"], ["scale", "num", 5]],
  wind_gust: [["velocity", "json", "[8, 0, 0]", "[n, e, d] m/s, whole world"]], battery_drop: [["soc", "num", 0.2]],
  payload_change: [["mass_delta", "num", -0.3, "kg"]], actuator_freeze: [], actuator_delay: [["ms", "num", 40]],
  external_force: [["force", "json", "[0, 5, 0]", "[n, e, d] N"]],
};
const SENSORS = ["gyro", "accel", "imu", "baro", "mag", "gps", "battery"];
function fillFaultTypes() {
  const sel = $("f-type"); if (sel.options.length) return;
  for (const t of S.info.fault_types) sel.add(new Option(t.replace(/_/g, " "), t));
  sel.onchange = renderFaultFields; renderFaultFields();
}
function renderFaultFields() {
  const f = FAULTS[$("f-type").value] || [];
  $("f-fields").innerHTML = f.map(([k, kind, def, hint]) => kind === "sensor"
    ? `<label>${k}<select data-k="${k}" data-kind="str">${SENSORS.map((s) => `<option ${s === def ? "selected" : ""}>${s}</option>`).join("")}</select></label>`
    : `<label>${k}${hint ? ` <span class="dim">(${hint})</span>` : ""}<input data-k="${k}" data-kind="${kind}" value="${def}"></label>`).join("");
}
$("f-go").onclick = () => {
  const p = { name: S.selected, type: $("f-type").value };
  try {
    for (const el of $("f-fields").querySelectorAll("[data-k]")) {
      const k = el.dataset.k, kind = el.dataset.kind;
      p[k] = kind === "int" ? parseInt(el.value, 10) : kind === "num" ? Number(el.value) : kind === "json" ? JSON.parse(el.value) : el.value;
    }
  } catch (e) { return toast(`bad value: ${e.message}`, true); }
  if ($("f-dur").value) p.duration = Number($("f-dur").value);
  api("vehicle.fault", p).then((r) => r && toast(`${S.selected}: ${r.injected}`));
};
$("f-clear").onclick = () => api("vehicle.clear_faults", { name: S.selected }, `${S.selected}: faults cleared`);

// ------------------------------------------------------------------------------ scenery + spawn
async function loadLibrary() {
  try {
    const r = await conn.call("model.available");
    const sp = $("sp-model"), sc = $("scenery-path"); sp.innerHTML = ""; sc.innerHTML = "";
    sp.add(new Option("(none: preset x500, simple visual)", ""));
    for (const m of r.models) {
      sc.add(new Option(m.path, m.path));
      if (m.kind === "urdf") sp.add(new Option(m.path, m.path, false, m.path.includes("x500")));
    }
  } catch (e) { setTimeout(loadLibrary, 1000); }
}
function renderModelList() {
  const l = $("model-list"); l.innerHTML = "";
  for (const m of S.info.models) {
    const r = document.createElement("div"); r.className = "mrow";
    r.innerHTML = `<span>${esc(m.name)} <span class="dim">${fmt(m.pos[0], 0)}, ${fmt(m.pos[1], 0)}</span></span><span class="x" title="Remove">✕</span>`;
    r.querySelector(".x").onclick = () => api("model.remove", { name: m.name }, `removed ${m.name}`);
    l.appendChild(r);
  }
  if (!S.info.models.length) l.innerHTML = `<p class="hint">No scenery.</p>`;
}
$("sc-pick").onclick = () => startPick("Click the map to place the model", false, ([p]) => { $("sc-n").value = fmt(p.n, 1); $("sc-e").value = fmt(p.e, 1); });
$("sc-add").onclick = () => api("model.add", { path: $("scenery-path").value, pos: [Number($("sc-n").value), Number($("sc-e").value), 0], yaw_deg: Number($("sc-yaw").value) }, "model added");
$("sp-pick").onclick = () => startPick("Click the map to place the vehicle", false, ([p]) => { $("sp-n").value = fmt(p.n, 1); $("sp-e").value = fmt(p.e, 1); });
$("sp-go").onclick = () => {
  const p = { pos: [Number($("sp-n").value), Number($("sp-e").value), 0], yaw_deg: Number($("sp-yaw").value) };
  if ($("sp-name").value.trim()) p.name = $("sp-name").value.trim();
  if ($("sp-model").value) p.model = $("sp-model").value; else p.preset = "x500";
  if ($("sp-fsw").value.trim()) p.fsw = $("sp-fsw").value.trim();
  api("vehicle.spawn", p).then(async r => {
    if (!r) return;
    applyInfo(await conn.call("world.info"));
    toast(`Spawned ${r.name}`); select(r.name); $("world-dialog").close(); setCam("follow");
  });
};

// ------------------------------------------------------------------------------ map picking
const ray = new THREE.Raycaster(), groundPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);
function startPick(text, multi, done) {
  cancelPick();
  const reopen = $("world-dialog").open;
  if (reopen) $("world-dialog").close();
  setCam("top");
  S.pick = { multi, done, pts: [], reopen };
  $("pick-text").textContent = text; $("pick-banner").classList.remove("hidden");
  for (const key of ["pick-undo","pick-done"]) { $(key).disabled = true; $(key).classList.toggle("hidden", !multi); }
  renderer.domElement.style.cursor = "crosshair";
}
function cancelPick() {
  if (S.pick?.reopen) $("world-dialog").showModal();
  S.pick = null; $("pick-banner").classList.add("hidden"); renderer.domElement.style.cursor = "";
}
function finishPick() {
  const p = S.pick;
  if (!p?.pts.length) return;
  cancelPick(); p.done(p.pts);
}
function countPicks() {
  const count = S.pick.pts.length;
  $("pick-text").textContent = count ? `${count} waypoint${count===1?"":"s"}` : "Click to add waypoints";
  $("pick-undo").disabled = $("pick-done").disabled = !count;
}
$("pick-undo").onclick = () => { S.pick.pts.pop(); countPicks(); };
$("pick-done").onclick = finishPick;
$("pick-cancel").onclick = cancelPick;
let downAt = null;
renderer.domElement.addEventListener("pointerdown", (e) => { downAt = [e.clientX, e.clientY]; });
renderer.domElement.addEventListener("pointerup", (e) => {
  if (!S.pick || !downAt || Math.hypot(e.clientX - downAt[0], e.clientY - downAt[1]) > 5) return;   // ignore drags
  const r = renderer.domElement.getBoundingClientRect();
  camera.updateMatrixWorld();
  ray.setFromCamera(new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1), camera);
  const hit = new THREE.Vector3();
  if (!ray.ray.intersectPlane(groundPlane, hit)) return;
  const pt = { n: -hit.z, e: hit.x };
  if (S.pick.pts.length >= 64) return toast("Up to 64 waypoints per route",true);
  S.pick.pts.push(pt);
  if (!S.pick.multi) finishPick(); else countPicks();
});
addEventListener("keydown", (e) => {
  if ($("world-dialog").open || e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
  if (e.key === "Escape") { if (S.pick) cancelPick(); else document.body.classList.remove("wide"); }
  else if (e.key === "Enter" && S.pick?.multi) { e.preventDefault(); finishPick(); }
  else if (e.key === " ") { e.preventDefault(); togglePause(); }
});

// ------------------------------------------------------------------------------ transport + camera
function togglePause() { api(S.paused ? "sim.resume" : "sim.pause", {}); }
$("btn-pause").onclick = togglePause;
$("btn-step").onclick = () => api("sim.step", { ticks: Math.round(0.1 * (S.info?.physics_rate || 500)) });
$("speed").onchange = e => api("sim.set_speed", { speed: Number(e.target.value) });
const parked = new THREE.Vector3(.209,.108,.757);
const airborne = new THREE.Vector3(.42,.29,1.43);
let autoFollow = true;
controls.addEventListener("start", () => { autoFollow = false; });
function setCam(mode) {
  if (S.pick && mode !== "top") cancelPick();
  S.cam = mode;
  document.querySelectorAll("#cam-seg button").forEach(b => {
    b.classList.toggle("on", b.dataset.cam === mode);
    b.setAttribute("aria-pressed", b.dataset.cam === mode);
  });
  const v = S.vehicles.get(S.selected);
  const p = v?.group.position || new THREE.Vector3();
  const t = nedToThree(p.x,p.y,p.z);
  camera.up.set(0,1,0);
  controls.enabled = mode !== "fpv";
  controls.enableRotate = mode !== "top";
  controls.enablePan = mode !== "follow";
  camera.fov = mode === "fpv" ? 76 : mode === "follow" ? 48 : 58;
  camera.updateProjectionMatrix();
  if (mode === "follow") {
    autoFollow = true;
    controls.target.copy(t);
    camera.position.copy(t).add(parked);
  } else if (mode === "top") {
    controls.target.set(t.x,0,t.z-10);
    camera.position.set(t.x,Math.max(t.y+45,75),t.z-9.99);
  } else if (mode === "orbit") {
    controls.target.copy(t);
    camera.position.copy(t).add(new THREE.Vector3(-18,20,28));
  }
  controls.update();
}
document.querySelectorAll("#cam-seg button").forEach((b) => b.onclick = () => setCam(b.dataset.cam));
$("mini").onclick = () => setCam("top");
$("expand").onclick = () => document.body.classList.toggle("wide");
$("btn-trails").onclick = () => { S.trails = !S.trails; $("btn-trails").classList.toggle("on", S.trails); };
$("btn-labels").onclick = () => { S.labels = !S.labels; $("btn-labels").classList.toggle("on", S.labels); };
function switchTab(tab) {
  const btn = document.querySelector(`[data-tab="${tab}"]`);
  const scope = btn.closest("#detail, dialog");
  scope.querySelectorAll("[data-tab]").forEach(b => b.classList.toggle("on", b === btn));
  scope.querySelectorAll("[data-pane]").forEach(p => p.classList.toggle("on", p.dataset.pane === tab));
  if (scope.id === "detail") $("right").scrollTop = 0;
}
document.querySelectorAll("[data-tab]").forEach(b => b.onclick = () => switchTab(b.dataset.tab));
$("world-open").onclick = () => { cancelPick(); $("world-dialog").showModal(); };
$("world-close").onclick = () => $("world-dialog").close();
$("empty-spawn").onclick = () => { switchTab("spawn"); $("world-dialog").showModal(); };
const updateMission = missionPanel({S, ned, api, toast, startPick, setCam, switchTab});

// ------------------------------------------------------------------------------ event log
function addLog(e, quiet = false) {
  let kind = e.kind;
  if (/rejected/.test(e.name || "")) kind = "rejected";
  S.log.push({ ...e, kind });
  if (S.log.length > 1000) S.log.shift();
  $("recent").textContent = `${e.vehicle}  /  ${e.name} ${e.detail || ""}`;
  $("log-count").textContent = S.log.length;
  appendLogRow(S.log[S.log.length - 1]);
  if (!quiet && (e.kind === "crash" || e.kind === "fsw_error")) toast(`${e.vehicle}: ${e.kind} ${e.detail || e.name}`, true);
}
function logMatches(e) { const f = $("log-filter").value.toLowerCase(); return !f || `${e.vehicle} ${e.kind} ${e.name} ${e.detail}`.toLowerCase().includes(f); }
function appendLogRow(e) {
  if (!logMatches(e)) return;
  const body = $("log-body"), stick = body.scrollTop + body.clientHeight >= body.scrollHeight - 4;
  const d = document.createElement("div"); d.className = "event-" + e.kind;
  d.innerHTML = `<span class="t">${clock(e.world_t ?? 0)}</span><span class="v">${esc(e.vehicle)}</span><span class="k">${esc(e.kind)}</span><span class="d">${esc(e.name)}${e.detail ? " · " + esc(e.detail) : ""}</span>`;
  body.appendChild(d);
  while (body.children.length > 1000) body.firstChild.remove();
  if (stick) body.scrollTop = body.scrollHeight;
}
$("log-filter").oninput = () => { $("log-body").innerHTML = ""; S.log.forEach(appendLogRow); };
$("log-clear").onclick = () => { S.log = []; $("log-body").innerHTML = ""; $("recent").textContent = ""; $("log-count").textContent = 0; };
$("log-open").onclick = () => { $("log").classList.toggle("open"); $("log-body").scrollTop = $("log-body").scrollHeight; };

// ------------------------------------------------------------------------------ render loop
function resize() {
  const w = Math.max(1,host.clientWidth), h = Math.max(1,host.clientHeight);
  renderer.setSize(w, h, false); labels.setSize(w, h);
  camera.aspect = w / h; camera.updateProjectionMatrix();
}
new ResizeObserver(resize).observe(host);
const followOffset = new THREE.Vector3();
const sunset = new THREE.Vector3(-70, 23, -44);
const daylight = new THREE.Vector3(-62, 50, 20);
function frame() {
  requestAnimationFrame(frame);
  const v = S.vehicles.get(S.selected);
  if (S.cam === "follow" && v) {
    const p = v.group.position, t = nedToThree(p.x, p.y, p.z);
    if (autoFollow) {
      const climb = THREE.MathUtils.smoothstep(-(v.s?.pos[2] ?? 0), .15, 5);
      followOffset.lerpVectors(parked,airborne,climb).multiplyScalar(Math.max(1,1.27/camera.aspect));
    } else {
      followOffset.copy(camera.position).sub(controls.target);
    }
    t.y -= 0.025;
    controls.target.copy(t);
    camera.position.copy(controls.target).add(followOffset);
  }
  for (const vehicle of S.vehicles.values()) vehicle.group.visible = S.cam !== "fpv" || vehicle !== v;
  if (S.cam === "fpv" && v) {
    const p = v.group.position;
    const q = v.group.quaternion;
    const f = new THREE.Vector3(1,0,0).applyQuaternion(q);
    const u = new THREE.Vector3(0,0,-1).applyQuaternion(q);
    camera.position.copy(nedToThree(p.x,p.y,p.z));
    camera.up.copy(nedToThree(u.x,u.y,u.z));
    controls.target.copy(camera.position).add(nedToThree(f.x,f.y,f.z));
    camera.lookAt(controls.target);
  } else controls.update();
  dome?.position.copy(camera.position);
  weather?.(S.state, S.cam === "top");
  // keep the shadow area around what we're looking at
  sun.target.position.copy(controls.target); sun.position.copy(controls.target).add(dome ? sunset : daylight);
  renderer.render(scene, camera); labels.render(scene, camera);
}
resize(); frame();
conn.connect();
const libTimer = setInterval(() => { if (conn.ws?.readyState === 1) { loadLibrary(); clearInterval(libTimer); } }, 200);
window.flightsim = { scene, camera, controls, state: S, api: (op, params) => conn.call(op, params) };   // console / automation handle
