// The outside view. World axes in three.js: x east, y up, z south. The aeroplane stays at the origin; the world moves past it.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { toCreasedNormals } from "three/addons/utils/BufferGeometryUtils.js";

const D2R = Math.PI / 180, FT = 0.3048, mod = (a, b) => ((a % b) + b) % b;
const SUN = new THREE.Vector3(-0.55, 0.62, 0.45).normalize();
const small = matchMedia("(max-width: 820px)");
const renderer = new THREE.WebGLRenderer({ canvas: document.getElementById("world"), antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, small.matches ? 1.75 : 2));
renderer.toneMapping = THREE.NeutralToneMapping; renderer.toneMappingExposure = 0.92;
renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap;
const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(38, 1, 3, 420000);
const orbit = new OrbitControls(camera, renderer.domElement);
orbit.enableDamping = true; orbit.enablePan = false; orbit.minDistance = 22; orbit.maxDistance = 500;

// ---------------------------------------------------------------- sky
// One haze colour is shared by the sky's horizon and the far ground, so the two meet without a line.
const air = { uSun: { value: SUN }, uHigh: { value: 0 }, uHaze: { value: new THREE.Color() } };
const HAZE_LOW = new THREE.Color(0.52, 0.68, 0.86), HAZE_HIGH = new THREE.Color(0.40, 0.58, 0.84);
const sky = new THREE.Mesh(new THREE.SphereGeometry(300000, 48, 32), new THREE.ShaderMaterial({
  side: THREE.BackSide, depthWrite: false, uniforms: air,
  vertexShader: "varying vec3 d; void main(){ d = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }",
  fragmentShader: `varying vec3 d; uniform vec3 uSun, uHaze; uniform float uHigh;
    void main(){ vec3 n = normalize(d); float h = max(n.y, 0.);
      vec3 mid = mix(vec3(.23,.47,.80), vec3(.10,.29,.66), uHigh), top = mix(vec3(.07,.22,.55), vec3(.012,.05,.22), uHigh);
      vec3 c = mix(uHaze, mid, 1. - exp(-h * 7.)); c = mix(c, top, smoothstep(.12, .95, h));
      float s = max(dot(n, uSun), 0.); c += vec3(1., .86, .66) * (pow(s, 6.) * .13 + pow(s, 90.) * .35 + smoothstep(.99955, .9998, s) * 9.);
      gl_FragColor = vec4(c, 1.);
      #include <tonemapping_fragment>
      #include <colorspace_fragment>
    }`,
}));
sky.renderOrder = -2; sky.frustumCulled = false; scene.add(sky);

// ---------------------------------------------------------------- land: fields, woods, roads, a river, all computed, so it never repeats
const land = new THREE.Mesh(new THREE.PlaneGeometry(560000, 560000), new THREE.ShaderMaterial({
  uniforms: { ...air, uAt: { value: new THREE.Vector2() }, uCam: { value: new THREE.Vector3() } },
  vertexShader: "varying vec3 w; void main(){ vec4 p = modelMatrix * vec4(position, 1.); w = p.xyz; gl_Position = projectionMatrix * viewMatrix * p; }",
  fragmentShader: `precision highp float; varying vec3 w; uniform vec2 uAt; uniform vec3 uCam, uSun, uHaze; uniform float uHigh;
    float hash(vec2 p){ p = fract(p * vec2(.1031, .1030)); p += dot(p, p.yx + 33.33); return fract((p.x + p.y) * p.x); }
    float noise(vec2 p){ vec2 i = floor(p), f = fract(p); f = f*f*(3.-2.*f); return mix(mix(hash(i), hash(i+vec2(1,0)), f.x), mix(hash(i+vec2(0,1)), hash(i+vec2(1,1)), f.x), f.y); }
    float fbm(vec2 p){ float a = .5, s = 0.; for (int i = 0; i < 4; i++) { s += a * noise(p); p = mat2(1.6,1.2,-1.2,1.6) * p; a *= .5; } return s; }
    vec3 crop(float r){ return r < .2 ? vec3(.20,.27,.09) : r < .42 ? vec3(.29,.35,.13) : r < .6 ? vec3(.47,.42,.20) : r < .75 ? vec3(.16,.23,.08) : r < .9 ? vec3(.37,.37,.17) : vec3(.36,.27,.17); }
    void main(){
      vec2 p = w.xz + uAt; float dist = length(w - uCam), px = max(length(dFdx(p)), length(dFdy(p)));
      // districts: each has its own field direction and size
      vec2 g = p / 5200., gi = floor(g); float best = 9.; vec2 id = gi;
      for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) { vec2 c = gi + vec2(x, y); vec2 o = c + vec2(hash(c), hash(c + 71.)); float d = distance(g + .05 * vec2(fbm(p / 900.), fbm(p / 900. + 9.)), o); if (d < best) { best = d; id = c; } }
      float an = hash(id + 5.) * 3.14159, sz = mix(300., 620., hash(id + 9.)); vec2 q = mat2(cos(an), sin(an), -sin(an), cos(an)) * p / sz;
      vec2 cell = floor(q); q.y += step(.5, hash(vec2(cell.x, 3.) + id)) * .5; cell = floor(q); vec2 f = fract(q); float split = step(.55, hash(cell + id * 3.1)); f.x = mix(f.x, fract(f.x * 2.), split); cell.x = mix(cell.x, floor(q.x * 2.) + .37, split);
      float r = hash(cell + id * 7.7); vec3 field = crop(r) * (.85 + .3 * hash(cell + 2.));
      float rows = sin((r < .5 ? q.x : q.y) * sz * .5); field *= 1. + .07 * rows * smoothstep(3., .5, px);
      vec2 e = min(f, 1. - f) * vec2(sz / (1. + split), sz); float edge = min(e.x, e.y); field = mix(field, vec3(.10,.16,.06), smoothstep(9. + px, 3., edge) * .75 * smoothstep(60., 10., px));
      vec3 avg = mix(vec3(.28,.32,.13), vec3(.36,.35,.17), noise(p / 7000.)); field = mix(field, avg, smoothstep(90., 420., px));
      // woods follow the hills, with a shaded side
      float hill = fbm(p / 5200.), wood = smoothstep(.53, .56, hill + .05 * (noise(p / 160.) - .5));
      float grain = mix(noise(p / 14.), .5, smoothstep(5., 22., px)); vec3 trees = vec3(.055,.105,.045) * (.75 + .6 * grain); vec3 c = mix(field, trees, wood);
      float relief = (fbm((p + vec2(-150., 120.)) / 2600.) - fbm(p / 2600.)); c *= 1. + clamp(relief * 2.6, -.28, .28);
      // roads and a river
      float road = abs(fbm(p / 11000. + 20.) - .47) * 11000. * .62; c = mix(c, vec3(.52,.49,.43), smoothstep(9. + px, 4., road) * (1. - .6 * wood) * smoothstep(70., 12., px));
      float river = abs(fbm(p / 21000. + 40.) - .5) * 21000. * .55, wet = smoothstep(120. + px, 95., river); vec3 v = normalize(uCam - w), hv = normalize(v + uSun);
      c = mix(c, mix(vec3(.05,.12,.17), uHaze * .8, pow(1. - v.y, 4.)) + vec3(1.,.9,.7) * pow(max(hv.y, 0.), 400.) * 1.5, wet); c = mix(c, vec3(.42,.38,.27), smoothstep(150. + px, 125., river) * (1. - wet) * .8);
      // cloud shadows, then haze
      c *= 1. - .35 * smoothstep(.56, .68, fbm(p / 3800. + 80.)) ; c *= vec3(1.18, 1.1, .98);
      float k = 1. - exp(-pow(dist / mix(46000., 95000., uHigh), 1.35)); c = mix(c, uHaze, clamp(k, 0., 1.));
      gl_FragColor = vec4(c, 1.);
      #include <tonemapping_fragment>
      #include <colorspace_fragment>
    }`,
}));
land.rotation.x = -Math.PI / 2; scene.add(land);

// ---------------------------------------------------------------- clouds
function cumulus(seed) {
  const c = document.createElement("canvas"); c.width = 512; c.height = 256; const g = c.getContext("2d"); let s = seed; const rnd = () => (s = (s * 16807) % 2147483647) / 2147483647;
  const blobs = []; for (let i = 0; i < 90; i++) { const x = (rnd() + rnd() + rnd()) / 3, top = Math.sin(Math.PI * x) ** 1.6; blobs.push([60 + x * 392, 196 - rnd() * 130 * top, 16 + 34 * top * (0.5 + rnd() * 0.5)]); }
  blobs.sort((a, b) => b[1] - a[1]);
  for (const [x, y, r] of blobs) { const lit = Math.min(1, Math.max(0, (205 - y) / 110)), v = Math.round(178 + 77 * lit), q = g.createRadialGradient(x - r * 0.25, y - r * 0.3, r * 0.1, x, y, r); q.addColorStop(0, `rgba(${v},${v + 1},${Math.min(255, v + 7)},.62)`); q.addColorStop(0.6, `rgba(${v - 8},${v - 5},${Math.min(255, v + 4)},.3)`); q.addColorStop(1, `rgba(${v},${v},${v},0)`); g.fillStyle = q; g.beginPath(); g.arc(x, y, r, 0, 7); g.fill(); }
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; return t;
}
const BOX = 44000, clouds = [], cloudTex = [11, 23, 47, 91].map(cumulus);
for (let i = 0; i < 110; i++) {
  const m = new THREE.SpriteMaterial({ map: cloudTex[i % 4], depthWrite: false, transparent: true }), s = new THREE.Sprite(m), k = 900 + Math.random() * 2300; s.scale.set(k * (i % 2 ? 1 : -1), k / 2, 1); scene.add(s);
  const group = Math.floor(i / 3) * 1.7; clouds.push({ s, n: mod(Math.sin(group * 12.9) * 43758.5 + Math.random() * 2600, BOX), e: mod(Math.sin(group * 78.2) * 24634.6 + Math.random() * 2600, BOX), h: 1750 + Math.random() * 260 + k * 0.12 });
}

// ---------------------------------------------------------------- light
const sun = new THREE.DirectionalLight(0xfff0d8, 3.4); sun.position.copy(SUN).multiplyScalar(90); sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048); Object.assign(sun.shadow.camera, { left: -32, right: 32, top: 32, bottom: -32, near: 20, far: 170 }); sun.shadow.bias = -0.0006; sun.shadow.normalBias = 0.06; scene.add(sun);
scene.add(new THREE.HemisphereLight(0xcfe2ff, 0x59613c, 0.55));
{ // reflections: the sky above, land below
  const env = new THREE.Scene(), half = (top, col) => { const m = new THREE.Mesh(new THREE.SphereGeometry(50, 24, 12, 0, 7, top ? 0 : Math.PI / 2, Math.PI / 2), new THREE.MeshBasicMaterial({ color: col, side: THREE.BackSide })); env.add(m); };
  half(true, new THREE.Color(0.38, 0.58, 0.9)); half(false, new THREE.Color(0.2, 0.22, 0.13)); const band = new THREE.Mesh(new THREE.CylinderGeometry(48, 48, 9, 32, 1, true), new THREE.MeshBasicMaterial({ color: new THREE.Color(0.85, 0.93, 1), side: THREE.BackSide })); band.position.y = 4; env.add(band);
  scene.environment = new THREE.PMREMGenerator(renderer).fromScene(env, 0.03).texture; scene.environmentIntensity = 0.75;
}

// ---------------------------------------------------------------- the aeroplane
const ned = new THREE.Group(); ned.matrixAutoUpdate = false;
ned.matrix.makeBasis(new THREE.Vector3(0, 0, -1), new THREE.Vector3(1, 0, 0), new THREE.Vector3(0, -1, 0));
const plane = new THREE.Group(), part = {}; ned.add(plane); scene.add(ned);

// Paint: the model comes plain white. White surfaces get a grey belly, a blue line and a blue tail, by position on the body.
function paint(m) {
  m.onBeforeCompile = (s) => {
    s.vertexShader = s.vertexShader.replace("#include <common>", "#include <common>\nattribute vec4 body; varying vec4 vBody;").replace("#include <begin_vertex>", "#include <begin_vertex>\nvBody = body;");
    s.fragmentShader = s.fragmentShader.replace("#include <common>", "#include <common>\nvarying vec4 vBody;").replace("#include <color_fragment>", `#include <color_fragment>
      if (vBody.w > .5) { vec3 b = vBody.xyz, blue = vec3(.012,.055,.20), light = vec3(.10,.32,.62); float aa = .015;
        if (abs(b.y) < 3.) { diffuseColor.rgb = mix(diffuseColor.rgb, vec3(.42,.45,.49), smoothstep(.95 - aa, .95 + aa, b.z)); diffuseColor.rgb = mix(diffuseColor.rgb, blue, smoothstep(.62 - aa, .62 + aa, b.z) * (1. - smoothstep(.95 - aa, .95 + aa, b.z)));
          float up = -b.z - 2.75 - .28 * max(b.x + 19., 0.); if (b.x < -9.) { float t = smoothstep(-aa, aa, up); float stripe = smoothstep(-aa, aa, .5 - abs(b.x + 21.6 - .62 * (b.z + 5.6) * -1.)) ; diffuseColor.rgb = mix(diffuseColor.rgb, mix(blue, light, stripe), t); } } }`);
  };
  return m;
}
export async function loadPlane() {
  const r = await fetch(`/mesh.bin${location.search}`);
  if (!r.ok) {                                             // no converted model on this computer: a simple stand-in
    const m = new THREE.MeshStandardMaterial({ color: 0xeceef0, roughness: 0.4 });
    for (const [x, y, z, px, pz] of [[48, 5, 5, 0, 0], [7, 47, 0.6, 0, 1], [4, 18, 0.4, -21, -1], [6, 0.5, 8, -20, -6]]) { const b = new THREE.Mesh(new THREE.BoxGeometry(x, y, z), m); b.position.set(px, 0, pz); plane.add(b); }
    return;
  }
  const buf = await r.arrayBuffer(), hl = new DataView(buf).getUint32(0, true), { parts } = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, hl)));
  const mat = paint(new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.36, metalness: 0.08, side: THREE.DoubleSide })), c = new THREE.Color();
  let o = 4 + hl;
  for (const g of parts) {
    const v = new Float32Array(buf, o, 3 * g.nv), f = new Uint32Array(buf, o + 12 * g.nv, 3 * g.nf), rgb = new Uint8Array(buf, o + 12 * (g.nv + g.nf), 3 * g.nf);
    o += 12 * (g.nv + g.nf) + Math.ceil(3 * g.nf / 4) * 4;
    const pv = g.pivot || [0, 0, 0], pos = new Float32Array(9 * g.nf), col = new Float32Array(9 * g.nf), body = new Float32Array(12 * g.nf);
    for (let i = 0; i < 3 * g.nf; i++) { for (let k = 0; k < 3; k++) { body[4 * i + k] = v[3 * f[i] + k]; pos[3 * i + k] = v[3 * f[i] + k] - pv[k]; } const t = 3 * Math.floor(i / 3); body[4 * i + 3] = (rgb[t] > 230 && rgb[t + 2] > 230) || g.name === "rudder" ? 1 : 0; }
    for (let i = 0; i < g.nf; i++) { c.setRGB(rgb[3 * i] / 255, rgb[3 * i + 1] / 255, rgb[3 * i + 2] / 255, THREE.SRGBColorSpace); for (let k = 0; k < 3; k++) c.toArray(col, 9 * i + 3 * k); }
    let geo = new THREE.BufferGeometry(); geo.setAttribute("position", new THREE.BufferAttribute(pos, 3)); geo = toCreasedNormals(geo, 32 * D2R);
    geo.setAttribute("color", new THREE.BufferAttribute(col, 3)); geo.setAttribute("body", new THREE.BufferAttribute(body, 4));
    const m = new THREE.Mesh(geo, mat); m.castShadow = m.receiveShadow = true; m.position.fromArray(pv); m.axis = g.axis && new THREE.Vector3(...g.axis);
    plane.add(m); if (g.name !== "body") part[g.name] = m;
  }
  for (const s of ["L", "R"]) { const e = part[`elevator_${s}`], st = part[`stabilizer_${s}`]; e.position.sub(st.position); st.add(e); }   // elevators ride on the stabilizer
}

// wing-tip and beacon lights
const dot = (() => { const c = document.createElement("canvas"); c.width = c.height = 64; const g = c.getContext("2d"), r = g.createRadialGradient(32, 32, 0, 32, 32, 32); r.addColorStop(0, "#fff"); r.addColorStop(0.15, "rgba(255,255,255,.7)"); r.addColorStop(1, "rgba(255,255,255,0)"); g.fillStyle = r; g.fillRect(0, 0, 64, 64); return new THREE.CanvasTexture(c); })();
const lights = [[-7.4, -21.6, -1.9, 0xff3020, 1], [-7.4, 21.6, -1.9, 0x30ff70, 1], [-7.8, -21.7, -1.9, 0xffffff, 0], [-7.8, 21.7, -1.9, 0xffffff, 0], [2, 0, 2.2, 0xff2818, 2]].map(([x, y, z, color, kind]) => { const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: dot, color, blending: THREE.AdditiveBlending, depthWrite: false, toneMapped: false })); s.position.set(x, y, z); s.kind = kind; plane.add(s); return s; });

// condensation trails, in cold air only
const trailMats = [0, 1].map(() => new THREE.ShaderMaterial({ transparent: true, depthWrite: false, side: THREE.DoubleSide, uniforms: { k: { value: 0 } },
  vertexShader: "varying vec2 u; void main(){ u = uv; vec3 p = position; float t = 1. - uv.x; p.y *= .5 + t * 7.; gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.); }",
  fragmentShader: "varying vec2 u; uniform float k; void main(){ float t = 1. - u.x, e = 1. - pow(abs(u.y * 2. - 1.), 2.); gl_FragColor = vec4(vec3(.96,.98,1.), k * e * smoothstep(.0, .03, t) * pow(1. - t, 1.4) * .75); }" }));
for (const [i, y] of [-6.6, 6.6].entries()) for (const tilt of [0, Math.PI / 2]) { const t = new THREE.Mesh(new THREE.PlaneGeometry(1500, 1.6, 40, 1), trailMats[i]); t.position.set(-752, y, 1.8); t.rotation.x = tilt; t.frustumCulled = false; plane.add(t); }

const turn = (n, deg) => { const m = part[n]; if (m) m.quaternion.setFromAxisAngle(m.axis, deg * D2R); }, fan = [0, 0];
function pose(s, dt) {
  turn("aileron_L", s.aileron_deg); turn("aileron_R", -s.aileron_deg);
  for (const x of ["L", "R"]) { turn(`elevator_${x}`, -s.elevator_deg); turn(`stabilizer_${x}`, s.stab_deg); turn(`flap_inner_${x}`, s.flaps_deg); turn(`flap_outer_${x}`, s.flaps_deg); }
  turn("rudder", s.rudder_deg);
  ["L", "R"].forEach((x, i) => { fan[i] = (fan[i] + dt * 25 * s.n1[i]) % (2 * Math.PI); turn(`fan_${x}`, fan[i] / D2R); });
}

// ---------------------------------------------------------------- camera
const VIEWS = { chase: [-47, 8.5, 58], wing: [-62, 6, -4], tail: [-3, 10, 76], front: [36, 1, -54] };       // for a heading of north
let heading = null;
export function view(name) {
  const [x, y, z] = VIEWS[name], far = innerWidth < innerHeight ? 1.3 : Math.max(1, 1.6 * innerHeight / innerWidth); camera.position.set(x * far, y * far, z * far).applyAxisAngle(camera.up, -(heading || 0) * D2R); orbit.update();
}
export function resize() {
  const w = innerWidth, h = innerHeight, phone = small.matches; renderer.setSize(w, h, false); camera.aspect = w / h; camera.fov = phone ? 52 : 38;
  // keep the aeroplane in the clear part of the screen, above the displays
  camera.setViewOffset(w, h, 0, Math.round(h * (phone ? 0.29 : 0.04)), w, h); camera.updateProjectionMatrix();
}
addEventListener("resize", resize); resize(); view("chase");

const q = new THREE.Quaternion();
export function draw(S, at, now, dt) {
  const ago = S.crashed ? 0 : Math.min((now - at) / 1000, 0.4) * S.warp, v = S.groundspeed_kt * 0.514444, tr = S.track_deg * D2R;
  const n = S.north_m + v * Math.cos(tr) * ago, e = S.east_m + v * Math.sin(tr) * ago, h = Math.max((S.alt_ft + S.vs_fpm / 60 * ago) * FT, 3);
  q.set(S.q[1], S.q[2], S.q[3], S.q[0]); plane.quaternion.slerp(q, 1 - Math.exp(-dt * 10)); pose(S, S.warp ? dt : 0);
  const high = THREE.MathUtils.smoothstep(h, 2500, 11500); air.uHigh.value = high; air.uHaze.value.lerpColors(HAZE_LOW, HAZE_HIGH, high); land.material.uniforms.uHigh = air.uHigh;
  land.position.y = -h; land.material.uniforms.uAt.value.set(e, -n); land.material.uniforms.uCam.value.copy(camera.position);
  trailMats.forEach((m, i) => { m.uniforms.k.value = THREE.MathUtils.smoothstep(h, 8200, 9400) * Math.min(1, S.n1[i] * 2); });
  for (const c of clouds) {
    const x = mod(c.e - e, BOX) - BOX / 2, z = -(mod(c.n - n, BOX) - BOX / 2); c.s.position.set(x, c.h - h, z); const d = Math.hypot(x, z, c.h - h);
    c.s.material.opacity = THREE.MathUtils.smoothstep(d, 500, 2200) * (1 - THREE.MathUtils.smoothstep(Math.hypot(x, z), BOX * 0.36, BOX * 0.5)) * 0.95;      // fade in at the edge, and out before the aeroplane
  }
  const t = now / 1000; for (const l of lights) { const on = l.kind === 1 ? 0.55 : l.kind === 0 ? (t % 1.1 < 0.06 ? 1.6 : 0) : (t % 1.3 < 0.12 ? 1.5 : 0); l.scale.setScalar(on * 1.6 + 0.001); }
  if (heading === null) { heading = 0; }
  const d = (((S.heading_deg - heading) + 540) % 360 - 180) * (1 - Math.exp(-dt * 2)); heading = mod(heading + d, 360); camera.position.applyAxisAngle(camera.up, -d * D2R);
  orbit.update(); sky.position.copy(camera.position); renderer.render(scene, camera);
}
