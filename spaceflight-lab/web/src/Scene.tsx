import { useEffect, useRef } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { DRACOLoader } from "three/examples/jsm/loaders/DRACOLoader.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { OBJECT_COLOR, SHORT } from "./look";
import { clock, current } from "./mission";
import { heading, locate, periodMs, position, sunDirection, turn, type Tracks, type Vec } from "./orbit";

// One unit is 1000 km. The physics has z to the north; three.js has y up.
const UNIT = 1 / 1000;
const place = (p: Vec, out = new THREE.Vector3()) => out.set(p[0] * UNIT, p[2] * UNIT, -p[1] * UNIT);

/** The WGS 84 ellipsoid with the map's latitudes in the right places (a plain ball would be up to 21 km off). */
function earthShape() {
  const g = new THREE.SphereGeometry(1, 256, 128);
  const pos = g.attributes.position!, uv = g.attributes.uv!, normal = g.attributes.normal!;
  const a = 6.378137, e2 = 0.00669437999014;
  for (let i = 0; i < pos.count; i++) {
    const lat = (uv.getY(i) - 0.5) * Math.PI, lon = (uv.getX(i) - 0.5) * 2 * Math.PI;
    const n = a / Math.sqrt(1 - e2 * Math.sin(lat) ** 2), c = Math.cos(lat);
    pos.setXYZ(i, n * c * Math.cos(lon), n * (1 - e2) * Math.sin(lat), -n * c * Math.sin(lon));
    normal.setXYZ(i, c * Math.cos(lon), Math.sin(lat), -c * Math.sin(lon));
  }
  return g;
}

const earthMaterial = (day: THREE.Texture, night: THREE.Texture) =>
  new THREE.ShaderMaterial({
    uniforms: { day: { value: day }, night: { value: night }, sun: { value: new THREE.Vector3(1, 0, 0) } },
    vertexShader: `#include <common>
      #include <logdepthbuf_pars_vertex>
      varying vec2 vUv; varying vec3 vN; varying vec3 vP;
      void main() { vUv = uv; vN = normalize(mat3(modelMatrix) * normal); vec4 w = modelMatrix * vec4(position, 1.0); vP = w.xyz;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        #include <logdepthbuf_vertex>
      }`,
    fragmentShader: `#include <common>
      #include <logdepthbuf_pars_fragment>
      uniform sampler2D day, night; uniform vec3 sun; varying vec2 vUv; varying vec3 vN; varying vec3 vP;
      void main() {
        #include <logdepthbuf_fragment>
        vec3 n = normalize(vN); float light = dot(n, sun);
        float lit = smoothstep(-0.10, 0.12, light);                       // twilight: the Sun up to 6 degrees below the horizon
        vec3 d = texture2D(day, vUv).rgb * (0.12 + 1.15 * max(light, 0.0));
        vec3 c = mix(texture2D(night, vUv).rgb * 0.9 + texture2D(day, vUv).rgb * 0.015, d, lit);
        float rim = pow(1.0 - max(dot(n, normalize(cameraPosition - vP)), 0.0), 3.0);
        c += vec3(0.25, 0.5, 1.0) * rim * 0.55 * lit;
        gl_FragColor = vec4(c, 1.0);
        #include <colorspace_fragment>
      }`,
  });

/** LabSat-1: a box and two panels, drawn to the numbers of the simulation. The third axis points at the Sun. */
function labsat() {
  const g = new THREE.Group();
  const body = new THREE.Mesh(new THREE.BoxGeometry(0.7, 0.9, 0.7), new THREE.MeshStandardMaterial({ color: "#c9b27a", metalness: 0.3, roughness: 0.6 }));
  const panel = new THREE.MeshStandardMaterial({ color: "#23407a", metalness: 0.2, roughness: 0.4, side: THREE.DoubleSide });
  g.add(body);
  for (const side of [-1, 1]) {
    const wing = new THREE.Mesh(new THREE.BoxGeometry(1.43, 0.7, 0.02), panel);
    wing.position.x = side * 1.2;
    g.add(wing);
  }
  return g;
}

interface Craft {
  marker: THREE.Sprite;
  line: THREE.Line;
  model: THREE.Object3D | null;
  size: number; // metres, the largest side
}

export function Scene({ target, onPick }: { target: string; onPick: (id: string) => void }) {
  const host = useRef<HTMLDivElement>(null);
  const wanted = useRef(target);
  wanted.current = target;
  const pick = useRef(onPick);
  pick.current = onPick;

  useEffect(() => {
    const box = host.current!;
    const renderer = new THREE.WebGLRenderer({ antialias: true, logarithmicDepthBuffer: true });
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    box.append(renderer.domElement);
    const scene = new THREE.Scene();
    scene.background = new THREE.Color("#07090d");
    const camera = new THREE.PerspectiveCamera(40, 1, 1e-6, 2000);
    camera.position.set(9, 9, 16);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.enablePan = false;

    // The whole world is moved so that what the camera looks at lies at the origin, where numbers are finest: a satellite of 3 m, 7000 km out.
    const world = new THREE.Group();
    scene.add(world);
    const textures = new THREE.TextureLoader();
    const map = (name: string) => {
      const t = textures.load(`/img/${name}.jpg`);
      t.colorSpace = THREE.SRGBColorSpace;
      t.anisotropy = 8;
      return t;
    };
    const material = earthMaterial(map("earth_day"), map("earth_night"));
    const earth = new THREE.Mesh(earthShape(), material);
    world.add(earth);
    const sunLight = new THREE.DirectionalLight("#fff", 3.2);
    scene.add(sunLight, sunLight.target, new THREE.AmbientLight("#a9bff0", 0.9));

    const dot = document.createElement("canvas");
    dot.width = dot.height = 64;
    const ink = dot.getContext("2d")!;
    ink.arc(32, 32, 22, 0, 7);
    ink.fillStyle = "#fff";
    ink.fill();
    ink.lineWidth = 6;
    ink.strokeStyle = "#07090d";
    ink.stroke();
    const dotMap = new THREE.CanvasTexture(dot);

    const crafts = new Map<string, Craft>();
    const labels = new Map<string, HTMLButtonElement>();
    const draco = new DRACOLoader();
    const loader = new GLTFLoader().setDRACOLoader(draco);
    let alive = true;
    const load = (id: string, file: string, metres: number, fix: THREE.Matrix4) =>
      loader.load(`/models/${file}.glb`, (gltf) => {
        const c = crafts.get(id);
        if (!alive || !c) return;
        const m = gltf.scene;
        // NASA's file of the station has seven loose rings floating 200 m away from it.
        const loose: THREE.Object3D[] = [];
        m.traverse((o) => /^(bendedtru|pCylinder)/.test(o.name) && loose.push(o));
        loose.forEach((o) => o.removeFromParent());
        const size = new THREE.Box3().setFromObject(m);
        const long = Math.max(...size.getSize(new THREE.Vector3()).toArray());
        const holder = new THREE.Group(), turned = new THREE.Group();
        m.position.sub(size.getCenter(new THREE.Vector3()));
        turned.add(m);
        turned.quaternion.setFromRotationMatrix(fix);
        turned.scale.setScalar(metres / long);
        holder.add(turned);
        holder.scale.setScalar(1e-6);
        world.add(holder);
        c.model = holder;
      }, undefined, (e) => console.warn(`${file}: no model`, e));

    function add(id: string, name: string) {
      const color = OBJECT_COLOR[id] ?? "#ddd";
      const marker = new THREE.Sprite(new THREE.SpriteMaterial({ map: dotMap, color, sizeAttenuation: false, depthTest: true }));
      marker.scale.setScalar(0.022);
      const line = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.75 }));
      line.frustumCulled = false;
      world.add(marker, line);
      const c: Craft = { marker, line, model: null, size: { "25544": 109, "20580": 13.2, labsat: 3.9 }[id] ?? 40 };
      crafts.set(id, c);
      const b = document.createElement("button");
      b.className = "tag";
      b.textContent = SHORT[id] ?? name;
      b.style.setProperty("--c", color);
      b.onclick = () => pick.current(id);
      box.append(b);
      labels.set(id, b);
      if (id === "25544") load(id, "iss", 109, new THREE.Matrix4().makeBasis(new THREE.Vector3(0, 1, 0), new THREE.Vector3(0, 0, -1), new THREE.Vector3(-1, 0, 0))); // modules along the flight, truss across it
      if (id === "20580") load(id, "hubble", 13.2, new THREE.Matrix4());
      if (id === "labsat") {
        c.model = labsat();
        c.model.scale.setScalar(1e-6);
        world.add(c.model);
      }
    }

    let drawn: Tracks | null = null;
    function drawOrbits(t: Tracks) {
      for (const o of t.objects) {
        if (!crafts.has(o.id)) add(o.id, o.name);
        const points: THREE.Vector3[] = [], end = periodMs(o);
        for (let ms = 0; ms <= end; ms += 15000) {
          const p = position(t, o, t.start_ms + ms);
          if (p) points.push(place(p));
        }
        const line = crafts.get(o.id)!.line;
        line.geometry.dispose();
        line.geometry = new THREE.BufferGeometry().setFromPoints(points);
      }
      drawn = t;
    }

    const resize = () => {
      const { clientWidth: w, clientHeight: h } = box;
      renderer.setSize(w, h);
      camera.aspect = w / Math.max(h, 1);
      camera.updateProjectionMatrix();
    };
    const watch = new ResizeObserver(resize);
    watch.observe(box);

    let following = "";
    const focus = new THREE.Vector3(), up = new THREE.Vector3(), along = new THREE.Vector3(), side = new THREE.Vector3(), v = new THREE.Vector3();
    const basis = new THREE.Matrix4();
    const last = new THREE.Quaternion(), now = new THREE.Quaternion();
    function frame() {
      const t = current().tracks;
      if (t) {
        if (t !== drawn) drawOrbits(t);
        const end = t.start_ms + (t.gmst.length - 1) * t.step_s * 1000;
        const ms = Math.min(Math.max(clock.read(performance.now()), t.start_ms), end);
        const sun = place(sunDirection(t, ms), new THREE.Vector3()).normalize();
        material.uniforms.sun!.value.copy(sun);
        earth.rotation.y = turn(t, ms);
        const id = wanted.current;
        const chosen = t.objects.find((o) => o.id === id);
        const p = chosen && position(t, chosen, ms);
        if (p) place(p, focus);
        else focus.set(0, 0, 0);
        world.position.copy(focus).negate();
        for (const o of t.objects) {
          const c = crafts.get(o.id)!, q = position(t, o, ms);
          c.marker.visible = !!q && o.id !== (p ? id : "");
          // Close by, the straight pieces of the drawn orbit would pass beside the satellite.
          c.line.visible = !(p && o.id === id && camera.position.length() < 0.2);
          if (!q) continue;
          place(q, c.marker.position);
          if (c.model) {
            c.model.visible = o.id === id;
            c.model.position.copy(c.marker.position);
            up.copy(c.marker.position).normalize();
            place(heading(t, o, ms)!, along).normalize();
            side.crossVectors(along, up).normalize();
            along.crossVectors(up, side);
            if (o.id === "labsat") {
              // Wings along the third axis' normal, panel faces to the Sun.
              v.crossVectors(up, sun).normalize();
              basis.makeBasis(v, side.crossVectors(sun, v).normalize(), sun);
            } else basis.makeBasis(side, up, along.clone().negate());
            c.model.quaternion.setFromRotationMatrix(basis);
          }
        }
        if (p) {
          // The camera keeps its place relative to the satellite's own up and forward.
          const o = crafts.get(id)!;
          up.copy(focus).normalize();
          place(heading(t, chosen, ms)!, along).normalize();
          side.crossVectors(along, up).normalize();
          basis.makeBasis(side, up, side.clone().cross(up));
          now.setFromRotationMatrix(basis);
          const reach = o.size * 1e-6;
          const at = locate(t, ms)!;
          sunLight.intensity = 3.2 * (chosen.sunlight[at[0]]! * (1 - at[1]) + chosen.sunlight[at[0] + 1]! * at[1]);
          if (following !== id) {
            // Start on the sunny side, a little above.
            v.copy(sun).addScaledVector(up, -sun.dot(up)).normalize();
            camera.position.copy(v).addScaledVector(v.cross(up), 0.8).addScaledVector(up, 0.75).multiplyScalar(reach * 1.25);
          }
          else camera.position.applyQuaternion(last.invert().premultiply(now));
          last.copy(now);
          camera.up.copy(up);
          controls.minDistance = reach * 0.6;
          controls.maxDistance = 30;
        } else {
          if (following) camera.position.set(9, 9, 16);
          camera.up.set(0, 1, 0);
          controls.minDistance = 7;
          controls.maxDistance = 120;
        }
        following = p ? id : "";
        sunLight.position.copy(sun).multiplyScalar(50);
      }
      controls.update();
      renderer.render(scene, camera);
      for (const [id, b] of labels) {
        const c = crafts.get(id)!;
        c.marker.getWorldPosition(v);
        const away = v.distanceTo(camera.position);
        // Hidden when the Earth is in front.
        const ray = v.clone().sub(camera.position).normalize(), centre = world.position.clone().sub(camera.position);
        const near = centre.dot(ray), miss = Math.sqrt(Math.max(0, centre.lengthSq() - near * near));
        const behind = near > 0 && miss < 6.35 && away > near;
        v.project(camera);
        const show = c.marker.visible && !behind && v.z < 1 && Math.abs(v.x) < 1 && Math.abs(v.y) < 1;
        b.style.display = show ? "" : "none";
        if (show) b.style.transform = `translate(${((v.x + 1) / 2) * box.clientWidth + 12}px, ${((1 - v.y) / 2) * box.clientHeight - 11}px)`;
      }
    }
    renderer.setAnimationLoop(frame);
    return () => {
      alive = false;
      renderer.setAnimationLoop(null);
      watch.disconnect();
      controls.dispose();
      draco.dispose();
      renderer.dispose();
      box.replaceChildren();
    };
  }, []);

  return <div className="scene" ref={host} role="img" aria-label="Three-dimensional view of the Earth and the satellites in orbit" />;
}
