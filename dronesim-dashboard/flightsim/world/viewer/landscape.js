// Offline scenery in Three.js coordinates (east, up, south). The flight area is flat.
// Distant terrain and airport details are visual landmarks, outside the physics model.
import * as T from "three";
import { lamps, lightPool } from "./lighting.js";

export const hangars = [-78, -20, 28, 51].map(east => [east, 83]);
export const tower = [9, 71];
const tau = Math.PI * 2;
function randomStream(seed) {
  return () => ((seed = Math.imul(1664525, seed) + 1013904223 >>> 0) / 4294967296);
}
const random = randomStream(8426);
const noise = Float32Array.from({ length: 65536 }, random);
function heightNoise(x, y) {
  const i = Math.floor(x), j = Math.floor(y);
  const sample = (a, b) => noise[(a & 255) + ((b & 255) << 8)];
  const dx = x - i, dy = y - j;
  return (sample(i, j) * (1 - dx) + sample(i + 1, j) * dx) * (1 - dy)
       + (sample(i, j + 1) * (1 - dx) + sample(i + 1, j + 1) * dx) * dy;
}

function texture(width, height, draw) {
  const c = document.createElement("canvas");
  c.width = width; c.height = height;
  draw(c.getContext("2d"), width, height);
  const map = new T.CanvasTexture(c);
  map.colorSpace = T.SRGBColorSpace;
  map.wrapS = map.wrapT = T.RepeatWrapping;
  map.anisotropy = 8;
  return map;
}

function sky() {
  // Two hemispheres meet at the ends of the panorama. Keep the horizon fixed at
  // eye level and fade into a single overcast colour at the zenith.
  const map = new T.TextureLoader().load(new URL("./alpine-dusk.webp", import.meta.url).href);
  map.colorSpace = T.SRGBColorSpace;
  map.wrapS = T.MirroredRepeatWrapping;
  const shell = new T.SphereGeometry(3000, 128, 64);
  const uv = shell.attributes.uv;
  const colors = [];
  for (let i = 0; i < uv.count; i++) {
    const elevation = (uv.getY(i) - 0.5) * Math.PI;
    const v = 0.10 + elevation / 0.88;
    uv.setXY(i, uv.getX(i) * 2 + 0.074, v);
    const fade = 1 - T.MathUtils.smoothstep(v, 0.77, 1.22);
    colors.push(fade, fade, fade);
  }
  shell.setAttribute("color", new T.Float32BufferAttribute(colors, 3));
  const dome = new T.Mesh(shell, new T.MeshBasicMaterial({
    map, vertexColors:true, side:T.BackSide, fog:false, toneMapped:false, depthWrite:false
  }));
  dome.renderOrder = -5;
  return dome;
}

function ridges() {
  const positions = [], colors = [], indices = [];
  const count = 256, rows = 60;
  for (let j = 0; j <= rows; j++) {
    const r = 145 + j * 18;
    for (let i = 0; i <= count; i++) {
      const a = i * tau / count;
      const x = Math.cos(a) * r, z = Math.sin(a) * r;
      const ramp = T.MathUtils.smoothstep(r, 155, 690);
      let h = 0;
      for (let k = 1; k <= 32; k *= 2) {
        const n = heightNoise(x * k / 255, z * k / 255);
        h += (1 - 2 * Math.abs(n - 0.5)) / k;
      }
      h = Math.max(0, h - 0.52) * (8 + 19 * ramp) + ramp * 8;
      positions.push(x, h * T.MathUtils.smoothstep(j, 0, 7) - 0.15, z);
      const c = new T.Color(0x141b23).lerp(new T.Color(0x35414d), T.MathUtils.smoothstep(h, 8, 30));
      c.multiplyScalar(0.7 + random() * 0.45);
      colors.push(c.r, c.g, c.b);
      if (i < count && j < rows) {
        const b = j * (count + 1) + i;
        indices.push(b, b + 1, b + count + 1, b + 1, b + count + 2, b + count + 1);
      }
    }
  }
  const g = new T.BufferGeometry();
  g.setAttribute("position", new T.Float32BufferAttribute(positions, 3));
  g.setAttribute("color", new T.Float32BufferAttribute(colors, 3));
  g.setIndex(indices);
  g.computeVertexNormals();
  return new T.Mesh(g, new T.MeshLambertMaterial({ vertexColors: true }));
}

function forest() {
  // Three crossed cutouts keep a fine silhouette from every approach, with a
  // single instanced draw for the whole tree line.
  const rng = randomStream(257);
  const needles = texture(256,512,(ctx,w,h) => {
    ctx.translate(w/2,0);
    ctx.fillStyle = ctx.strokeStyle = "#fff";
    ctx.fillRect(-4,18,8,h);
    for (let j=0;j<150;j++) {
      const y = j*2.85 + 4, side = j%2 ? -1 : 1;
      const size = (6 + .25*y) * (.48 + .52*rng());
      const drop = size * (.27 + rng()*.36);
      ctx.beginPath();
      for (let k=0;k<=20;k++) {
        const t = k/20;
        ctx.lineTo(side*t*size,y+t*drop-(1-t)*size*rng()*.27);
      }
      for (let k=20;k>=0;k--) {
        const t = k/20;
        ctx.lineTo(side*t*size,y+t*drop+(1-t)*size*rng()*.48);
      }
      ctx.fill();
    }
  });
  const positions = [], uv = [], index = [];
  for (let i=0;i<3;i++) {
    const x = .24*Math.cos(i*tau/6), z = .24*Math.sin(i*tau/6), j = 4*i;
    positions.push(-x,0,-z, x,0,z, x,1,z, -x,1,-z);
    uv.push(0,0,1,0,1,1,0,1);
    index.push(j,j+1,j+2,j,j+2,j+3);
  }
  const pine = new T.BufferGeometry();
  pine.setAttribute("position", new T.Float32BufferAttribute(positions,3));
  pine.setAttribute("uv", new T.Float32BufferAttribute(uv,2));
  pine.setIndex(index);
  const trees = new T.InstancedMesh(pine, new T.MeshBasicMaterial({
    map:needles, alphaTest:.42, side:T.DoubleSide, toneMapped:false
  }), 2000);
  const temp = new T.Object3D();
  for (let i = 0; i < trees.count;) {
    const a = random() * tau, r = 83 + random() * 119;
    const x = Math.sin(a) * r, z = Math.cos(a) * r;
    if (hangars.some(([east,north]) => Math.abs(x-east) < 13 && Math.abs(z+north) < 14) ||
        (Math.abs(x+28) < 10 && Math.abs(z) < 116)) {
      continue;
    }
    const h = 2 + 6 * heightNoise(x / 30, z / 30) + random() * 5;
    const color = new T.Color(0x060b11).lerp(new T.Color(0x16242c), random());
    temp.position.set(x,-.2,z);
    temp.scale.setScalar(h);
    temp.rotation.y = random() * tau;
    temp.updateMatrix();
    trees.setMatrixAt(i, temp.matrix);
    trees.setColorAt(i, color);
    i++;
  }
  return trees;
}

function surface(color, contrast, tiled) {
  return texture(512, 512, (ctx, w, h) => {
    const data = ctx.createImageData(w, h);
    for (let i = 0; i < w*h; i++) {
      const x = i % w, y = Math.floor(i / w);
      const n = (random() - 0.5) * contrast + 13 * (heightNoise(x/47, y/47) - 0.5)
        + 8 * (heightNoise(x/9, y/9) - 0.5);
      for (let k = 0; k < 3; k++) data.data[i*4+k] = color[k] + n;
      data.data[i*4+3] = 255;
    }
    ctx.putImageData(data, 0, 0);
    if (tiled) {
      ctx.strokeStyle = "#2523218c";
      ctx.strokeRect(0, 0, w, h);
      ctx.strokeStyle = "#efe7de66";
      ctx.strokeRect(1, 1, w-2, h-2);
    }
  });
}

export function alpineRange(scene) {
  const dome = sky();
  scene.background = new T.Color(0x233345);
  scene.fog = new T.FogExp2(0x273a50, 0.0039);
  scene.add(dome, ridges(), forest());

  // Paint taxiways and apron markings into the ground planes.
  function floor(x, z, width, depth, y, map, repeat) {
    map.repeat.set(width / repeat, depth / repeat);
    const mesh = new T.Mesh(new T.PlaneGeometry(width, depth), new T.MeshStandardMaterial({ map, roughness:0.63, metalness:0.22, bumpMap:map, bumpScale:0.012 }));
    mesh.rotation.x = -Math.PI / 2;
    mesh.position.set(x, y, z);
    mesh.receiveShadow = true;
    scene.add(mesh);
  }
  floor(0, 0, 3500, 3500, -0.05, surface([31, 38, 39], 84), 28);
  floor(0, -15, 84, 78, -0.01, surface([66, 73, 83], 43, true), 6);
  floor(-28, 0, 16, 230, 0, surface([42, 47, 56], 32), 6);

  // Batch repeated building parts and painted lines together.
  const parts = [];
  function box(x, y, z, w, h, d, color, roll = 0) {
    parts.push({ x, y, z, w, h, d, color, roll });
  }
  const yellow = 0x966251, white = 0x919aa3, steel = 0x384351, dark = 0x111722, glass = 0x57728a;
  const edgeLights = [], floods = [], beacons = [], doorLights = [];
  for (let z = -108; z <= 108; z += 6) {
    for (const x of [-35, -21]) edgeLights.push([x,0.06,z]);
  }
  for (let z = -108; z <= 108; z += 12) box(-28, 0.004, z, 0.25, 0.005, 5, white);
  for (const x of [-35, -21]) box(x, 0.004, 0, 0.14, 0.005, 222, white);
  for (let x = -9; x <= 9; x += 6) box(x, 0, 0, 0.06, 0.005, 6, white);
  for (const z of [-3, 3]) box(0, 0, z, 18, 0.005, 0.07, yellow);
  for (let i = -5; i <= 5; i++) box(i * 3, 0, -6, 1.6, 0.005, 0.07, white);
  for (const x of [-6, 0, 6]) {
    box(x, 0, -9, 0.065, 0.005, 14, yellow);
    box(x, 0, -16, 1.6, 0.005, 0.09, yellow);
  }
  for (const x of [-10, 10]) {
    box(x, 0, -17, 0.1, 0.005, 50, yellow);
    for (let z = -40; z <= 10; z += 5) {
      box(x, 0.09, z, 0.14, 0.18, 0.14, dark);
      box(x, 0.22, z, 0.11, 0.08, 0.11, 0x931324);
      beacons.push([x,0.28,z]);
    }
  }

  for (const [index,[x,north]] of hangars.entries()) {
    const z = -north;
    for (const side of [-1,1]) beacons.push([x + side*10,8.5,z + 12]);
    for (let dx = -8; dx <= 8; dx += 4) {
      doorLights.push([x+dx,7.35,z+12]);
      const pool = lightPool(scene, 0x91c9ff, 0.24, 6, 15);
      pool.rotation.x = -Math.PI/2;
      pool.position.set(x+dx,0.001,z+13);
    }
    const stencil = texture(256,128,(ctx,w,h) => {
      ctx.font = "bold 112px monospace";
      ctx.textAlign = "center";
      ctx.fillStyle = "#b8bfc6";
      ctx.fillText(String(index+1).padStart(2,"0"),w/2,103);
      ctx.clearRect(0,63,w,5);
    });
    const sign = new T.Mesh(new T.PlaneGeometry(6,3),
      new T.MeshBasicMaterial({map:stencil, transparent:true, opacity:.67, depthWrite:false}));
    sign.position.set(x+5.8,2.3,z+11.94);
    scene.add(sign);
    box(x, 4, z, 21, 8, 23, 0x3b444e);
    box(x, 3.6, z+11.6, 18.5, 7.2, 0.25, dark);
    for (let j = -8; j <= 8; j += 2) {
      box(x+j, 3.5, z+11.75, 1.94, 6.95, 0.1, steel);
      box(x+j, 4.7, z+11.84, 1.82, 0.8, 0.1, glass);
    }
    for (const side of [-1, 1]) box(x+side*5.5, 8.7, z, 11.5, 0.45, 24, dark, -side * 0.13);
    box(x, 8.5, z, 12, 1, 23, 0x3b444e);
    box(x, 7.5, z+11.55, 20.9, 0.36, 0.26, yellow);
    for (let j = -9; j<=9; j++) box(x+j,4.7,z+11.9,0.04,0.82,0.05,dark);
    for (let j = 1; j<=6; j++) box(x,j,z+11.9,18.2,0.025,0.04,dark);
    for (let j = 0; j < 12; j++) box(x+10.53,4,z-11+2*j,0.1,8,0.16,steel);
  }
  const tx = tower[0], tz = -tower[1];
  box(tx, 6, tz, 3.5, 12, 4, 0x404953);
  for (let y = 2; y < 10; y+=2) {
    box(tx, y, tz+2.01, 2.4, 0.8, 0.04, glass);
    box(tx+1.76, y, tz, 0.04, 0.8, 2.5, glass);
  }
  for (let r = -3.5; r<=3.5; r+=1) box(tx+r,12.6,tz+3.53,0.045,0.82,0.045,steel);
  box(tx,13,tz+3.53,7.1,0.045,0.045,steel);
  box(tx, 10.6, tz, 4, 1, 4.1, steel);
  box(tx, 12, tz, 7.4, 0.6, 7.4, dark);
  box(tx, 13.5, tz, 6, 2.5, 6, glass);
  for (let dx = -3; dx <= 3; dx += 1.5) box(tx+dx, 13.5, tz+3, 0.12, 2.5, 0.1, dark);
  box(tx, 15, tz, 7, 0.5, 7, white);
  box(tx, 17, tz, 0.12, 4, 0.12, dark);
  lamps(scene,[[tx,19.1,tz],[tx-3.4,15.35,tz+3.4],[tx+3.4,15.35,tz+3.4]],5,0xff2231);
  for (let i=-2; i<=2; i++) doorLights.push([tx+i*1.3,14,tz+3.1]);
  for (const x of [-32, 15, 35]) for (const z of [-26, 15]) {
    floods.push([x,8.2,z+0.2],[x-0.62,8.2,z+0.2],[x+0.62,8.2,z+0.2]);
    const pool = lightPool(scene,0xb5dfff,0.3,17,26);
    pool.rotation.x = -Math.PI/2;
    pool.position.set(x,0.001,z+5);
    box(x, 4, z, 0.1, 8, 0.1, steel);
    box(x, 8, z, 1.9, 0.1, 0.2, dark);
    for (const d of [-0.7, 0, 0.7]) box(x+d, 8.2, z, 0.6, 0.4, 0.2, white);
  }
  for (const [x, z, c] of [[16,-20,0x612934],[16,-17,steel],[-14,-33,0x29516a],[-14,-30,0x4b3e3c]]) {
    box(x, 1.25, z, 6, 2.5, 2.5, c);
    for (let j = -2.9; j < 3; j += 0.25) box(x+j, 1.25, z+1.24, 0.08, 2.46, 0.08, c);
  }
  const batch = new T.InstancedMesh(new T.BoxGeometry(), new T.MeshStandardMaterial(), parts.length);
  const obj = new T.Object3D();
  parts.forEach(({x,y,z,w,h,d,color,roll}, i) => {
    obj.position.set(x,y,z); obj.scale.set(w,h,d); obj.rotation.z = roll;
    obj.updateMatrix(); batch.setMatrixAt(i,obj.matrix); batch.setColorAt(i, new T.Color(color));
  });
  batch.castShadow = batch.receiveShadow = true;
  scene.add(batch);
  lamps(scene,edgeLights,1.2,0x88caff);
  lamps(scene,beacons,2.1,0xff1728);
  lamps(scene,doorLights,4.6,0xffbd90);
  lamps(scene,floods,5,0xb3d9ff);
  return dome;
}

// One shared, weathered flight deck texture for all three pads.
let deck;
function deckTexture() {
  return texture(1536,1536,(ctx,w,h) => {
    ctx.translate(w/2,h/2);
    const ring = (r,width,color) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.beginPath(); ctx.arc(0,0,r,0,tau); ctx.stroke();
    };
    ctx.fillStyle = "#343c48"; ctx.fillRect(-768,-768,w,h);
    for (let i=-768;i<=768;i+=256) {
      ctx.fillStyle = "#222832";
      ctx.fillRect(i,-768,2,h); ctx.fillRect(-768,i,w,2);
    }
    ring(719,97,"#202833");
    ring(665,4,"#939698");
    ring(737,6,"#bd363a");
    ring(302,3,"#abaeb3");
    ring(264,14,"#bfbfbb");
    ring(154,3,"#a1353a");
    for (let i=0;i<120;i++) {
      ctx.rotate(tau/120);
      ctx.fillStyle = i%5 === 0 ? "#b4b9bf" : "#5b6673";
      ctx.fillRect(-2,670,4,i%5 === 0 ? 36 : 16);
      if (i%15 === 0) {
        ctx.fillStyle = "#191f27"; ctx.fillRect(-17,250,34,30);
        ctx.fillStyle = "#dd2635"; ctx.fillRect(-8,233,16,63);
      }
      if (i%30 === 0) {
        ctx.fillStyle = "#a32d38"; ctx.fillRect(-5,365,10,230);
        ctx.fillStyle = "#bac1c4";
        for (const x of [-1,1]) ctx.fillRect(x*21,410,3,172);
      }
      if (i%10 === 0) {
        ctx.fillStyle="#131922"; ctx.beginPath(); ctx.arc(0,718,6,0,tau); ctx.fill();
        ctx.fillStyle="#707880"; ctx.fillRect(-3,715,6,3);
      }
    }
    for (const x of [-1,1]) {
      ctx.fillStyle="#969ba1"; ctx.fillRect(x*76-15,-100,30,200);
    }
    ctx.fillRect(-70,-15,140,30);
    const pixels = ctx.getImageData(0,0,w,h);
    for (let i=0;i<w*h;i++) {
      const x = i%w, y = Math.floor(i/w);
      const wear = heightNoise(x/16,y/20) * 0.55 + heightNoise(x/190,y/100) * 0.45;
      const grain = (random() - .5) * 53 + 29 * (wear-.5);
      for (let c=0;c<3;c++) pixels.data[4*i+c] = pixels.data[4*i+c] * (wear<0.23 ? 0.65 : 1) + grain;
    }
    ctx.putImageData(pixels,0,0);
  });
}

export function dressPad(group) {
  deck ??= deckTexture();
  const asphalt = new T.Mesh(new T.CircleGeometry(1.499, 128), new T.MeshStandardMaterial({
    map:deck, bumpMap:deck, bumpScale:0.0017, metalness:0.42, roughness:0.55
  }));
  asphalt.position.z = -0.025;
  asphalt.rotation.x = Math.PI;
  asphalt.receiveShadow = true;
  group.add(asphalt);
  const lights = [];
  for (const r of [0.63,1.41]) {
    const geometry = new T.RingGeometry(r,r+0.009,40,1,0,Math.PI/3);
    const material = new T.MeshBasicMaterial({ color:0xff2836, toneMapped:false });
    for (let i=0;i<4;i++) {
      const angle = (i+.16)*Math.PI/2;
      const ring = new T.Mesh(geometry,material);
      ring.rotation.set(Math.PI,0,angle);
      ring.position.z = -0.026;
      group.add(ring);
      for (const edge of [angle,angle+Math.PI/3]) {
        lights.push([r*Math.cos(edge),-r*Math.sin(edge),-0.028]);
      }
    }
  }
  lamps(group,lights,0.128,0xff1322);
}

export function dressOffice(group) {
  const facade = texture(512,512,ctx=>{
    ctx.fillStyle="#293e4a";ctx.fillRect(0,0,512,512);
    for(let i=0;i<8;i++) for(let j=0;j<6;j++){
      ctx.fillStyle = random() < 0.09 ? "#fac797" : (random()<0.5 ? "#34485c" : "#2d3948");
      ctx.fillRect(i*64+2,j*85+1,61,63);
      ctx.fillStyle="#25323b";
      ctx.fillRect(i*64,j*85+64,64,3);
    }
  });
  facade.userData.local = true;
  for(const sign of [-1,1]) {
    const windows = new T.Mesh(new T.PlaneGeometry(11.4,15.5),new T.MeshStandardMaterial({map:facade}));
    windows.position.set(sign*8.06,0,-9);
    windows.rotation.set(-Math.PI/2,sign*Math.PI/2,0,"ZXY");
    group.add(windows);
  }
}

// Gate coordinates are local NED. Illuminated corners leave the opening clear.
export function dressGate(group) {
  const posts = [], lights = [];
  for (const side of [-1,1]) {
    posts.push([0,side*2.5,.24, .8,.8,.48,0x212b37]);
    for (let j=0;j<7;j++) posts.push([0,side*2.5,.6+.23*j,.33,.33,.16,j%2 ? 0x222830 : 0xffa64c]);
    lights.push([0,side*2.5,-6.2],[0,side*2.5,-2.15]);
  }
  const batch = new T.InstancedMesh(new T.BoxGeometry(),new T.MeshStandardMaterial(),posts.length);
  const obj = new T.Object3D();
  posts.forEach(([x,y,h,w,d,z,color],i) => {
    obj.position.set(x,y,-h); obj.scale.set(w,d,z);
    obj.updateMatrix(); batch.setMatrixAt(i,obj.matrix); batch.setColorAt(i,new T.Color(color));
  });
  group.add(batch);
  const trim = new T.MeshBasicMaterial({ color:0xff3844,toneMapped:false });
  const unit = new T.BoxGeometry();
  for (const side of [-1,1]) {
    for (const [east,h,w,z] of [[2.5,4.08,.11,3.96],[1.96,6,1.16,.12],[2.5,1.92,.32,.08]]) {
      const strip = new T.Mesh(unit,trim);
      strip.position.set(0,east*side,-h);
      strip.scale.set(.32,w,z);
      group.add(strip);
    }
  }
  lamps(group,lights,2.5,0xff2035);
}
