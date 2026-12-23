// Optional visual kit for the demo X500. Dimensions are metres, in the URDF's
// forward / left / up frame. Rotor pivots and motion stay on the URDF joints.
import * as T from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import { lamps } from "./lighting.js";

import { buildKit } from "./kit.js";

const kit = new T.Group();
const metal = [], luminous = [];

// Bake fixed details into two shared meshes, including the fine trim and grillwork.
function add(geometry, color, x, y, z, rx=0, ry=0, rz=0, lit=false) {
  const g = geometry.index ? geometry.toNonIndexed() : geometry;
  g.deleteAttribute("uv");
  g.rotateX(rx).rotateY(ry).rotateZ(rz).translate(x,y,z);
  const c = new T.Color(color);
  const rgb = new T.BufferAttribute(new Float32Array(g.attributes.position.count*3),3);
  for (let i=0; i<rgb.count; i++) rgb.setXYZ(i, c.r, c.g, c.b);
  g.setAttribute("color", rgb);
  (lit ? luminous : metal).push(g);
}

function box(size, ...args) { add(new T.BoxGeometry(...size), ...args); }
function cylinder(r,h,segments,...args) { add(new T.CylinderGeometry(r,r,h,segments),...args); }
function sphere(r,w,h,...args) { add(new T.SphereGeometry(r,w,h),...args); }
function facets(faces,...args) {
  const g = new T.BufferGeometry();
  g.setAttribute("position", new T.Float32BufferAttribute(faces,3));
  g.computeVertexNormals();
  add(g,...args);
}
const {nav,optics} = buildKit({box,cylinder,sphere,facets});

for (const parts of [metal,luminous]) {
  const geometry = mergeGeometries(parts);
  const material = parts === metal
    ? new T.MeshStandardMaterial({vertexColors:true,metalness:.57,roughness:.35})
    : new T.MeshBasicMaterial({vertexColors:true,toneMapped:false});
  const mesh = new T.Mesh(geometry,material);
  mesh.castShadow = mesh.receiveShadow = parts === metal;
  kit.add(mesh);
  parts.length = 0;
}
lamps(kit,nav,.13,0xce0c1c);
lamps(kit,optics,.165,0xff1020);
kit.children.forEach(obj => {
  obj.geometry.userData.shared = true;
  obj.material.userData.shared = true;
});

export function equipAirframe(root) {
  root.add(kit.clone());
}

// At flight speed the individual blades alias against the display frame rate.
// Blend them into a swept disc centred on the same joint as the STL propeller.
const sweep = new T.RingGeometry(.019,.146,56);
sweep.userData.shared = true;
export function rotorBlur(joint) {
  const blades = [];
  joint.traverse(obj => { if (obj.isMesh) blades.push(obj); });
  const disc = new T.Mesh(sweep, new T.MeshBasicMaterial({
    color:0x171c25,transparent:true,side:T.DoubleSide,depthWrite:false,opacity:0
  }));
  joint.add(disc);
  return speed => {
    const blur = T.MathUtils.smoothstep(speed, 50, 340);
    disc.visible = blur > 0;
    disc.material.opacity = .18 * blur;
    for (const blade of blades) {
      const mat = blade.material;
      if (mat.transparent !== disc.visible) {
        mat.transparent = disc.visible;
        mat.depthWrite = !disc.visible;
        mat.needsUpdate = true;
      }
      mat.opacity = 1 - .83 * blur;
      blade.castShadow = blur < .5;
    }
  };
}
