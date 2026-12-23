// Soft light sources shared by the airfield, landing pads and the X500.
// Batch lights with identical sizes to avoid a light calculation per runway lamp.
import * as T from "three";

function falloff(stops) {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 128;
  const ctx = canvas.getContext("2d");
  const grad = ctx.createRadialGradient(64, 64, 0, 64, 64, 64);
  for (const [offset, opacity] of stops) grad.addColorStop(offset, `rgba(255,255,255,${opacity})`);
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 128, 128);
  return new T.CanvasTexture(canvas);
}

const glow = falloff([[0,1], [.08,.95], [.16,.43], [.35,.16], [.65,.045], [1,0]]);
const spill = falloff([[0,1], [.28,.6], [.6,.2], [1,0]]);
const additive = { transparent:true, depthWrite:false, blending:T.AdditiveBlending, toneMapped:false };

export function lamps(parent, positions, size, color) {
  const geometry = new T.BufferGeometry();
  geometry.setAttribute("position", new T.Float32BufferAttribute(positions.flat(), 3));
  const lights = new T.Points(geometry, new T.PointsMaterial({ ...additive, color, size, map:glow }));
  parent.add(lights);
  return lights;
}

export function lightPool(parent, color, opacity, width, length) {
  const mesh = new T.Mesh(new T.PlaneGeometry(width, length),
    new T.MeshBasicMaterial({ ...additive, color, opacity, map:spill }));
  parent.add(mesh);
  return mesh;
}
