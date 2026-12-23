import { icon } from "./icons.js";

const $ = id => document.getElementById(id);
const marks = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];

// Five degrees per tick. Extend the strip beyond north so it wraps continuously.
const scale = $("scale");
for (let deg = -60; deg <= 420; deg += 5) {
  const tick = document.createElement("span");
  const bearing = (deg + 360) % 360;
  tick.style.left = deg * 3 + "px";
  if (bearing % 15 === 0) {
    tick.className = "major";
    tick.textContent = bearing % 45 ? String(bearing).padStart(3,"0") : marks[bearing / 45];
  }
  scale.append(tick);
}

const panel = $("telemetry");
const gauges = [
  ["up","Altitude","m"],
  ["speed","Ground speed","m/s"],
  ["pulse","Vertical speed","m/s"],
  ["heading","Heading","°"],
  ["battery","Battery","%"],
].map(([symbol,name,unit]) => {
  const el = document.createElement("div");
  el.className = "instrument";
  el.innerHTML = `<small>${icon(symbol)}${name}</small><strong></strong><span>${unit}</span><div class="meter"><i></i></div>`;
  panel.appendChild(el);
  return {value:el.querySelector("strong"),bar:el.querySelector("i")};
});

function setText(element, value) {
  if (element.textContent !== value) element.textContent = value;
}

export function showInstruments(visible) {
  panel.classList.toggle("hidden",!visible);
  $("hud").classList.toggle("hidden",!visible);
  if (!visible) {
    $("compass").classList.add("hidden");
    $("attitude").classList.add("hidden");
  }
}

export function telemetry(s, yaw, cameraMode, fov) {
  const showCompass = cameraMode === "follow" || cameraMode === "fpv";
  const heading = Math.round(yaw) % 360;
  const [n,e,d] = s.pos;
  const speed = Math.hypot(s.vel[0],s.vel[1]);
  const soc = s.battery.soc;
  const vertical = -s.vel[2];
  const values = [-d,speed,vertical,heading,soc*100];
  // Gauge spans are for display only. Signed climb rate extends from the centre.
  const levels = [-d/100,speed/20,Math.abs(vertical)/20,heading/360,soc];
  gauges.forEach(({value,bar},i) => {
    const level = Math.min(1, Math.max(0,levels[i])) * 100;
    if (i===2) bar.style.left = (vertical < 0 ? 50 - Math.min(50,level) : 50) + "%";
    if (i===4) bar.style.background = soc<.15 ? "var(--red)" : soc<.3 ? "var(--accent)" : "var(--green)";
    bar.style.width = (i===2 ? Math.min(50,level) : level) + "%";
    setText(value,values[i].toFixed(i<3 ? 1 : 0));
  });

  $("compass").classList.toggle("hidden",!showCompass);
  if (showCompass) {
    scale.style.transform = `translateX(${-yaw*3}px)`;
    setText($("bearing"),String(heading).padStart(3,"0") + "°");
  }
  $("attitude").classList.toggle("hidden", cameraMode !== "fpv");
  if (cameraMode === "fpv") drawAttitude(s.q, fov, speed, -d);
  setText($("hud-name"),s.name);
  setText($("hud-mode"),s.crashed ? "Crashed" : s.fsw_error ? "Controller error" : s.mode || "");
  setText($("hud-pos"),`N ${n.toFixed(1)} m   E ${e.toFixed(1)} m`);
}
showInstruments(false);

// Body-mounted camera. Project the local horizon from the simulated quaternion
// and camera's vertical field of view. A fixed wing marker indicates body level.
function drawAttitude([w,x,y,z], fov, speed, altitude) {
  const canvas = $("attitude");
  const ctx = canvas.getContext("2d");
  const width = canvas.clientWidth, height = canvas.clientHeight;
  if (!width || !height) return;
  const dpr = Math.min(devicePixelRatio,2);
  const cw = Math.round(width*dpr), ch = Math.round(height*dpr);
  if (canvas.width !== cw || canvas.height !== ch) {
    canvas.width = cw;
    canvas.height = ch;
  }
  ctx.setTransform(dpr,0,0,dpr,0,0);
  ctx.clearRect(0,0,width,height);
  ctx.translate(width/2,height/2);
  ctx.shadowColor = "#000";
  ctx.shadowBlur = 3;
  ctx.lineWidth = 1.5;
  ctx.strokeStyle = "#ffffffd9";
  ctx.fillStyle = "#fff";
  ctx.textAlign = "center";
  ctx.font = "bold 11px monospace";
  const roll = Math.atan2(2*(w*x+y*z),1-2*(x*x+y*y));
  const pitch = Math.asin(Math.max(-1,Math.min(1,2*(w*y-z*x))));
  const focal = height/(2*Math.tan(fov*Math.PI/360));
  ctx.save();
  ctx.rotate(-roll);
  const span = Math.min(95,width*.14);
  for (let d=-80; d<=80; d+=10) {
    const delta = pitch - d*Math.PI/180;
    if (Math.abs(delta) > .43) continue;
    const y = Math.tan(delta)*focal;
    ctx.globalAlpha = 1-Math.abs(delta)*1.8;
    ctx.setLineDash(d<0 ? [5,4] : []);
    for (const side of [-1,1]) {
      ctx.beginPath();
      ctx.moveTo(side*span*.6,y);
      ctx.lineTo(side*span,y);
      ctx.stroke();
      ctx.fillText(d+"°",side*(span+19),y+4);
    }
  }
  ctx.restore();
  ctx.strokeStyle = "#ff4855";
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  ctx.moveTo(-24,0); ctx.lineTo(-9,0); ctx.lineTo(0,6); ctx.lineTo(9,0); ctx.lineTo(24,0);
  ctx.stroke();
  if (width<540) return;
  for (const [side,unit,value] of [[-1,"SPD  m/s",speed],[1,"ALT  m",altitude]]) {
    const dx = side*width*.36;
    ctx.fillStyle = "#070a10ba"; ctx.fillRect(dx-36,-16,72,32);
    ctx.fillStyle = "white";
    ctx.font = "bold 11px monospace";
    ctx.fillText(unit,dx,-24);
    ctx.font = "600 21px Rajdhani, monospace";
    ctx.fillText(value.toFixed(1),dx,7);
  }
}
