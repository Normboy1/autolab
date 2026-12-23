import * as T from "three";
import { CSS2DObject } from "three/addons/renderers/CSS2DRenderer.js";
import { hangars, tower } from "./landscape.js";
import { icon } from "./icons.js";

const $ = id => document.getElementById(id);
const routeColor = "#ff4b59";
const courses = {
  survey: [[18,-7], [34,-7], [34,10], [18,10], [0,0]],
  approach: [[16,9]],
  eight: [[16,0],[24,8],[32,0],[24,-8],[16,0],[8,8],[0,0],[8,-8],[16,0]],
};
const fixed = n => Math.round(n * 100) / 100;
const distance = (p,q) => Math.hypot(p[0]-q[0], p[1]-q[1]);

export function missionPanel({S, ned, api, toast, startPick, setCam, switchTab}) {
  let weights, custom = [], previewKey, trainingKey, active;
  const preview = new T.Group();
  ned.add(preview);
  const line = new T.Line(new T.BufferGeometry(), new T.LineDashedMaterial({
    color: routeColor, dashSize: 1.2, gapSize: 0.55, transparent: true, opacity: 0.95, depthTest: false,
  }));
  line.renderOrder = 4;
  preview.add(line);
  const markers = [];
  function showPath(origin, points, reached) {
    preview.visible = (S.cam === "top" || S.cam === "orbit") && (S.trails || !!S.pick);
    const key = JSON.stringify([origin, points, reached,S.cam]);
    markers.forEach(m => m.visible = S.labels);
    if (key === previewKey) return;
    previewKey = key;
    for (const m of markers) preview.remove(m);
    markers.length = 0;
    const vertices = [new T.Vector3(origin[0],origin[1],-0.05)];
    points.forEach(([n,e,a],i) => {
      const v = new T.Vector3(n,e,S.cam==="top" ? -0.1 : -a);
      vertices.push(v);
      const el = document.createElement("div");
      el.className = "label3d waypoint";
      el.textContent = i < reached ? "✓" : i+1;
      const label = new CSS2DObject(el);
      label.visible = S.labels; label.position.copy(v);
      preview.add(label); markers.push(label);
    });
    line.geometry.dispose();
    line.geometry = new T.BufferGeometry().setFromPoints(vertices);
    line.computeLineDistances();
  }
  function plan() {
    const origin = S.info?.vehicles.find(v=>v.name === S.selected)?.origin || [0,0,0];
    const altitude = Number($("c-alt").value);
    const route = S.vehicles.get(S.selected)?.s?.route;
    const path = $("course").value === "custom" ? custom : courses[$("course").value].map(([n,e])=>[n+origin[0],e+origin[1]]);
    const points = route?.active ? route.waypoints : path.map(([n,e])=>[fixed(n),fixed(e),altitude]);
    return {origin, points, route};
  }

  $("c-mission").onclick = () => startPick("Click to add waypoints", true, pts => {
    custom = pts.map(p => [p.n,p.e]);
    $("course").querySelector('[value="custom"]').disabled = false;
    $("course").value = "custom";
    update();
  });
  $("launch").onclick = async () => {
    const { points, route } = plan();
    if (route?.active) {
      const s = S.vehicles.get(S.selected).s;
      await api("vehicle.command", { name:S.selected, cmd: s.on_ground ? "disarm" : "hold" });
      return;
    }
    if (!$("c-alt").reportValidity() || !$("c-speed").reportValidity()) return;
    const params = {name:S.selected, waypoints:points, speed:Number($("c-speed").value)};
    if ($("policy").value === "learned") params.policy = weights;
    const r = await api("vehicle.route", params, S.paused ? "Mission queued. Resume to fly." : "Mission started");
    if (r && S.cam === "top") setCam("follow");
  };

  $("train").onclick = () => {
    if (S.state.training.status === "running") return api("training.cancel");
    if (!$("candidates").reportValidity() || !$("seed").reportValidity()) return;
    api("training.start", { candidates:Number($("candidates").value), seed:Number($("seed").value) });
  };
  function training(job) {
    const key = JSON.stringify(job);
    if (key === trainingKey) return;
    trainingKey = key;
    const running = job.status === "running";
    $("train").textContent = running ? "Stop training" : "Start training";
    $("train-report").classList.toggle("hidden",job.status === "idle");
    $("candidates").disabled = $("seed").disabled = running;
    if (job.status === "idle") return;
    $("train-status").textContent = job.message || (running ? "Training" : job.status);
    $("episodes").textContent = `${job.completed} / ${job.total} flights`;
    $("progress").max = job.total;
    $("progress").value = job.completed;
    const lo = Math.min(0,...job.scores), hi = Math.max(1,...job.scores);
    const best = Math.max(...job.scores.slice(1));
    $("scores").innerHTML = job.scores.map((score,i) =>
      `<span class="${i && score===best ? "best" : ""}" style="height:${(score-lo)*100/(hi-lo)}%" title="${i ? "Policy "+i : "Baseline"} · ${score} points"></span>`).join("");
    $("score-caption").textContent = job.scores.length ? "Mean reward · gray bar shows the baseline" : "";
    $("validation").innerHTML = job.validation ? '<h3>Crosswind test</h3>' + job.validation.map((r,i) =>
      `<div class="row between">${i ? "Trained" : "Constant"}<b>${r.score} pts · ${r.status === "complete" ? r.elapsed+" s" : r.status}</b></div>`).join("") :
      (job.best ? `Best training score · ${best} points` : "");
    $("apply-policy").classList.toggle("hidden", !job.best || job.status !== "complete" || !!active);
    $("save-policy").disabled = !job.best && !weights;
    if (job.best) $("weights").textContent = `Best gain ${job.best.gain.toFixed(3)} · brake ${job.best.brake.toFixed(3)}`;
  }
  function loadPolicy(p) {
    if (![p?.gain,p?.brake].every(x=>Number.isFinite(x) && x>=0 && x<=5)) return toast("Expected gain and brake between 0 and 5",true);
    weights = {gain:p.gain, brake:p.brake};
    if (!S.state.training?.best) $("weights").textContent = `Selected gain ${p.gain.toFixed(3)} · brake ${p.brake.toFixed(3)}`;
    $("policy").options[1].disabled = false;
    $("policy").value = "learned";
    $("save-policy").disabled = false;
    $("course").value = "approach";
    $("c-alt").value = 5; $("c-speed").value = 8;
    switchTab("flight");
    toast("Policy loaded for the next mission");
  }
  $("apply-policy").onclick = () => loadPolicy(S.state.training.best);
  $("load-policy").onclick = () => $("policy-file").click();
  $("policy-file").onchange = async e => {
    const file = e.target.files[0];
    if (!file) return;
    try { loadPolicy(JSON.parse(await file.text())); }
    catch { toast("Cannot read policy JSON",true); }
    e.target.value = "";
  };
  $("save-policy").onclick = () => {
    const a = document.createElement("a");
    a.download = "approach.json";
    a.href = URL.createObjectURL(new Blob([JSON.stringify(S.state.training?.best || weights,null,2)], {type:"application/json"}));
    a.click(); setTimeout(()=>URL.revokeObjectURL(a.href),1000);
  };

  function update() {
    const {origin,points,route} = plan();
    $("launch").disabled = !!S.pick || !S.info?.landscape;
    if (active !== !!route?.active) {
      active = !!route?.active;
      trainingKey = null;
      $("c-mission").disabled = $("load-policy").disabled = active;
      $("draft").classList.toggle("hidden",active);
      $("live-plan").classList.toggle("hidden",!active);
      $("launch").innerHTML = active ? icon("pause")+"Stop mission" : icon("play")+"Run mission";
      $("launch").classList.toggle("primary",!active);
      $("launch").classList.toggle("danger",active);
    }
    if (active) {
      const [n,e,alt] = points[route.reached];
      const limit = route.limit ?? route.speed;
      $("live-plan").innerHTML = icon("route") + `<div><b>${route.policy ? "Trained approach" : "Constant speed limit"}</b>
        <small>WP ${route.reached+1} · N ${fixed(n)} · E ${fixed(e)} · ${alt} m</small>
        <small>Current limit ${limit.toFixed(1)} m/s</small></div>`;
    }
    const length = points.reduce((s,p,i)=>s+distance(p,i ? points[i-1] : origin),0);
    $("route-summary").textContent = `${points.length} waypoint${points.length !== 1 ? "s" : ""} · ${Math.round(length)} m`;
    $("result").classList.toggle("hidden",!route);
    if (route) $("result").textContent = `${route.status.toUpperCase()} · ${route.reached}/${route.waypoints.length} · ${route.elapsed.toFixed(1)} s · ${route.score} pts`;
    const draft = S.pick?.multi ? S.pick.pts.map(p=>[p.n,p.e,0.05]) : points;
    const reached = route?.active && !S.pick ? route.reached : 0;
    showPath(origin,S.selected ? draft : [],reached);
    $("mini").classList.toggle("hidden",S.cam==="top" || !S.selected);
    if (S.selected && S.cam!=="top") map(S,origin,draft,reached);
    if (S.state.training) training(S.state.training);
  }
  $("course").onchange = update;
  return update;
}

// North-up plan view, fitted to the selected aircraft and its route. Distances are metres.
function map(S, origin, points, reached) {
  const canvas = $("map"), ctx = canvas.getContext("2d");
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (!w || !h) return;
  const ratio = Math.min(devicePixelRatio,2);
  if (canvas.width !== Math.round(w*ratio) || canvas.height !== Math.round(h*ratio)) {
    canvas.width = Math.round(w*ratio); canvas.height = Math.round(h*ratio);
  }
  const selected = S.vehicles.get(S.selected)?.s;
  const all = [origin, ...points, selected?.pos || origin];
  const ns = all.map(p=>p[0]), es = all.map(p=>p[1]);
  const n = (Math.min(...ns)+Math.max(...ns))/2, e = (Math.min(...es)+Math.max(...es))/2;
  const scale = Math.min(w / (Math.max(...es)-Math.min(...es)+16), h / (Math.max(...ns)-Math.min(...ns)+16), h/50);
  const x = a=>w/2+(a-e)*scale, y = a=>h/2-(a-n)*scale;
  ctx.setTransform(ratio,0,0,ratio,0,0);
  const compact = w < 140;
  ctx.fillStyle="#10151c";ctx.fillRect(0,0,w,h);
  function block(east,north,width,depth,color) {
    ctx.fillStyle=color;
    ctx.fillRect(x(east-width/2),y(north+depth/2),width*scale,depth*scale);
  }
  if (S.info.landscape==="alpine") {
    block(0,15,84,78,"#20252d");
    block(-28,0,16,230,"#0e1118");
    block(...tower,7,7,"#495261");
    for (const [east,north] of hangars) block(east,north,21,23,"#454f5d");
    for (let n=-108;n<=108;n+=12) block(-28,n,.5,5,"#697587");
    for (const e of [-35,-21,-10,10]) block(e,0,.22,e < -20 ? 225 : 46,"#536072");
  }
  const unit = scale > .6 ? 10 : scale > .06 ? 100 : 1000;
  ctx.strokeStyle="#a6caee20"; ctx.lineWidth=1; ctx.beginPath();
  for(let i=x(0)%(unit*scale);i<w;i+=unit*scale){ctx.moveTo(i,0);ctx.lineTo(i,h);}
  for(let j=y(0)%(unit*scale);j<h;j+=unit*scale){ctx.moveTo(0,j);ctx.lineTo(w,j);}
  ctx.stroke();
  for (const m of S.info.models) {
    const dims = m.model.links[m.model.root].visuals[0]?.geometry?.size;
    if (dims) block(m.pos[1],m.pos[0],dims[1],dims[0],"#536471");
  }
  function circle(x,y,r,fill,stroke) {
    ctx.beginPath();
    ctx.arc(x,y,r,0,Math.PI*2);
    if (fill) { ctx.fillStyle=fill; ctx.fill(); }
    if (stroke) { ctx.strokeStyle=stroke; ctx.stroke(); }
  }
  if (selected) {
    for (const radius of [10,20,30]) {
      circle(x(selected.pos[1]),y(selected.pos[0]),radius*scale,null,"#c2d5ee22");
    }
  }
  ctx.strokeStyle=routeColor; ctx.lineWidth=compact ? 1.3 : 1.8; ctx.setLineDash([4,3]); ctx.beginPath();
  ctx.moveTo(x(origin[1]),y(origin[0]));
  for (const p of points) ctx.lineTo(x(p[1]),y(p[0]));
  ctx.stroke(); ctx.setLineDash([]);
  points.forEach(([n,e],i) => {
    circle(x(e), y(n), compact ? 2 : 3.3, i<reached ? routeColor : "#13151c", i===reached ? "#fff" : routeColor);
  });
  // The selected vehicle stays legible even when multiple positions coincide.
  function aircraft(s, active) {
    const [a,b,c,d] = s.q;
    ctx.save(); ctx.translate(x(s.pos[1]),y(s.pos[0])); ctx.rotate(Math.atan2(2*(a*d+b*c),1-2*(c*c+d*d)));
    const size = compact ? (active ? 5 : 2.6) : (active ? 8 : 4.5);
    if (active) {
      const cone = ctx.createRadialGradient(0,0,0,0,0,size*6);
      cone.addColorStop(0, "#ff364b99"); cone.addColorStop(1, "#ff364b00");
      ctx.fillStyle=cone; ctx.beginPath(); ctx.moveTo(0,0); ctx.arc(0,0,size*6,-2.15,-1); ctx.fill();
    }
    ctx.fillStyle = active ? "#ff3546" : "#c6ced9";
    ctx.beginPath();ctx.moveTo(0,-size*1.45);ctx.lineTo(size,size);ctx.lineTo(0,size*0.55);ctx.lineTo(-size,size);ctx.closePath();
    ctx.fill();
    if (active) { ctx.lineWidth=1.25; ctx.strokeStyle="#fff"; ctx.stroke(); }
    ctx.restore();
  }
  for(const s of S.state.vehicles) if (s.name!==S.selected) aircraft(s,false);
  if (selected) aircraft(selected,true);
  ctx.fillStyle="#e1ebf5"; ctx.font="600 10px monospace"; ctx.fillText("↑ N",9,16);
  if (!compact) { ctx.fillText(unit+" m",10,h-13);ctx.fillRect(10,h-9,scale*unit,1); }
}
