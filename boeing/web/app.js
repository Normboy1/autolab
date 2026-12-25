// 767 flight software lab: talks to the server, runs the panels.
import { draw, loadPlane, view } from "./scene.js";
import { eicas, gantt, pfd } from "./instruments.js";
const $ = (id) => document.getElementById(id), all = (q) => document.querySelectorAll(q), phone = matchMedia("(max-width: 820px)");
const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
let S = null, info = null, at = 0, lost = 0;

async function post(op, body = {}) {
  try {
    const r = await fetch(`/api/${op}${location.search}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    if (!r.ok) note((await r.json()).error);
  } catch { /* the link status shows it */ }
}
let noteTimer; function note(s) { $("error").hidden = false; $("error").textContent = s; $("error").dataset.note = "1"; clearTimeout(noteTimer); noteTimer = setTimeout(() => { delete $("error").dataset.note; if (S && !S.error) $("error").hidden = true; }, 4000); }

// ---------------------------------------------------------------- autopilot panel: every change goes out by itself, a moment after the last press
const WINDOWS = [["speed_kt", "Speed kt", 5, 110, 360], ["heading_deg", "Heading °", 5, 0, 360], ["alt_ft", "Altitude ft", 500, 1000, 43000], ["flaps", "Flaps °", 0, 0, 30]], win = {};
function windows() {
  for (const [key, label, step, lo, hi] of WINDOWS) {
    const input = el("input", { id: key, inputMode: "numeric", autocomplete: "off" }), minus = el("button", { className: "m", textContent: "−", ariaLabel: `${label} down` }), plus = el("button", { className: "p", textContent: "+", ariaLabel: `${label} up` });
    const box = el("div", { className: "window" }, el("label", { htmlFor: key, textContent: label }), minus, input, plus), w = win[key] = { box, input, value: 0, pending: false, timer: 0 };
    const show = () => { input.value = key === "heading_deg" ? String(w.value % 360).padStart(3, "0") : w.value; box.classList.toggle("wait", w.pending); };
    const set = (v, wait) => { w.value = v; w.pending = true; show(); clearTimeout(w.timer); w.timer = setTimeout(async () => { await post("target", { [key]: w.value }); setTimeout(() => { w.pending = false; }, 250); }, wait); };
    const move = (d) => {
      if (key === "flaps") { const f = info.flaps; return set(f[Math.max(0, Math.min(f.length - 1, f.indexOf(w.value) + d))], 350); }
      let v = (d > 0 ? Math.floor(w.value / step) : Math.ceil(w.value / step)) * step + d * step; v = key === "heading_deg" ? (v + 360) % 360 : Math.max(lo, Math.min(hi, v)); set(v, 350);
    };
    for (const [b, d] of [[minus, -1], [plus, 1]]) {
      let t; const stop = () => clearTimeout(t); b.onpointerdown = (e) => { if (e.button) return; move(d); let n = 0; const again = () => { move(d * (n++ > 12 && key === "alt_ft" ? 2 : 1)); t = setTimeout(again, 90); }; t = setTimeout(again, 420); };
      b.onpointerup = b.onpointerleave = b.onpointercancel = stop; b.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); move(d); } }; b.oncontextmenu = (e) => e.preventDefault();
    }
    input.onfocus = () => input.select(); input.onkeydown = (e) => { if (e.key === "Enter") input.blur(); if (e.key === "Escape") { input.value = ""; input.blur(); } if (e.key === "ArrowUp" || e.key === "ArrowDown") { e.preventDefault(); move(e.key === "ArrowUp" ? 1 : -1); } };
    input.onchange = () => { const v = parseFloat(input.value.replace(",", "")); if (!Number.isFinite(v)) return show(); if (key === "flaps") return set(info.flaps.reduce((a, b) => (Math.abs(b - v) < Math.abs(a - v) ? b : a)), 0); set(key === "heading_deg" ? ((v % 360) + 360) % 360 : Math.max(lo, Math.min(hi, v)), 0); };
    w.sync = (v) => { if (w.pending || document.activeElement === input) return; w.value = v; show(); }; $("mcp").append(box);
  }
}

// ---------------------------------------------------------------- panels
let tab = "flight";
function panes() { for (const n of all("[data-pane]")) n.classList.toggle("show", n.dataset.pane === tab); for (const b of all("#tabs button")) b.classList.toggle("on", b.dataset.tab === tab); if (phone.matches) { $("fail").hidden = $("setup").hidden = false; } else { $("fail").hidden = $("setup").hidden = true; } $("openfail").classList.remove("on"); $("opensetup").classList.remove("on"); }
for (const b of all("#tabs button")) b.onclick = () => { tab = b.dataset.tab; panes(); };
phone.addEventListener("change", panes); panes();
function toggle(id) { for (const x of ["fail", "setup"]) { $(x).hidden = x !== id || !$(x).hidden; $(`open${x}`).classList.toggle("on", !$(x).hidden); } }
$("openfail").onclick = () => toggle("fail"); $("opensetup").onclick = () => toggle("setup");
addEventListener("keydown", (e) => { if (e.key === "Escape" && !phone.matches) panes(); });
for (const b of all("[data-restart]")) b.onclick = () => post("restart", { start: $("start").value, turbulence: +$("turb").value });
for (const b of all("#warp button")) b.onclick = () => post("warp", { warp: +b.dataset.w });
for (const b of all("#views button")) b.onclick = () => { view(b.dataset.view); for (const x of all("#views button")) x.classList.toggle("on", x === b); };
$("route").onclick = () => post("route", { on: !S.route });
let faultKey = "";
function faults() {
  const key = JSON.stringify(S.fsw_faults); if (key === faultKey) return; faultKey = key;
  const group = (title, list) => (Object.keys(list).length ? [el("h3", { textContent: title }), ...Object.entries(list).map(([f, label]) => { const b = el("button", { textContent: label, onclick: () => post("fault", { name: f, on: !S.faults.includes(f) }) }); b.dataset.f = f; return b; })] : []);
  $("faults").replaceChildren(...group("Aircraft", info.faults), ...group("Flight software", S.fsw_faults));
}
const put = (n, s) => { if (n.textContent !== s) n.textContent = s; };
function facts(rows) { const d = $("facts"); if (d.children.length !== rows.length) d.replaceChildren(...rows.map(([k]) => el("div", {}, el("dt", { textContent: k }), el("dd")))); rows.forEach(([, v], i) => put(d.children[i].lastChild, v)); }

function show() {
  put($("fsw"), S.fsw ? `${S.fsw}, ${S.file}` : `Not running: ${S.file}`); $("fsw").title = $("fsw").textContent; const t = Math.floor(S.t); put($("clock"), `${Math.floor(t / 60)}:${String(t % 60).padStart(2, "0")}`);
  for (const k in win) win[k].sync(Math.round(S.targets[k]));
  put($("route"), S.route ? (phone.matches ? S.route.to : `Flying to ${S.route.to}, ${Math.round(S.route.km)} km`) : phone.matches ? "Route" : "Fly route"); $("route").classList.toggle("on", !!S.route); $("route").setAttribute("aria-pressed", !!S.route);
  faults(); for (const b of all("#faults button")) { const on = S.faults.includes(b.dataset.f); b.classList.toggle("on", on); b.setAttribute("aria-pressed", on); } $("openfail").classList.toggle("alarm", S.faults.length > 0);
  for (const b of all("#warp button")) b.classList.toggle("on", +b.dataset.w === S.warp);
  const names = { ...info.faults, ...S.fsw_faults }, msgs = [...S.faults.map((f) => ["bad", names[f]]), ...S.warnings.map((w) => ["", w])], key = JSON.stringify(msgs);
  if ($("messages").dataset.k !== key) { $("messages").dataset.k = key; $("messages").replaceChildren(...(msgs.length ? msgs : [["ok", "No alerts"]]).map(([c, x]) => el("li", { className: c, textContent: x }))); }
  facts([["Fuel", `${(S.fuel_kg / 1000).toFixed(1)} t`], ["Flaps", `${Math.round(S.flaps_deg)}°`], ["Stab trim", `${S.stab_deg.toFixed(1)}°`], ["Angle of attack", `${S.aoa_deg.toFixed(1)}°`]]);
  $("tasks").hidden = $("tasktab").hidden = !S.tasks; if (S.tasks) { const k = S.tasks; gantt(k); put($("tasktitle"), `${k.late ? `${k.late} late, ` : ""}slowest ${(k.worst_us / 1000).toFixed(1)} of ${k.deadline_us / 1000} ms`); $("tasktitle").classList.toggle("bad", k.late > 0 || k.tripped); } else if (tab === "tasks") { tab = "flight"; panes(); }
  eicas(S);
  if (S.error) { $("error").hidden = false; put($("error"), `Your flight software stopped. The controls are stuck where it left them.\n\n${S.error}\nFix the file, then press Restart.`); } else if (!$("error").dataset.note) $("error").hidden = true;
  $("crash").hidden = !S.crashed; put($("crash").firstChild, S.crashed ? `The aeroplane ${S.crashed}` : "");
}
async function poll() {
  try {
    const r = await fetch(`/api/state${location.search}`); if (!r.ok) throw new Error(); const s = await r.json(), first = !S; S = s; at = performance.now(); lost = 0;
    if (first) { $("start").value = S.start; $("turb").value = S.turbulence; } show();
  } catch (e) { if (++lost === 1 && S) console.warn(e); }
  put($("link"), lost > 3 ? "No link" : S?.warp === 0 ? "Paused" : "Live"); $("link").classList.toggle("off", lost > 3); setTimeout(poll, lost ? 700 : 60);
}
let last = performance.now();
function frame(now) { requestAnimationFrame(frame); const dt = Math.min((now - last) / 1000, 0.1); last = now; if (!S) return; draw(S, at, now, dt); pfd(S, S.fsw && !S.error && !S.warnings.includes("AUTOPILOT DISENGAGED")); }

info = await (await fetch(`/api/info${location.search}`)).json();
if (info.error) { put($("link"), "No access"); $("link").classList.add("off"); note(info.error); } else { windows(); await loadPlane(); poll(); requestAnimationFrame(frame); }
