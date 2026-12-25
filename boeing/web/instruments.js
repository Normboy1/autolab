// The flight, engine and task displays, drawn on canvas.
const D2R = Math.PI / 180, FONT = '"DIN Alternate", Bahnschrift, "Avenir Next", "Segoe UI", system-ui, sans-serif';
const C = { ink: "#eef2f3", mute: "#93a0a6", target: "#ff7af2", go: "#58e08a", caution: "#ffb834", warn: "#ff5a4f", tape: "#23292e", glass: "#06080a" };
const ctx = (id) => document.getElementById(id).getContext("2d");
const p = ctx("pfd"), g = ctx("eicas"), k = ctx("gantt");
const pad3 = (x) => String(Math.round(x + 360) % 360).padStart(3, "0");
function text(c, s, x, y, size, color = C.ink, align = "center") { c.font = `${size}px ${FONT}`; c.fillStyle = color; c.textAlign = align; c.textBaseline = "middle"; c.fillText(s, x, y); }
function line(c, w, color, ...pts) { c.lineWidth = w; c.strokeStyle = color; c.beginPath(); pts.forEach(([x, y], i) => (i ? c.lineTo(x, y) : c.moveTo(x, y))); c.stroke(); }
function clip(c, x, y, w, h, r, f) { c.save(); c.beginPath(); c.roundRect(x, y, w, h, r); c.clip(); f(); c.restore(); }

const CX = 355, CY = 300, TOP = 84, BOT = 516, MID = (TOP + BOT) / 2;
function tape(x, w, val, step, px, target, right, zones) {
  clip(p, x, TOP, w, BOT - TOP, 0, () => {
    p.fillStyle = C.tape; p.fillRect(x, TOP, w, BOT - TOP);
    for (const [lo, hi, col] of zones) { p.fillStyle = col; const y0 = MID - (hi - val) * px, y1 = MID - (lo - val) * px; p.fillRect(right ? x : x + w - 9, y0, 9, y1 - y0); }
    const edge = right ? x : x + w, dir = right ? 1 : -1;
    for (let i = Math.floor((val - 230 / px) / step); i <= (val + 230 / px) / step; i++) { if (i < 0) continue; const y = MID - (i * step - val) * px, big = i % 2 === 0; line(p, 2.5, C.ink, [edge, y], [edge + dir * (big ? 16 : 10), y]); if (big) text(p, i * step, edge + dir * 24, y, 24, C.ink, right ? "left" : "right"); }
    const y = Math.max(TOP + 4, Math.min(BOT - 4, MID - (target - val) * px)); p.lineWidth = 4; p.strokeStyle = C.target; p.beginPath(); p.moveTo(edge, y); p.lineTo(edge + dir * 14, y - 13); p.lineTo(edge + dir * 30, y - 13); p.lineTo(edge + dir * 30, y + 13); p.lineTo(edge + dir * 14, y + 13); p.closePath(); p.stroke();
  });
}
function readout(x, w, s, right) { p.fillStyle = "#000"; p.strokeStyle = C.ink; p.lineWidth = 2.5; p.beginPath(); const e = right ? x : x + w, d = right ? -1 : 1; p.moveTo(e, MID - 24); p.lineTo(right ? x + w : x, MID - 24); p.lineTo(right ? x + w : x, MID + 24); p.lineTo(e, MID + 24); p.lineTo(e, MID + 9); p.lineTo(e + d * 11, MID); p.lineTo(e, MID - 9); p.closePath(); p.fill(); p.stroke(); text(p, s, x + w / 2, MID + 1, 33); }

export function pfd(s, engaged) {
  p.clearRect(0, 0, 760, 700);
  // what the autopilot is doing
  p.fillStyle = C.tape; p.fillRect(150, 8, 410, 40);
  if (engaged) [["SPD", 218], ["HDG", 355], ["ALT", 492]].forEach(([t, x]) => text(p, t, x, 29, 27, C.go)); else text(p, "AUTOPILOT OFF", 355, 29, 27, C.caution);
  line(p, 2, "#5b656b", [286, 12], [286, 44]); line(p, 2, "#5b656b", [424, 12], [424, 44]);
  // attitude
  clip(p, 150, TOP, 410, BOT - TOP, 26, () => {
    p.translate(CX, MID); p.rotate(-s.roll_deg * D2R); const y = s.pitch_deg * 11; let q = p.createLinearGradient(0, y - 330, 0, y); q.addColorStop(0, "#0b63b5"); q.addColorStop(1, "#3f9be0"); p.fillStyle = q; p.fillRect(-600, y - 1200, 1200, 1200);
    q = p.createLinearGradient(0, y, 0, y + 330); q.addColorStop(0, "#8a5b2c"); q.addColorStop(1, "#5a3818"); p.fillStyle = q; p.fillRect(-600, y, 1200, 1200); line(p, 3, "#fff", [-600, y], [600, y]);
    p.beginPath(); p.rect(-150, -122, 300, 316); p.clip();
    for (let a = -30; a <= 40; a += 2.5) { if (!a) continue; const yy = y - a * 11, w = a % 10 === 0 ? 64 : a % 5 === 0 ? 34 : 15; line(p, 2.5, "#fff", [-w, yy], [w, yy]); if (a % 10 === 0) { text(p, Math.abs(a), w + 10, yy, 21, "#fff", "left"); text(p, Math.abs(a), -w - 10, yy, 21, "#fff", "right"); } }
  });
  p.save(); p.translate(CX, MID);                          // bank scale and pointer
  for (const a of [-60, -45, -30, -20, -10, 10, 20, 30, 45, 60]) { const r = 178, l = a % 30 ? 11 : 20, t = (a - 90) * D2R; if (Math.abs(a) < 60) line(p, 3, "#fff", [Math.cos(t) * r, Math.sin(t) * r], [Math.cos(t) * (r + l), Math.sin(t) * (r + l)]); }
  p.fillStyle = "#fff"; p.beginPath(); p.moveTo(0, -178); p.lineTo(-11, -197); p.lineTo(11, -197); p.fill();
  p.rotate(-s.roll_deg * D2R); p.strokeStyle = Math.abs(s.roll_deg) > 35 ? C.caution : "#fff"; p.lineWidth = 3; p.beginPath(); p.moveTo(0, -175); p.lineTo(-13, -154); p.lineTo(13, -154); p.closePath(); p.stroke(); const slip = Math.max(-24, Math.min(24, -s.ny * 160)); p.strokeRect(-13 + slip, -149, 26, 7); p.restore();
  p.lineJoin = "miter"; for (const [w, c] of [[11, "#fff"], [7, "#000"]]) { line(p, w, c, [CX - 128, MID], [CX - 58, MID], [CX - 58, MID + 22]); line(p, w, c, [CX + 128, MID], [CX + 58, MID], [CX + 58, MID + 22]); } p.fillStyle = "#000"; p.strokeStyle = "#fff"; p.lineWidth = 2; p.fillRect(CX - 6, MID - 6, 12, 12); p.strokeRect(CX - 6, MID - 6, 12, 12);
  // tapes: red above the airframe limit, amber near the stall
  const vmax = Math.min(360, 0.86 / Math.max(s.mach, 0.2) * s.cas_kt), slow = s.nz > 0.3 && s.aoa_deg > 0 ? s.cas_kt * Math.sqrt(Math.min(1, (s.aoa_deg + 4) / 15)) : 0;
  tape(16, 112, s.cas_kt, 10, 3.6, s.targets.speed_kt, false, [[vmax, vmax + 300, C.warn], [0, slow, C.caution]]); readout(8, 104, Math.round(s.cas_kt), false);
  tape(582, 116, s.alt_ft, 100, 0.42, s.targets.alt_ft, true, []); readout(598, 118, Math.round(s.alt_ft / 10) * 10, true);
  text(p, Math.round(s.targets.speed_kt), 72, 62, 30, C.target); text(p, Math.round(s.targets.alt_ft), 640, 62, 30, C.target); text(p, `M ${s.mach.toFixed(3).slice(1)}`, 72, 544, 27);
  // vertical speed
  p.fillStyle = C.tape; p.beginPath(); p.moveTo(712, 150); p.lineTo(738, 150); p.lineTo(756, 210); p.lineTo(756, 390); p.lineTo(738, 450); p.lineTo(712, 450); p.lineTo(712, 340); p.lineTo(722, 325); p.lineTo(722, 275); p.lineTo(712, 260); p.fill();
  const vy = (v) => MID - Math.sign(v) * 130 * Math.min(1, Math.abs(v) < 2000 ? Math.abs(v) / 2000 * 0.72 : 0.72 + (Math.abs(v) - 2000) / 4000 * 0.28); for (const v of [-6000, -2000, -1000, 1000, 2000, 6000]) line(p, 2, C.ink, [726, vy(v)], [735, vy(v)]); line(p, 4, C.ink, [758, MID + (vy(s.vs_fpm) - MID) * 0.6], [727, vy(s.vs_fpm)]);
  if (Math.abs(s.vs_fpm) > 380) text(p, Math.abs(Math.round(s.vs_fpm / 50) * 50), 722, s.vs_fpm > 0 ? 132 : 470, 23);
  // heading
  clip(p, 120, 548, 470, 152, 0, () => {
    p.translate(CX, 900); p.fillStyle = C.tape; p.beginPath(); p.arc(0, 0, 306, 0, 7); p.fill();
    const h = s.heading_deg; for (let a = Math.ceil((h - 50) / 5) * 5; a <= h + 50; a += 5) { const t = (a - h - 90) * D2R, l = a % 10 ? 10 : 19, x = Math.cos(t), y = Math.sin(t); line(p, 2.5, C.ink, [x * 306, y * 306], [x * (306 - l), y * (306 - l)]); if (a % 30 === 0) { p.save(); p.rotate((a - h) * D2R); text(p, ((a + 360) % 360) / 10, 0, -268, 27); p.restore(); } }
    let b = ((s.targets.heading_deg - h + 540) % 360) - 180; b = Math.max(-46, Math.min(46, b)); p.rotate(b * D2R); p.lineWidth = 4; p.strokeStyle = C.target; p.strokeRect(-15, -318, 30, 12);
  });
  p.fillStyle = "#fff"; p.beginPath(); p.moveTo(CX, 594); p.lineTo(CX - 11, 575); p.lineTo(CX + 11, 575); p.fill(); p.fillStyle = "#000"; p.fillRect(CX - 38, 536, 76, 38); p.strokeStyle = C.ink; p.lineWidth = 2.5; p.strokeRect(CX - 38, 536, 76, 38); text(p, pad3(s.heading_deg), CX, 556, 31); text(p, pad3(s.targets.heading_deg), 72, 640, 30, C.target); text(p, "HDG", 72, 668, 20, C.mute);
}

export function eicas(s) {
  g.clearRect(0, 0, 640, 275);
  s.n1.forEach((n, i) => {
    const x = 185 + i * 270, y = 142, r = 100, a0 = 0, sweep = 1.17 * Math.PI, v = Math.max(0, Math.min(1.05, n)), out = n < 0.02, at = (f) => a0 + sweep * f, dial = out ? C.caution : C.ink;
    g.fillStyle = C.tape; g.beginPath(); g.moveTo(x, y); g.arc(x, y, r - 4, a0, at(v)); g.fill();
    g.lineWidth = 4; g.strokeStyle = dial; g.beginPath(); g.arc(x, y, r, a0, at(1)); g.stroke(); for (let f = 0; f <= 1.001; f += 0.1) { const t = at(f); line(g, 3, dial, [x + Math.cos(t) * r, y + Math.sin(t) * r], [x + Math.cos(t) * (r - 12), y + Math.sin(t) * (r - 12)]); if (Math.round(f * 10) % 2 === 0) text(g, Math.round(f * 10), x + Math.cos(t) * (r - 28), y + Math.sin(t) * (r - 28), 21, dial); }
    const lim = at(1); line(g, 6, C.warn, [x + Math.cos(lim) * (r - 14), y + Math.sin(lim) * (r - 14)], [x + Math.cos(lim) * (r + 14), y + Math.sin(lim) * (r + 14)]);
    const cmd = at(0.05 + 0.95 * Math.max(0, Math.min(1, s.throttle[i]))); if (!out) line(g, 6, C.target, [x + Math.cos(cmd) * (r + 2), y + Math.sin(cmd) * (r + 2)], [x + Math.cos(cmd) * (r + 16), y + Math.sin(cmd) * (r + 16)]);
    line(g, 5, dial, [x, y], [x + Math.cos(at(v)) * r, y + Math.sin(at(v)) * r]);
    g.fillStyle = "#000"; g.fillRect(x + 6, y - 74, 96, 46); g.strokeStyle = dial; g.lineWidth = 2.5; g.strokeRect(x + 6, y - 74, 96, 46); text(g, (Math.max(0, n) * 100).toFixed(1), x + 95, y - 50, 32, dial, "right"); if (out) text(g, "ENG OUT", x + 54, y - 94, 22, C.caution);
  });
  text(g, "THRUST %", 320, 262, 21, C.mute);
}

export function gantt(t) {
  const x0 = 140, w = 500, h = 50; k.clearRect(0, 0, 720, 250);
  t.names.forEach((n, i) => { const y = i * h + 24; k.fillStyle = "#1b2125"; k.fillRect(x0, y - 16, w, 32); text(k, n, 0, y, 23, C.ink, "left"); text(k, `${Math.round(t.load[i] * 100)}%`, 718, y, 23, C.mute, "right"); });
  for (let f = 1; f < 10; f++) line(k, 1, "#ffffff14", [x0 + f * w / 10, 6], [x0 + f * w / 10, 242]);
  for (const [a, b, i, pr] of t.runs) { k.fillStyle = pr > t.priorities[i] ? C.caution : "#cfd9dd"; k.fillRect(x0 + a / t.span_us * w, i * h + 8, Math.max((b - a) / t.span_us * w, 2), 32); }
}
