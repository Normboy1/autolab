import { useState } from "react";
import { hour, time } from "./look";

export interface Line {
  label: string;
  color: string;
  values: number[];
}
const W = 320, H = 118, L = 34, R = 6, T = 8, B = 16;

/** Round numbers for an axis that spans low to high. */
export function ticks(low: number, high: number, about = 4): number[] {
  const raw = (high - low) / about, size = 10 ** Math.floor(Math.log10(raw));
  const steps = [0.5, 1, 2, 5, 10].map((k) => k * size), first = steps.findIndex((s) => s >= raw);
  let out: number[] = [];
  for (let i = first; i >= 0 && out.length < 2; i--) { // a finer step if the rounder one gives a single line
    const step = steps[i]!;
    out = [];
    for (let v = Math.ceil(low / step - 1e-9) * step; v <= high + 1e-9 * step; v += step) out.push(Math.round(v * 1e6) / 1e6 || 0);
  }
  return out;
}

export function Chart({ title, unit, times, lines, sunlight, range, limit }: {
  title: string; unit: string; times: number[]; lines: Line[]; sunlight: number[]; range?: [number, number]; limit?: { value: number; text: string };
}) {
  const [hover, setHover] = useState<number | null>(null);
  const enough = times.length > 1;
  const t0 = times[0] ?? 0, t1 = times.at(-1) ?? 1;
  const all = lines.flatMap((l) => l.values);
  let [low, high] = range ?? [Math.min(...all), Math.max(...all)];
  if (!range) {
    const pad = Math.max((high - low) * 0.1, 1);
    low -= pad;
    high += pad;
  }
  const x = (t: number) => L + ((t - t0) / Math.max(t1 - t0, 1)) * (W - L - R), y = (v: number) => T + ((high - v) / (high - low)) * (H - T - B);
  const at = hover === null ? times.length - 1 : Math.min(hover, times.length - 1);
  const dark: [number, number][] = [];
  sunlight.forEach((s, i) => {
    if (s < 0.5) {
      const last = dark.at(-1);
      if (last && last[1] === i - 1) last[1] = i;
      else dark.push([i, i]);
    }
  });
  const move = (e: React.PointerEvent<SVGSVGElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    const t = t0 + ((((e.clientX - box.left) / box.width) * W - L) / (W - L - R)) * (t1 - t0);
    let best = 0;
    times.forEach((v, i) => (Math.abs(v - t) < Math.abs(times[best]! - t) ? (best = i) : 0));
    setHover(best);
  };
  return (
    <figure className="chart">
      <figcaption>
        <b>{title}</b>
        {enough && lines.map((l) => (
          <span key={l.label}>
            <i style={{ background: l.color }} />
            {lines.length > 1 && `${l.label} `}
            <em>{l.values[at]?.toFixed(unit === "V" ? 1 : 0)} {unit}</em>
          </span>
        ))}
        {enough && hover !== null && <span className="when">{time(times[at]!)}</span>}
      </figcaption>
      {enough ? (
        <svg viewBox={`0 0 ${W} ${H}`} onPointerMove={move} onPointerLeave={() => setHover(null)} role="img" aria-label={`${title} over time, in ${unit}`}>
          {dark.map(([a, b]) => <rect key={a} x={x(times[a]!)} width={Math.max(1, x(times[b]!) - x(times[a]!))} y={T} height={H - T - B} className="shade" />)}
          {ticks(low, high).map((v) => (
            <g key={v}>
              <line x1={L} x2={W - R} y1={y(v)} y2={y(v)} className="grid" />
              <text x={L - 5} y={y(v) + 3} textAnchor="end">{v}</text>
            </g>
          ))}
          {limit && limit.value > low && limit.value < high && <line x1={L} x2={W - R} y1={y(limit.value)} y2={y(limit.value)} className="limit" />}
          {limit && limit.value > low && limit.value < high && <text x={W - R} y={y(limit.value) + 10} textAnchor="end">{limit.text}</text>}
          {lines.map((l) => <polyline key={l.label} points={l.values.map((v, i) => `${x(times[i]!).toFixed(1)},${y(v).toFixed(1)}`).join(" ")} stroke={l.color} />)}
          <text x={L} y={H - 3}>{hour(t0)}</text>
          <text x={W - R} y={H - 3} textAnchor="end">{hour(t1)}</text>
          {hover !== null && <line x1={x(times[at]!)} x2={x(times[at]!)} y1={T} y2={H - B} className="cross" />}
          {hover !== null && lines.map((l) => <circle key={l.label} cx={x(times[at]!)} cy={y(l.values[at]!)} r={4} fill={l.color} />)}
        </svg>
      ) : <p className="empty">Collecting data</p>}
    </figure>
  );
}
