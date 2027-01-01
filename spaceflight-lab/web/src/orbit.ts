// The little orbit arithmetic the display does itself: reading between the points that the physics program computed.

export type Vec = [number, number, number];

export interface Track {
  id: string;
  name: string;
  source: "elements" | "simulated";
  points: number[][]; // x, y, z in km and km/s, TEME
  ground: Vec[]; // latitude, longitude in degrees, height in km
  sunlight: number[];
  km_from_nasa?: number[];
  trouble?: string;
}
export interface Tracks {
  start_ms: number;
  step_s: number;
  gmst: number[];
  sun: Vec[];
  rotation_known: boolean;
  objects: Track[];
}

/** The place of a moment in the lists: the point before it, and how far it is towards the next. Null outside them. */
export function locate(t: Tracks, ms: number, length = t.gmst.length): [number, number] | null {
  const x = (ms - t.start_ms) / (t.step_s * 1000);
  if (!(x >= 0) || x > length - 1) return null;
  const i = Math.min(Math.floor(x), length - 2);
  return [i, x - i];
}

/** Position by cubic Hermite interpolation: it uses the velocities too. For points a minute apart the error is under a metre. */
export function position(t: Tracks, o: Track, ms: number): Vec | null {
  const at = locate(t, ms, o.points.length);
  if (!at) return null;
  const [i, f] = at;
  const a = o.points[i]!, b = o.points[i + 1]!;
  const h = t.step_s;
  const f2 = f * f, f3 = f2 * f;
  const one = (k: number) =>
    (2 * f3 - 3 * f2 + 1) * a[k]! + (f3 - 2 * f2 + f) * h * a[k + 3]! + (3 * f2 - 2 * f3) * b[k]! + (f3 - f2) * h * b[k + 3]!;
  return [one(0), one(1), one(2)];
}

/** Velocity direction, near enough to turn a model by. */
export function heading(t: Tracks, o: Track, ms: number): Vec | null {
  const at = locate(t, ms, o.points.length);
  if (!at) return null;
  const [i, f] = at;
  const mix = (k: number) => o.points[i]![k]! * (1 - f) + o.points[i + 1]![k]! * f;
  return [mix(3), mix(4), mix(5)];
}

/** How far the Earth has turned, in radians. */
export function turn(t: Tracks, ms: number): number {
  const at = locate(t, ms) ?? [0, 0];
  const a = t.gmst[at[0]]!;
  let step = t.gmst[at[0] + 1]! - a;
  if (step < 0) step += 2 * Math.PI;
  return a + at[1] * step;
}

export function sunDirection(t: Tracks, ms: number): Vec {
  const at = locate(t, ms) ?? [0, 0];
  return t.sun[Math.round(at[0] + at[1])]!; // it moves less than 0.001 degrees a minute
}

/** Geodetic latitude and longitude in degrees and height in km (WGS 84) of a place in space above the turned Earth. */
export function below(p: Vec, earthTurn: number): { lat: number; lon: number; alt: number } {
  const A = 6378.137, F = 1 / 298.257223563, e2 = F * (2 - F), b = A * (1 - F);
  const r = Math.hypot(p[0], p[1]);
  let u = Math.atan2(p[2], r * (1 - F)), lat = 0;
  for (let i = 0; i < 2; i++) { // Bowring's method, as in the physics program
    lat = Math.atan2(p[2] + (e2 / (1 - e2)) * b * Math.sin(u) ** 3, r - e2 * A * Math.cos(u) ** 3);
    u = Math.atan2((1 - F) * Math.sin(lat), Math.cos(lat));
  }
  const s = Math.sin(lat);
  const lon = ((((Math.atan2(p[1], p[0]) - earthTurn) * 180) / Math.PI) % 360 + 540) % 360 - 180;
  return { lat: (lat * 180) / Math.PI, lon, alt: r * Math.cos(lat) + p[2] * s - A * Math.sqrt(1 - e2 * s * s) };
}

/** Latitude, longitude and height at any moment. */
export function groundPoint(t: Tracks, o: Track, ms: number): Vec | null {
  const p = position(t, o, ms);
  if (!p) return null;
  const g = below(p, turn(t, ms));
  return [g.lat, g.lon, g.alt];
}

/** Cuts a line over the map wherever it leaves one side and enters the other. */
export function splitAtDateLine(points: Vec[]): Vec[][] {
  const out: Vec[][] = [];
  let last: Vec | undefined;
  for (const p of points) {
    if (!last || Math.abs(p[1] - last[1]) > 180) out.push([]);
    out[out.length - 1]!.push(p);
    last = p;
  }
  return out;
}

/** The edge of the night, as latitudes for longitudes -180 to 180, and whether the night lies to the north of it. */
export function nightEdge(sun: { lat: number; lon: number }): { lats: number[]; north: boolean } {
  const lat = Math.abs(sun.lat) < 0.05 ? (sun.lat < 0 ? -0.05 : 0.05) : sun.lat;
  const t = Math.tan((lat * Math.PI) / 180);
  const lats = Array.from({ length: 181 }, (_, i) => (Math.atan(-Math.cos(((i * 2 - 180 - sun.lon) * Math.PI) / 180) / t) * 180) / Math.PI);
  return { lats, north: lat < 0 };
}

export function periodMs(o: Track): number {
  const p = o.points[0]!;
  const r = Math.hypot(p[0]!, p[1]!, p[2]!), v2 = p[3]! ** 2 + p[4]! ** 2 + p[5]! ** 2;
  const a = 1 / (2 / r - v2 / 398600.4418);
  return 2000 * Math.PI * Math.sqrt(a ** 3 / 398600.4418);
}
