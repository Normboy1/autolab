import { execFileSync } from "node:child_process";
import { existsSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { ticks } from "../src/Chart";
import { apply, empty, MissionClock } from "../src/mission";
import { below, groundPoint, locate, nightEdge, periodMs, position, splitAtDateLine, turn, type Tracks, type Vec } from "../src/orbit";

const ROOT = new URL("../../", import.meta.url).pathname.replace(/^\/([A-Z]:)/, "$1");
const exe = process.platform === "win32" ? ".exe" : "";
const program = [process.env.SPACELAB_PROGRAM ?? "", `${ROOT}build/release/bin/spacelab${exe}`, `${ROOT}build/bin/spacelab${exe}`].find((p) => p && existsSync(p))!;
const real = (step: number): Tracks =>
  JSON.parse(execFileSync(program, ["tracks", "--elements", `${ROOT}data/snapshot/elements.json`, "--rotation", `${ROOT}data/snapshot/earth_rotation.csv`,
    "--start", "2026-12-30T00:00:00", "--minutes", "200", "--step", String(step)], { encoding: "utf8", maxBuffer: 1e8 }));

describe("between the computed points", () => {
  const coarse = real(60), fine = real(7);
  it("[VIS-001] positions are right to a metre", () => {
    let worst = 0;
    coarse.objects.forEach((o, k) => fine.objects[k]!.points.forEach((p, i) => {
      const q = position(coarse, o, fine.start_ms + i * 7000);
      if (q) worst = Math.max(worst, Math.hypot(q[0] - p[0]!, q[1] - p[1]!, q[2] - p[2]!));
    }));
    expect(worst).toBeGreaterThan(0);
    expect(worst).toBeLessThan(0.001);
  });
  it("[VIS-001] the place below is right to 50 m, across the date line too", () => {
    let worst = 0;
    coarse.objects.forEach((o, k) => fine.objects[k]!.ground.forEach((p, i) => {
      const q = groundPoint(coarse, o, fine.start_ms + i * 7000)!;
      const d = Math.abs(((q[1] - p[1] + 540) % 360) - 180) * Math.cos((p[0] * Math.PI) / 180);
      worst = Math.max(worst, 111 * Math.hypot(q[0] - p[0], d));
    }));
    expect(worst).toBeLessThan(0.05);
  });
  it("[VIS-001] the drawn Earth is turned as the physics says", () => {
    const o = coarse.objects[0]!;
    for (const i of [0, 50, 199]) {
      const p = o.points[i]!, g = below([p[0]!, p[1]!, p[2]!], turn(coarse, coarse.start_ms + i * 60000));
      expect(Math.abs(((g.lon - o.ground[i]![1] + 540) % 360) - 180)).toBeLessThan(0.001);
      expect(Math.abs(g.lat - o.ground[i]![0])).toBeLessThan(0.0002);
    }
  });
  it("[VIS-001] the Earth turns on through a full turn", () => {
    const t = { ...coarse, gmst: [6.28, 6.2843 - 2 * Math.PI] };
    expect(turn(t, t.start_ms + 30000)).toBeCloseTo(6.28215, 6);
  });
  it("knows its ends", () => {
    expect(locate(coarse, coarse.start_ms - 1)).toBeNull();
    expect(locate(coarse, coarse.start_ms + 200 * 60000)).toEqual([199, 1]);
    expect(locate(coarse, coarse.start_ms + 200 * 60000 + 1)).toBeNull();
    expect(locate(coarse, NaN)).toBeNull();
    expect(periodMs(coarse.objects[0]!) / 60000).toBeCloseTo(92.9, 0);
  });
});

describe("the map", () => {
  it("cuts lines at the date line", () => {
    const line: Vec[] = [[0, 170, 0], [1, 179, 0], [2, -178, 0], [3, -170, 0]];
    expect(splitAtDateLine(line).map((p) => p.length)).toEqual([2, 2]);
  });
  it("[VIS-001] puts the night on the side away from the Sun", () => {
    for (const sun of [{ lat: 23, lon: 10 }, { lat: -23, lon: -100 }, { lat: 0, lon: 0 }]) {
      const { lats, north } = nightEdge(sun);
      const dark = (lat: number, lon: number) => (north ? lat > lats[Math.round((lon + 180) / 2)]! : lat < lats[Math.round((lon + 180) / 2)]!);
      expect(dark(sun.lat, sun.lon)).toBe(false);
      expect(dark(-sun.lat, sun.lon + (sun.lon > 0 ? -180 : 180))).toBe(true);
      if (sun.lat > 1) expect([dark(89, 0), dark(-89, 0)]).toEqual([false, true]);
      if (sun.lat < -1) expect([dark(89, 0), dark(-89, 0)]).toEqual([true, false]);
    }
  });
});

describe("the mission", () => {
  const telemetry = (points: number[][], log: object[] = []) => ({ type: "telemetry", rate: 1, live: true, values: {}, limits: {}, silent: [], faults: {}, link: {}, points, log });
  it("[VIS-003] does not store a point or an event twice", () => {
    const e = { time_ms: 5, text: "x", level: "info", by: "ground" };
    let m = apply(empty, telemetry([[10, 1]], [e]));
    m = apply(m, telemetry([[10, 1], [20, 2]], [e, { ...e, text: "y" }]));
    expect(m.history).toEqual([[10, 1], [20, 2]]);
    expect(m.log.map((x) => x.text)).toEqual(["x", "y"]);
  });
  it("[VIS-003] forgets the old mission after a restart", () => {
    const m = apply(apply(empty, telemetry([[10, 1]])), { type: "hello", history: [], log: [], tracks: null, passes: [] });
    expect([m.history.length, m.connected]).toEqual([0, true]);
  });
  it("[VIS-003] runs a clock that follows, never goes back, and stops with the telemetry", () => {
    for (const rate of [1, 60, 600]) {
      const c = new MissionClock();
      let last = 0, now = 100;
      for (let i = 0; i < 200; i++) {
        c.told(1e12 + Math.floor(((now - 100) * rate) / 1000) * 1000, rate, now);
        for (let k = 0; k < 12; k++, now += 16.7) {
          const t = c.read(now);
          expect(t).toBeGreaterThanOrEqual(last);
          last = t;
        }
      }
      expect(Math.abs(last - 1e12 - (now - 100) * rate)).toBeLessThan(1500 + 400 * rate);
      expect(c.read(now + 60000) - last).toBeLessThanOrEqual(1400 * rate);
    }
  });
  it("chooses round numbers for an axis", () => {
    expect(ticks(0, 105)).toEqual([0, 50, 100]);
    expect(ticks(-3.2, 27)).toEqual([0, 10, 20]);
    for (let span = 0.5; span < 1000; span *= 1.07) for (const low of [-60, -0.4, 0, 13.3]) expect(ticks(low, low + span).length).toBeGreaterThanOrEqual(2);
  });
});
