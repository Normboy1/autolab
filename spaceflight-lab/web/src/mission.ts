// The connection to the ground station, and what it has told us.
import { useSyncExternalStore } from "react";
import type { Tracks } from "./orbit";

export type Level = "ok" | "yellow" | "red";
export interface Field {
  id: string;
  packet: string;
  unit: string;
  text: string;
  decimals?: number;
  limits?: number[];
  names?: string[];
}
export interface Entry {
  time_ms: number;
  level: "info" | "warning" | "critical";
  text: string;
  by: "spacecraft" | "ground" | "laboratory";
}
export interface Pass {
  object: string;
  name: string;
  station: string;
  rise_ms: number;
  set_ms: number;
  max_elevation: number;
}
export interface Source {
  title: string;
  kind: string;
  text: string;
  copy: string;
  when: string;
  problem: string | null;
  url: string;
}
export interface Mission {
  connected: boolean;
  spacecraft: { name: string; text: string };
  fields: Record<string, Field>;
  faultNames: Record<string, string>;
  sources: Source[];
  stations: { name: string; lat: number; lon: number }[];
  rates: number[];
  historyFields: string[];
  history: number[][];
  log: Entry[];
  tracks: Tracks | null;
  passes: Pass[];
  rate: number;
  live: boolean;
  values: Record<string, number>;
  limits: Record<string, Level>;
  silent: string[];
  faults: Record<string, boolean>;
  link: { received: number; damaged: number; lost: number };
}

const HISTORY = 1200;
export const empty: Mission = {
  connected: false, spacecraft: { name: "", text: "" }, fields: {}, faultNames: {}, sources: [], stations: [], rates: [], historyFields: [], history: [],
  log: [], tracks: null, passes: [], rate: 1, live: false, values: {}, limits: {}, silent: [], faults: {}, link: { received: 0, damaged: 0, lost: 0 },
};

/** The mission after one more message. */
export function apply(m: Mission, message: any): Mission {
  switch (message.type) {
    case "hello":
      return { ...empty, connected: true, spacecraft: message.spacecraft, fields: message.fields, faultNames: message.faults, sources: message.sources,
        stations: message.stations, rates: message.rates, historyFields: message.history_fields, history: message.history, log: message.log,
        tracks: message.tracks, passes: message.passes };
    case "tracks":
      return { ...m, tracks: message };
    case "passes":
      return { ...m, passes: message.passes };
    case "telemetry": {
      // A new display gets the history in "hello" and may then be sent its last points again.
      const last = m.history.at(-1)?.[0] ?? 0;
      const points = message.points.filter((p: number[]) => p[0]! > last);
      const known = new Set(m.log.slice(-50).map((e) => `${e.time_ms} ${e.text}`));
      const log = message.log.filter((e: Entry) => !known.has(`${e.time_ms} ${e.text}`));
      return { ...m, rate: message.rate, live: message.live, values: message.values, limits: message.limits, silent: message.silent, faults: message.faults,
        link: message.link, history: points.length ? [...m.history, ...points].slice(-HISTORY) : m.history, log: log.length ? [...m.log, ...log].slice(-200) : m.log };
    }
    default:
      return m;
  }
}

/** The mission time between messages. It follows the telemetry smoothly and never runs backwards, except after a restart. */
export class MissionClock {
  private ms = 0;
  private at = 0;
  private rate = 0;
  private speed = 0;
  told(ms: number, rate: number, now: number) {
    const mine = this.read(now), off = ms - mine;
    // Packets come once a simulated second and messages five times a second, so being a little off is normal: run up to a third faster or
    // slower until it is gone. A large difference is a jump: a restart, or a computer that slept.
    const jump = this.at === 0 || Math.abs(off) > 1500 + 600 * Math.max(rate, this.rate);
    this.ms = jump ? ms : mine;
    this.at = now;
    this.rate = rate;
    this.speed = jump ? rate : rate * (1 + Math.max(-0.33, Math.min(0.33, off / (3000 * Math.max(rate, 1)))));
  }
  read(now: number): number {
    return this.ms + Math.min(now - this.at, 1000) * this.speed; // if messages stop, so does the clock
  }
  reset() {
    this.at = 0;
  }
}

export const clock = new MissionClock();
let mission = empty;
let socket: WebSocket | null = null;
const watchers = new Set<() => void>();

function set(next: Mission) {
  mission = next;
  watchers.forEach((w) => w());
}
export function command(c: object) {
  if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify(c));
}
export function connect() {
  const s = new WebSocket(`ws://${location.host}/socket`);
  socket = s;
  s.onmessage = (e) => {
    const message = JSON.parse(e.data);
    if (message.type === "hello") clock.reset();
    if (message.type === "telemetry" && message.time_ms) clock.told(message.time_ms, message.rate, performance.now());
    set(apply(mission, message));
  };
  s.onclose = () => {
    set({ ...mission, connected: false });
    setTimeout(connect, 1500);
  };
}
export const useMission = () => useSyncExternalStore((w) => (watchers.add(w), () => watchers.delete(w)), () => mission);
export const current = () => mission;
