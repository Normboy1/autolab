import { useEffect, useState } from "react";
import { Chart } from "./Chart";
import { GroundTrack } from "./GroundTrack";
import { OBJECT_COLOR, SHORT, hour, time } from "./look";
import { clock, command, useMission, type Entry, type Field, type Mission } from "./mission";
import { groundPoint, locate, type Tracks } from "./orbit";
import { Scene } from "./Scene";

const RATE_TEXT: Record<number, string> = { 0: "Pause", 1: "1×", 10: "10×", 60: "60×", 600: "600×" };
const PACKETS: [string, string][] = [["power", "Power"], ["thermal", "Heat"], ["status", "Status"]];
const STATE_TEXT = { ok: "", yellow: "▲ watch", red: "■ limit" };

const Kind = ({ kind }: { kind: "published" | "computed" | "simulated" }) => <span className={`kind ${kind}`}>{kind}</span>;

function Clock() {
  const [, tick] = useState(0);
  useEffect(() => {
    const t = setInterval(() => tick((n) => n + 1), 200);
    return () => clearInterval(t);
  }, []);
  const ms = clock.read(performance.now());
  return <time>{ms > 1e9 ? new Date(ms).toISOString().slice(0, 19).replace("T", "  ") : "waiting"} <small>UTC</small></time>;
}

function show(f: Field, v: number | undefined): string {
  if (v === undefined) return "–";
  return f.names ? (f.names[v] ?? String(v)) : v.toFixed(f.decimals ?? 0);
}

function Telemetry({ m }: { m: Mission }) {
  return (
    <section>
      <h2>{m.spacecraft.name} telemetry <Kind kind="simulated" /></h2>
      {PACKETS.map(([packet, title]) => (
        <table key={packet} className={m.silent.includes(packet) ? "stale" : ""}>
          <caption>{title}{m.silent.includes(packet) && " (no data)"}</caption>
          <tbody>
            {Object.values(m.fields).filter((f) => f.packet === packet && f.id !== "findings").map((f) => {
              const state = m.limits[f.id] ?? "ok";
              return (
                <tr key={f.id} className={state} title={f.limits && !f.names ? `Watch outside ${f.limits[1]} to ${f.limits[2]}, limit ${f.limits[0]} to ${f.limits[3]} ${f.unit}` : undefined}>
                  <th scope="row">{f.text}</th>
                  <td className="state">{STATE_TEXT[state]}</td>
                  <td>{show(f, m.values[f.id])}</td>
                  <td className="unit">{f.unit}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      ))}
      <p className="note">
        {m.link.received.toLocaleString("en")} packets received, {m.link.damaged.toLocaleString("en")} damaged and refused, {m.link.lost.toLocaleString("en")} missing
      </p>
    </section>
  );
}

function Objects({ tracks, target, pick }: { tracks: Tracks | null; target: string; pick: (id: string) => void }) {
  const ms = clock.read(performance.now());
  const at = tracks && locate(tracks, ms);
  const iss = tracks?.objects.find((o) => o.id === "25544");
  const apart = at && iss?.km_from_nasa?.[at[0]];
  return (
    <section>
      <h2>In orbit</h2>
      <table className="objects">
        <thead><tr><th>Object</th><th>Latitude</th><th>Longitude</th><th>Height</th><th>Sun</th></tr></thead>
        <tbody>
          {tracks?.objects.map((o) => {
            const g = groundPoint(tracks, o, ms), i = at?.[0] ?? 0;
            return (
              <tr key={o.id} className={o.id === target ? "chosen" : ""}>
                <th scope="row">
                  <button onClick={() => pick(o.id === target ? "" : o.id)}><i style={{ background: OBJECT_COLOR[o.id] }} />{SHORT[o.id] ?? o.name}</button>
                  <Kind kind={o.source === "simulated" ? "simulated" : "computed"} />
                </th>
                {g ? <><td>{g[0].toFixed(1)}°</td><td>{g[1].toFixed(1)}°</td><td>{g[2].toFixed(0)} km</td><td>{o.sunlight[i]! > 0.5 ? "light" : "shadow"}</td></>
                  : <td colSpan={4}>{o.trouble ?? "no position"}</td>}
              </tr>
            );
          })}
        </tbody>
      </table>
      <p className="check">
        {typeof apart === "number"
          ? <>The computed space station is <b>{apart.toFixed(2)} km</b> from the trajectory NASA publishes <Kind kind="published" /></>
          : "NASA's trajectory of the space station cannot be used for this time, so the computed position is not checked."}
      </p>
    </section>
  );
}

function Log({ log }: { log: Entry[] }) {
  return (
    <section className="log">
      <h2>Events</h2>
      <ol>
        {log.toReversed().map((e, i) => (
          <li key={`${e.time_ms}${e.text}${i}`} className={e.level}>
            <time>{time(e.time_ms)}</time><span className="level">{{ info: "", warning: "▲", critical: "■" }[e.level]}</span><span>{e.text}</span><small>{e.by}</small>
          </li>
        ))}
        {!log.length && <li className="info"><span>Nothing to report</span></li>}
      </ol>
    </section>
  );
}

function Charts({ m }: { m: Mission }) {
  const col = (id: string) => {
    const i = m.historyFields.indexOf(id) + 1;
    return m.history.map((r) => r[i]!);
  };
  const common = { times: m.history.map((r) => r[0]!), sunlight: col("sunlight") };
  const low = (id: string, text: string) => ({ value: m.fields[id]?.limits?.[1] ?? NaN, text });
  return (
    <section className="charts">
      <h2>{m.spacecraft.name}, last three hours <Kind kind="simulated" /> <small>shaded: in the Earth's shadow</small></h2>
      <div>
        <Chart title="Battery charge" unit="%" {...common} range={[0, 105]} limit={low("battery_soc", "watch below")} lines={[{ label: "Charge", color: "#3987e5", values: col("battery_soc") }]} />
        <Chart title="Power" unit="W" {...common} range={[0, 720]} lines={[{ label: "Array", color: "#c98500", values: col("array_w") }, { label: "Used", color: "#3987e5", values: col("load_w") }]} />
        <Chart title="Temperature" unit="°C" {...common} limit={low("t_battery", "watch battery below")}
          lines={[{ label: "Battery", color: "#3987e5", values: col("t_battery") }, { label: "Avionics", color: "#c98500", values: col("t_avionics") }, { label: "Structure", color: "#199e70", values: col("t_structure") }]} />
        <Chart title="Solar array temperature" unit="°C" {...common} lines={[{ label: "Array", color: "#c98500", values: col("t_array") }]} />
      </div>
    </section>
  );
}

function Faults({ m }: { m: Mission }) {
  return (
    <section>
      <h2>Cause a fault <Kind kind="simulated" /></h2>
      <div className="faults">
        {Object.entries(m.faultNames).map(([name, text]) => (
          <label key={name}><input type="checkbox" checked={!!m.faults[name]} onChange={(e) => command({ cmd: "fault", name, on: e.target.checked })} />{text}</label>
        ))}
      </div>
    </section>
  );
}

function Passes({ m }: { m: Mission }) {
  const now = clock.read(performance.now());
  const next = m.passes.filter((p) => p.set_ms > now).slice(0, 9);
  return (
    <section>
      <h2>Next passes over ground stations <Kind kind="computed" /></h2>
      <table className="passes">
        <thead><tr><th>Rises</th><th>Sets</th><th>Object</th><th>Station</th><th>Highest</th></tr></thead>
        <tbody>
          {next.map((p) => (
            <tr key={`${p.object}${p.station}${p.rise_ms}`} className={p.rise_ms <= now ? "chosen" : ""}>
              <td>{p.rise_ms <= now ? "now" : hour(p.rise_ms)}</td><td>{hour(p.set_ms)}</td><td><i style={{ background: OBJECT_COLOR[p.object] }} />{SHORT[p.object] ?? p.name}</td>
              <td>{p.station.split(",")[0]}</td><td>{p.max_elevation.toFixed(0)}°</td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}

function Sources({ m }: { m: Mission }) {
  return (
    <section className="sources">
      <h2>Where the numbers come from</h2>
      <dl>
        {m.sources.map((s) => (
          <div key={s.title}><dt>{s.title} <Kind kind="published" /></dt><dd>{s.text} <span>Copy {s.copy} {s.when.slice(0, 16).replace("T", " ")} UTC.{s.problem && ` ${s.problem}.`}</span></dd></div>
        ))}
        <div><dt>Positions and passes <Kind kind="computed" /></dt><dd>Computed here from the published data.</dd></div>
        <div><dt>{m.spacecraft.name} <Kind kind="simulated" /></dt><dd>A satellite that does not exist. No telemetry on this page comes from a real spacecraft.</dd></div>
        <div><dt>Pictures and models</dt><dd>NASA Blue Marble, Black Marble and 3D Resources. Where Hubble is looking is not known here; it is drawn pointing away from the Earth.</dd></div>
      </dl>
    </section>
  );
}

export function App() {
  const m = useMission();
  const [target, pick] = useState("");
  const outside = Object.values(m.limits).filter((s) => s !== "ok").length;
  const faults = (m.values.findings ?? 0).toString(2).replaceAll("0", "").length;
  const wrong = [faults && `${faults} fault${faults > 1 ? "s" : ""} found by the spacecraft`, outside && `${outside} value${outside > 1 ? "s" : ""} outside limits`].filter(Boolean);
  return (
    <>
      <header>
        <h1>Spaceflight Laboratory</h1>
        <Clock />
        <span className={`badge ${m.connected ? (m.live ? "live" : "sim") : "off"}`}>{m.connected ? (m.live ? "Live time" : "Simulated time") : "Not connected"}</span>
        <div className="rates" role="group" aria-label="Speed of time">
          {m.rates.map((r) => <button key={r} aria-pressed={m.rate === r} onClick={() => command({ cmd: "rate", value: r })}>{RATE_TEXT[r]}</button>)}
          <button onClick={() => command({ cmd: "now" })}>Restart</button>
        </div>
        <span className={`health ${wrong.length ? "bad" : m.values.bus_v ? "good" : ""}`}>{wrong.length ? `▲ ${wrong.join(", ")}` : m.values.bus_v ? "● No faults found, all values within limits" : "Waiting for telemetry"}</span>
      </header>
      <main>
        <div className="left">
          <div className="view">
            <Scene target={target} onPick={pick} />
            <div className="views" role="group" aria-label="What the camera looks at">
              {[["", "Earth"], ["25544", "Space station"], ["20580", "Hubble"], ["labsat", "LabSat-1"]].map(([id, text]) => (
                <button key={id} aria-pressed={target === id} onClick={() => pick(id!)}>{text}</button>
              ))}
            </div>
          </div>
          <Charts m={m} />
          <div className="pair"><GroundTrack target={target} /><Passes m={m} /></div>
          <Sources m={m} />
        </div>
        <div className="right">
          <Objects tracks={m.tracks} target={target} pick={pick} />
          <Log log={m.log} />
          <Faults m={m} />
          <Telemetry m={m} />
        </div>
      </main>
    </>
  );
}
