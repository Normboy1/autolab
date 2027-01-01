import { useEffect, useRef } from "react";
import { OBJECT_COLOR, SHORT } from "./look";
import { clock, current } from "./mission";
import { below, groundPoint, nightEdge, splitAtDateLine, sunDirection, turn, type Vec } from "./orbit";

/** The map: where each satellite is, where it will be in the next 95 minutes, and where it is night. */
export function GroundTrack({ target }: { target: string }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const wanted = useRef(target);
  wanted.current = target;
  useEffect(() => {
    const canvas = ref.current!, g = canvas.getContext("2d")!;
    const image = new Image();
    image.src = "/img/earth_day.jpg";
    const draw = () => {
      const ratio = Math.min(devicePixelRatio, 2), w = canvas.clientWidth, h = canvas.clientHeight;
      if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) {
        canvas.width = Math.round(w * ratio);
        canvas.height = Math.round(h * ratio);
      }
      g.setTransform(ratio, 0, 0, ratio, 0, 0);
      const x = (lon: number) => ((lon + 180) / 360) * w, y = (lat: number) => ((90 - lat) / 180) * h;
      g.globalAlpha = 0.75;
      if (image.complete) g.drawImage(image, 0, 0, w, h);
      g.globalAlpha = 1;
      const { tracks: t, stations } = current();
      if (!t) return;
      const ms = clock.read(performance.now());
      const night = nightEdge(below(sunDirection(t, ms).map((v) => v * 1.496e8) as Vec, turn(t, ms)));
      g.beginPath();
      g.moveTo(0, night.north ? 0 : h);
      night.lats.forEach((lat, i) => g.lineTo((i / 180) * w, y(lat)));
      g.lineTo(w, night.north ? 0 : h);
      g.closePath();
      g.fillStyle = "rgba(3, 6, 14, 0.62)";
      g.fill();
      g.font = "11px system-ui, sans-serif";
      for (const s of stations) {
        g.fillStyle = "#e8ebf0";
        g.fillRect(x(s.lon) - 2, y(s.lat) - 2, 4, 4);
      }
      const chosen = wanted.current || "25544";
      for (const o of t.objects) {
        const color = OBJECT_COLOR[o.id] ?? "#ddd", at = groundPoint(t, o, ms);
        if (!at) continue;
        const ahead: Vec[] = [];
        for (let k = 0; k <= 95; k++) {
          const p = groundPoint(t, o, ms + k * 60_000);
          if (p) ahead.push(p);
        }
        g.strokeStyle = color;
        g.lineWidth = o.id === chosen ? 2 : 1;
        g.globalAlpha = o.id === chosen ? 1 : 0.45;
        for (const part of splitAtDateLine(ahead)) {
          g.beginPath();
          part.forEach((p, i) => (i ? g.lineTo(x(p[1]), y(p[0])) : g.moveTo(x(p[1]), y(p[0]))));
          g.stroke();
        }
        g.globalAlpha = 1;
        g.beginPath();
        g.arc(x(at[1]), y(at[0]), 5, 0, 7);
        g.fillStyle = color;
        g.fill();
        g.lineWidth = 2;
        g.strokeStyle = "#0b0e14";
        g.stroke();
        const name = SHORT[o.id] ?? o.name, wide = g.measureText(name).width;
        const left = x(at[1]) + 9 + wide > w ? x(at[1]) - 9 - wide : x(at[1]) + 9;
        g.lineWidth = 3;
        g.strokeText(name, left, y(at[0]) + 4);
        g.fillStyle = "#fff";
        g.fillText(name, left, y(at[0]) + 4);
      }
    };
    const timer = setInterval(draw, 100);
    return () => clearInterval(timer);
  }, []);
  return <canvas className="map" ref={ref} role="img" aria-label="World map with the ground tracks of the satellites, the ground stations and the night" />;
}
