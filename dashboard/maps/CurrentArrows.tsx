import { useEffect } from "react";
import L from "leaflet";
import { useMap } from "react-leaflet";
import type { CurrentField } from "../client";
import { CURRENT_RAMP, speedClass } from "./style";

/**
 * Real Copernicus surface-current vectors drawn as arrows (direction the water flows
 * TOWARDS, oceanographic convention). Arrow length and colour both scale with speed.
 */
export function CurrentArrows({ field, breaks }: { field: CurrentField; breaks: number[] }) {
  const map = useMap();

  useEffect(() => {
    const renderer = L.canvas({ padding: 0.5 });
    const group = L.layerGroup();
    // The 95th-percentile speed is drawn ~0.9 grid cells long.
    const scale = (0.9 * field.grid_step_deg) / Math.max(field.speed_p95, 1e-6);

    for (const [lon, lat, u, v] of field.points) {
      const speed = Math.hypot(u, v);
      if (!Number.isFinite(speed) || speed === 0) continue;
      const len = Math.min(speed, field.speed_p95 * 1.5) * scale;
      const coslat = Math.cos((lat * Math.PI) / 180);
      const ux = u / speed;
      const vy = v / speed;
      // Arrow centred on the grid cell.
      const x0 = lon - (ux * len) / 2 / coslat;
      const y0 = lat - (vy * len) / 2;
      const x1 = lon + (ux * len) / 2 / coslat;
      const y1 = lat + (vy * len) / 2;
      const head = len * 0.35;
      const a = Math.atan2(vy, ux);
      const h1: [number, number] = [y1 - head * Math.sin(a - 0.45), x1 - (head * Math.cos(a - 0.45)) / coslat];
      const h2: [number, number] = [y1 - head * Math.sin(a + 0.45), x1 - (head * Math.cos(a + 0.45)) / coslat];
      const k = speedClass(speed, breaks);
      const line = L.polyline(
        [
          [
            [y0, x0],
            [y1, x1],
          ],
          [h1, [y1, x1], h2],
        ],
        { renderer, color: CURRENT_RAMP[k], weight: 1.6, opacity: 0.9, interactive: true },
      );
      const toDeg = ((Math.atan2(u, v) * 180) / Math.PI + 360) % 360;
      line.bindTooltip(
        `<b>Surface current</b> (Copernicus)<br/>${speed.toFixed(3)} m/s towards ${toDeg.toFixed(0)}°` +
          `<br/>u ${u.toFixed(3)} · v ${v.toFixed(3)} m/s`,
        { sticky: true, className: "seg-tip" },
      );
      group.addLayer(line);
    }
    group.addTo(map);
    return () => {
      group.remove();
    };
  }, [field, breaks, map]);

  return null;
}
