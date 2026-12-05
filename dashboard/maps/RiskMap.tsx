import { useEffect, useMemo, useRef } from "react";
import L from "leaflet";
import { GeoJSON, MapContainer, Marker, TileLayer, Tooltip, useMap } from "react-leaflet";
import type { CurrentField, Hotspot, SegmentCollection, SegmentProps } from "../client";
import { CurrentArrows } from "./CurrentArrows";
import { CASING_COLOR, classOf, ColorBy, RISK_LABELS, RISK_RAMP, RISK_WIDTH, SELECTED_COLOR } from "./style";

type Props = {
  data: SegmentCollection;
  colorBy: ColorBy;
  breaks: number[];
  visible: (p: SegmentProps) => boolean;
  filterKey: string;
  hotspots: Hotspot[];
  focus: Hotspot | null;
  selectedId: number | null;
  onSelectSegment: (id: number) => void;
  onSelectHotspot: (h: Hotspot) => void;
  currentField: CurrentField | null;
  currentBreaks: number[];
  /** Fly to these bounds when they change (e.g. a segment picked in the sidebar list). */
  flyBounds: L.LatLngBoundsExpression | null;
};

const TUNISIA_BOUNDS: L.LatLngBoundsExpression = [
  [33.0, 8.2],
  [37.45, 11.7],
];
const NO_DATA = "#b9b9b9";
const MAX_PINS = 20; // full ranking stays in the sidebar list

function FlyTo({ focus }: { focus: Hotspot | null }) {
  const map = useMap();
  useEffect(() => {
    if (!focus) return;
    const [w, s, e, n] = focus.bbox;
    map.flyToBounds(
      [
        [s, w],
        [n, e],
      ],
      { padding: [80, 80], maxZoom: 13, duration: 0.8 },
    );
  }, [focus, map]);
  return null;
}

function FlyToBounds({ bounds }: { bounds: L.LatLngBoundsExpression | null }) {
  const map = useMap();
  useEffect(() => {
    if (bounds) map.flyToBounds(bounds, { padding: [120, 120], maxZoom: 14, duration: 0.8 });
  }, [bounds, map]);
  return null;
}

function hotspotIcon(h: Hotspot, active: boolean) {
  return L.divIcon({
    className: "",
    html: `<div class="hs-pin${active ? " active" : ""}">${h.hotspot_id}</div>`,
    iconSize: [22, 22],
    iconAnchor: [11, 11],
  });
}

export function RiskMap(p: Props) {
  const geoRef = useRef<L.GeoJSON | null>(null);
  const focusIds = useMemo(() => new Set(p.focus?.segment_ids ?? []), [p.focus]);
  const casingRef = useRef<L.GeoJSON | null>(null);
  const renderer = useMemo(() => L.canvas({ padding: 0.5, tolerance: 6 }), []);

  const style = (f?: GeoJSON.Feature<GeoJSON.Geometry, SegmentProps>): L.PathOptions => {
    if (!f) return {};
    const k = classOf(f.properties, p.colorBy, p.breaks);
    const id = f.id as number;
    const selected = id === p.selectedId;
    const inFocus = focusIds.has(id);
    return {
      color: selected ? SELECTED_COLOR : k === null ? NO_DATA : RISK_RAMP[k],
      weight: (k === null ? 2 : RISK_WIDTH[k]) + (selected ? 3 : inFocus ? 1.5 : 0),
      opacity: p.focus && !inFocus ? 0.45 : 1,
      lineCap: "round",
      lineJoin: "round",
    };
  };

  // Dark outline drawn under each line: separates the coloured classes from the
  // basemap and from each other where segments meet.
  const casing = (f?: GeoJSON.Feature<GeoJSON.Geometry, SegmentProps>): L.PathOptions => {
    if (!f) return {};
    const base = style(f);
    return {
      color: CASING_COLOR,
      weight: (base.weight ?? 2) + 2.5,
      opacity: p.focus && !focusIds.has(f.id as number) ? 0.25 : 0.7,
      lineCap: "round",
      lineJoin: "round",
    };
  };

  // Restyle in place when colour mode / selection / focus change (no remount).
  useEffect(() => {
    geoRef.current?.setStyle(style as L.StyleFunction);
    casingRef.current?.setStyle(casing as L.StyleFunction);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [p.colorBy, p.breaks, p.selectedId, focusIds]);

  return (
    <MapContainer bounds={TUNISIA_BOUNDS} preferCanvas className="map" zoomSnap={0.25} zoomControl>
      {/* Keyless light-grey basemap so the risk colours carry the map. */}
      <TileLayer
        attribution="Tiles &copy; Esri &mdash; Esri, DeLorme, NAVTEQ"
        url="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}"
        maxZoom={16}
      />
      {p.currentField && <CurrentArrows field={p.currentField} breaks={p.currentBreaks} />}
      <GeoJSON
        key={`casing|${p.filterKey}`}
        ref={casingRef}
        data={p.data}
        filter={(f) => p.visible(f.properties as SegmentProps)}
        style={casing as L.StyleFunction}
        interactive={false}
        {...({ renderer } as object)}
      />
      <GeoJSON
        key={p.filterKey}
        ref={geoRef}
        data={p.data}
        filter={(f) => p.visible(f.properties as SegmentProps)}
        style={style as L.StyleFunction}
        // Canvas with a wide hit tolerance so thin 250 m lines are easy to hover/click.
        {...({ renderer } as object)}
        onEachFeature={(f, layer) => {
          const pr = f.properties as SegmentProps;
          const cur = pr.u != null ? `<br/>Onshore current: ${pr.u.toFixed(3)} m/s` : "";
          const drift = pr.d != null ? `<br/>Onshore drift: ${pr.d.toFixed(3)} m/s` : "";
          layer.bindTooltip(
            `<b>${RISK_LABELS[pr.c]}</b> · score ${pr.s.toFixed(2)}<br/>` +
              `Beach type: ${pr.t ?? "unclassified"}${pr.pa ? " · protected" : ""}${cur}${drift}`,
            { sticky: true, className: "seg-tip" },
          );
          layer.on("click", () => p.onSelectSegment(f.id as number));
        }}
      />
      {p.hotspots.slice(0, MAX_PINS).map((h) => (
        <Marker
          key={h.hotspot_id}
          position={[h.lat, h.lon]}
          icon={hotspotIcon(h, p.focus?.hotspot_id === h.hotspot_id)}
          eventHandlers={{ click: () => p.onSelectHotspot(h) }}
        >
          <Tooltip direction="top" offset={[0, -12]}>
            Hotspot #{h.hotspot_id} · {h.length_km} km · {h.dominant_beach_type ?? "—"}
          </Tooltip>
        </Marker>
      ))}
      <FlyTo focus={p.focus} />
      <FlyToBounds bounds={p.flyBounds} />
    </MapContainer>
  );
}
