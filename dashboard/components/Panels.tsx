import { useState } from "react";
import type { CurrentField, Hotspot, Meta, SegmentCollection, SegmentDetail, SegmentProps, Stats } from "../client";
import { ColorBy, COLOR_BY_LABEL, CURRENT_RAMP, RISK_LABELS, RISK_RAMP, RISK_WIDTH } from "../maps/style";

const fmt = (v: number, d = 1) => v.toLocaleString("en-US", { maximumFractionDigits: d });
const pct = (v: number | null | undefined) => (v == null ? "—" : `${Math.round(v * 100)}%`);

export function KpiCards({ stats }: { stats: Stats | null }) {
  const tiles = [
    { label: "Coast analysed", value: stats ? `${fmt(stats.coast_km, 0)} km` : "…" },
    { label: "High + very high risk", value: stats ? `${fmt(stats.km_high_or_very_high, 0)} km` : "…" },
    { label: "Hotspot zones", value: stats ? fmt(stats.n_hotspots, 0) : "…" },
    { label: "Protected coast at high risk", value: stats ? pct(stats.protected_high_share) : "…" },
  ];
  return (
    <div className="kpis">
      {tiles.map((t) => (
        <div className="kpi" key={t.label}>
          <div className="kpi-label">{t.label}</div>
          <div className="kpi-value">{t.value}</div>
        </div>
      ))}
    </div>
  );
}

export function Legend({ colorBy, breaks }: { colorBy: ColorBy; breaks: number[] }) {
  const labels =
    colorBy === "risk"
      ? RISK_LABELS
      : RISK_RAMP.map((_, k) => {
          const lo = k === 0 ? null : breaks[k - 1];
          const hi = k === 4 ? null : breaks[k];
          const f = (x: number) => (colorBy === "priority" ? x.toFixed(2) : x.toFixed(3));
          if (lo == null && hi != null) return hi <= 0 && colorBy !== "priority" ? "0 (no onshore flow)" : `≤ ${f(hi)}`;
          if (hi == null && lo != null) return `> ${f(lo)}`;
          return lo != null && hi != null ? `${f(lo)} – ${f(hi)}` : "";
        });
  return (
    <div className="legend">
      <div className="legend-title">{COLOR_BY_LABEL[colorBy]}</div>
      {RISK_RAMP.map((c, k) => (
        <div className="legend-row" key={c}>
          <svg width="28" height="10" aria-hidden>
            <line x1="2" y1="5" x2="26" y2="5" stroke={c} strokeWidth={RISK_WIDTH[k]} strokeLinecap="round" />
          </svg>
          <span>{labels[k]}</span>
        </div>
      ))}
      <div className="legend-row">
        <svg width="28" height="10" aria-hidden>
          <line x1="2" y1="5" x2="26" y2="5" stroke="#b9b9b9" strokeWidth={1.5} strokeLinecap="round" />
        </svg>
        <span>No data</span>
      </div>
      <div className="legend-note">
        {colorBy === "risk" || colorBy === "priority" ? (
          <>
            Relative ranking across segments — <b>not a probability</b>.
          </>
        ) : (
          "Mean of the positive (towards-coast) component; quintile classes."
        )}
      </div>
    </div>
  );
}

export function CurrentLegend({ field, breaks }: { field: CurrentField; breaks: number[] }) {
  const lab = (k: number) =>
    k === 0 ? `≤ ${breaks[0].toFixed(2)}` : k === 4 ? `> ${breaks[3].toFixed(2)}` : `${breaks[k - 1].toFixed(2)} – ${breaks[k].toFixed(2)}`;
  return (
    <div className="legend legend-currents">
      <div className="legend-title">Surface current speed (m/s)</div>
      {CURRENT_RAMP.map((c, k) => (
        <div className="legend-row" key={c}>
          <svg width="28" height="10" aria-hidden>
            <line x1="3" y1="5" x2="23" y2="5" stroke={c} strokeWidth={1.8} />
            <polyline points="18,1.5 24,5 18,8.5" fill="none" stroke={c} strokeWidth={1.8} />
          </svg>
          <span>{lab(k)}</span>
        </div>
      ))}
      <div className="legend-note">
        Copernicus Marine · <code>{field.dataset_id}</code>
        <br />
        {field.mode === "live" ? (
          <>
            <b>live</b> · mean of last 24 h, {field.period[0]} → {field.period[1]} UTC
          </>
        ) : (
          <>
            mean {field.period[0]} → {field.period[1]}
          </>
        )}{" "}
        · {field.n_vectors} vectors · arrows point where water flows
      </div>
    </div>
  );
}

export function HotspotList({
  hotspots,
  active,
  onSelect,
}: {
  hotspots: Hotspot[];
  active: Hotspot | null;
  onSelect: (h: Hotspot | null) => void;
}) {
  if (!hotspots.length) return <p className="muted">No hotspot zones with the current data.</p>;
  return (
    <ol className="hotspots">
      {hotspots.map((h) => {
        const on = active?.hotspot_id === h.hotspot_id;
        return (
          <li key={h.hotspot_id}>
            <button className={`hs-item${on ? " on" : ""}`} onClick={() => onSelect(on ? null : h)}>
              <span className="hs-rank">{h.hotspot_id}</span>
              <span className="hs-body">
                <span className="hs-title">
                  {h.length_km} km · {h.dominant_beach_type ?? "unclassified"}
                  {h.protected_share > 0 && <span className="tag green">protected {pct(h.protected_share)}</span>}
                </span>
                <span className="hs-sub">
                  risk {h.mean_risk_score.toFixed(2)} · priority {h.mean_priority_score.toFixed(2)}
                  {h.drift_onshore_mean != null
                    ? ` · drift ${h.drift_onshore_mean.toFixed(3)} m/s`
                    : h.current_onshore_mean != null && ` · onshore current ${h.current_onshore_mean.toFixed(3)} m/s`}
                </span>
                <span className="meter" aria-hidden>
                  <span style={{ width: `${Math.round(h.mean_priority_score * 100)}%` }} />
                </span>
              </span>
            </button>
          </li>
        );
      })}
    </ol>
  );
}

const DETAIL_GROUPS: { title: string; keys: [string, string, string?][] }[] = [
  {
    title: "Predicted risk (Stage 1)",
    keys: [
      ["risk_category", "Risk category"],
      ["risk_score", "Risk score", "0–1"],
      ["priority_score", "Priority score", "0–1"],
      ["land_pressure", "Land-based pressure proxy", "0–1"],
    ],
  },
  {
    title: "Coast",
    keys: [
      ["type", "Beach type"],
      ["protected_area", "Protected area"],
      ["length", "Length", "m"],
      ["mid_lat", "Latitude"],
      ["mid_lon", "Longitude"],
    ],
  },
  {
    title: "Transport indicators",
    keys: [
      ["drift_onshore_mean", "Onshore drift (mean)", "m/s"],
      ["drift_onshore_freq", "Onshore drift frequency", "share"],
      ["current_onshore_mean", "Onshore current (mean)", "m/s"],
      ["current_onshore_freq", "Onshore current frequency", "share"],
      ["current_onshore_signed_mean", "Net cross-shore current (+ onshore)", "m/s"],
      ["current_speed_mean", "Current speed (mean)", "m/s"],
      ["current_to_deg_mean", "Current flows towards (mean vector)", "°"],
      ["wind_onshore_mean", "Onshore wind (mean)", "m/s"],
      ["wind_from_deg_mean", "Wind from (mean vector)", "°"],
      ["current_sample_method", "Current sampling"],
      ["current_sample_dist_km", "Distance to sea cell", "km"],
    ],
  },
];

function show(v: unknown, key: string): string {
  if (v === null || v === undefined) return "—";
  if (key === "protected_area") return v ? "Yes" : "No";
  if (typeof v === "number") return Math.abs(v) >= 100 ? fmt(v, 0) : fmt(v, 3);
  return String(v);
}

export function SegmentPanel({ seg, onClose }: { seg: SegmentDetail | null; onClose: () => void }) {
  if (!seg) return null;
  const k = RISK_LABELS.indexOf(String(seg.risk_category));
  return (
    <aside className="detail">
      <header>
        <div>
          <div className="eyebrow">Segment #{seg.segment_id}</div>
          <h3>
            <span className="swatch" style={{ background: RISK_RAMP[k] }} /> {seg.risk_category} risk
          </h3>
        </div>
        <button className="icon-btn" onClick={onClose} aria-label="Close">
          ×
        </button>
      </header>
      {DETAIL_GROUPS.map((g) => {
        const rows = g.keys.filter(([key]) => key in seg);
        if (!rows.length) return null;
        return (
          <section key={g.title}>
            <h4>{g.title}</h4>
            <dl>
              {rows.map(([key, label, unit]) => (
                <div key={key}>
                  <dt>{label}</dt>
                  <dd>
                    {show(seg[key], key)}
                    {unit && seg[key] != null && <span className="unit"> {unit}</span>}
                  </dd>
                </div>
              ))}
            </dl>
          </section>
        );
      })}
      <button className="btn" disabled title="Stage 2 inspection page — coming next">
        Send to inspection
      </button>
    </aside>
  );
}

export function DataBadge({ meta }: { meta: Meta | null }) {
  if (!meta) return null;
  return (
    <div className="badges">
      <span className="badge">model {meta.model_version}</span>
      {meta.data_period && (
        <span className="badge">
          data {meta.data_period[0]} → {meta.data_period[1]}
        </span>
      )}
      <span className={`badge ${meta.currents_available ? "ok" : "warn"}`}>
        {meta.currents_available ? "✓ currents: Copernicus Marine" : "⚠ currents not loaded"}
      </span>
      <span
        className={`badge ${meta.wind_available ? "ok" : "warn"}`}
        title={meta.wind_available ? meta.wind_dataset ?? "" : "No wind in this run; score uses onshore current instead of drift"}
      >
        {meta.wind_available
          ? `✓ wind: ${meta.wind_dataset?.startsWith("open-meteo") ? "Open-Meteo" : "ERA5 (CDS)"}`
          : "⚠ wind not loaded"}
      </span>
    </div>
  );
}

type SegFeature = GeoJSON.Feature<GeoJSON.Geometry, SegmentProps>;
const PAGE = 100;

/** Every visible segment, sorted by decreasing risk score. */
export function SegmentList({
  data,
  visible,
  selectedId,
  onSelect,
}: {
  data: SegmentCollection | null;
  visible: (p: SegmentProps) => boolean;
  selectedId: number | null;
  onSelect: (f: SegFeature) => void;
}) {
  const [shown, setShown] = useState(PAGE);
  if (!data) return <p className="muted">Loading…</p>;
  const rows = (data.features as SegFeature[])
    .filter((f) => visible(f.properties))
    .sort((a, b) => b.properties.s - a.properties.s);
  if (!rows.length) return <p className="muted">No segment matches the filters.</p>;
  return (
    <>
      <ol className="hotspots">
        {rows.slice(0, shown).map((f, i) => {
          const pr = f.properties;
          const id = f.id as number;
          const on = id === selectedId;
          return (
            <li key={id}>
              <button className={`hs-item${on ? " on" : ""}`} onClick={() => onSelect(f)}>
                <span
                  className="hs-rank seg-rank"
                  style={{ background: RISK_RAMP[pr.c], color: pr.c === 1 || pr.c === 2 ? "#1b1b1b" : "#fff" }}
                >
                  {i + 1}
                </span>
                <span className="hs-body">
                  <span className="hs-title">
                    {RISK_LABELS[pr.c]} · score {pr.s.toFixed(3)}
                    {pr.pa ? <span className="tag green">protected</span> : null}
                  </span>
                  <span className="hs-sub">
                    segment #{id} · {pr.t ?? "unclassified"}
                    {pr.d != null ? ` · drift ${pr.d.toFixed(3)} m/s` : pr.u != null ? ` · current ${pr.u.toFixed(3)} m/s` : ""}
                  </span>
                  <span className="meter" aria-hidden>
                    <span style={{ width: `${Math.round(pr.s * 100)}%`, background: RISK_RAMP[pr.c] }} />
                  </span>
                </span>
              </button>
            </li>
          );
        })}
      </ol>
      {shown < rows.length && (
        <button className="more-btn" onClick={() => setShown((n) => n + PAGE)}>
          Show {Math.min(PAGE, rows.length - shown)} more · {rows.length - shown} left
        </button>
      )}
    </>
  );
}
