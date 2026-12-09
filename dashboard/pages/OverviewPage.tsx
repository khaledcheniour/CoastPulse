import { ReactNode, useCallback, useEffect, useMemo, useState } from "react";
import type L from "leaflet";
import { api, CurrentField, Hotspot, Meta, RefreshStatus, SegmentCollection, SegmentDetail, SegmentProps, Stats } from "../client";
import { CurrentLegend, DataBadge, HotspotList, KpiCards, Legend, SegmentList, SegmentPanel } from "../components/Panels";
import { RiskMap } from "../maps/RiskMap";
import { ColorBy, COLOR_BY_LABEL, PROP_OF, quintileBreaks } from "../maps/style";

const BEACH_TYPES = ["urban", "touristic", "semi-urban", "semi-rural", "remote"];

function boundsOf(g: GeoJSON.Geometry): L.LatLngBoundsExpression {
  let w = 180, s = 90, e = -180, n = -90;
  const walk = (c: unknown): void => {
    if (typeof (c as number[])[0] === "number") {
      const [x, y] = c as number[];
      w = Math.min(w, x); e = Math.max(e, x); s = Math.min(s, y); n = Math.max(n, y);
    } else (c as unknown[]).forEach(walk);
  };
  if ("coordinates" in g) walk(g.coordinates);
  return [[s, w], [n, e]];
}

export function OverviewPage({ nav }: { nav?: ReactNode }) {
  const [meta, setMeta] = useState<Meta | null>(null);
  const [data, setData] = useState<SegmentCollection | null>(null);
  const [hotspots, setHotspots] = useState<Hotspot[]>([]);
  const [stats, setStats] = useState<Stats | null>(null);
  const [error, setError] = useState<string | null>(null);

  const [colorBy, setColorBy] = useState<ColorBy>("risk");
  const [types, setTypes] = useState<string[]>([]);
  const [prot, setProt] = useState<boolean | null>(null);
  const [focus, setFocus] = useState<Hotspot | null>(null);
  const [selected, setSelected] = useState<SegmentDetail | null>(null);
  const [showCurrents, setShowCurrents] = useState(true);
  const [field, setField] = useState<CurrentField | null>(null);
  const [fieldState, setFieldState] = useState<"idle" | "loading" | "error">("idle");
  const [listTab, setListTab] = useState<"segments" | "hotspots">("segments");
  const [flyBounds, setFlyBounds] = useState<L.LatLngBoundsExpression | null>(null);
  const [refresh, setRefresh] = useState<RefreshStatus | null>(null);
  const [version, setVersion] = useState(0); // bumps after a live refresh to reload everything

  const loadAll = useCallback(() => {
    Promise.all([api.meta(), api.segments(), api.hotspots()])
      .then(([m, d, h]) => {
        setMeta(m);
        setData(d);
        setHotspots(h);
        setVersion((v) => v + 1);
      })
      .catch((e: Error) => setError(e.message));
  }, []);

  useEffect(loadAll, [loadAll]);

  // Live currents: refetch every 30 min (the backend caches per clock hour).
  useEffect(() => {
    const id = window.setInterval(() => setField(null), 30 * 60 * 1000);
    return () => window.clearInterval(id);
  }, []);

  // Near-real-time scores: recompute indicators for the last 7 days, poll until done, reload.
  const startRefresh = () =>
    api
      .refresh(7)
      .then(setRefresh)
      .catch((e: Error) => setError(e.message));
  useEffect(() => {
    if (refresh?.state !== "running") return;
    const id = window.setInterval(() => {
      api.refreshStatus().then((r) => {
        setRefresh(r);
        if (r.state === "done") {
          setSelected(null);
          setFocus(null);
          loadAll();
        }
        if (r.state === "error") setError(`Refresh: ${r.error}`);
      });
    }, 3000);
    return () => window.clearInterval(id);
  }, [refresh?.state, loadAll]);

  // Real Copernicus vectors, fetched by the backend on demand (first call ~15 s, then cached).
  useEffect(() => {
    if (!showCurrents || field || !meta?.currents_available) return;
    setFieldState("loading");
    api
      .currentField()
      .then((f) => {
        setField(f);
        setFieldState("idle");
      })
      .catch((e: Error) => {
        setFieldState("error");
        setError(`Currents: ${e.message}`);
      });
  }, [showCurrents, field, meta]);

  const currentBreaks = useMemo(
    () => (field ? quintileBreaks(field.points.map(([, , u, v]) => Math.hypot(u, v))) : []),
    [field],
  );

  useEffect(() => {
    api.stats(types, prot).then(setStats).catch((e: Error) => setError(e.message));
  }, [types, prot, version]);

  const breaks = useMemo(() => {
    if (!data || colorBy === "risk") return [];
    const key = PROP_OF[colorBy];
    return quintileBreaks(
      data.features
        .map((f) => (f.properties as SegmentProps)[key])
        .filter((x): x is number => x != null),
    );
  }, [data, colorBy]);

  const visible = useMemo(
    () => (p: SegmentProps) =>
      (types.length === 0 || (p.t !== null && types.includes(p.t))) &&
      (prot === null || Boolean(p.pa) === prot),
    [types, prot],
  );

  const available = (k: ColorBy) =>
    k === "current" ? Boolean(meta?.currents_available) : k === "drift" ? Boolean(meta?.wind_available) : true;

  const toggleType = (t: string) =>
    setTypes((cur) => (cur.includes(t) ? cur.filter((x) => x !== t) : [...cur, t]));

  const selectSegment = (id: number) => api.segment(id).then(setSelected).catch((e: Error) => setError(e.message));
  const pickSegment = (f: GeoJSON.Feature<GeoJSON.Geometry, SegmentProps>) => {
    setFocus(null);
    setFlyBounds(boundsOf(f.geometry));
    selectSegment(f.id as number);
  };

  return (
    <div className="app">
      <header className="appbar">
        <div className="brand">
          <span className="logo">≋</span> CoastPulse
          <span className="page-title">Coastal Risk Overview</span>
        </div>
        <div className="appbar-right">
          {nav}
          <DataBadge meta={meta} />
        </div>
      </header>

      <div className="layout">
        <aside className="sidebar">
          <KpiCards stats={stats} />

          <section className="card">
            <h2>Map</h2>
            <label className="field">
              <span>Colour coast by</span>
              <select value={colorBy} onChange={(e) => setColorBy(e.target.value as ColorBy)}>
                {(Object.keys(COLOR_BY_LABEL) as ColorBy[]).map((k) => (
                  <option key={k} value={k} disabled={!available(k)}>
                    {COLOR_BY_LABEL[k]}
                    {!available(k) ? " (no data yet)" : ""}
                  </option>
                ))}
              </select>
            </label>
            <label className="check">
              <input
                type="checkbox"
                checked={showCurrents}
                disabled={!meta?.currents_available}
                onChange={(e) => setShowCurrents(e.target.checked)}
              />
              <span>
                Live surface currents (Copernicus, last 24 h)
                {fieldState === "loading" && <em className="muted"> · fetching from API…</em>}
              </span>
            </label>
            <div className="field">
              <span>
                Risk data:{" "}
                {meta?.data_period ? `${meta.data_period[0]} → ${meta.data_period[1]}` : "—"}
              </span>
              <button className="btn-secondary" onClick={startRefresh} disabled={refresh?.state === "running"}>
                {refresh?.state === "running" ? "Updating with live data…" : "↻ Update risk with last 7 days (live)"}
              </button>
            </div>
            <div className="field">
              <span>Beach type</span>
              <div className="chips">
                {BEACH_TYPES.map((t) => (
                  <button key={t} className={`chip${types.includes(t) ? " on" : ""}`} onClick={() => toggleType(t)}>
                    {t}
                  </button>
                ))}
              </div>
            </div>
            <div className="field">
              <span>Protection status</span>
              <div className="seg-ctrl">
                {(
                  [
                    [null, "All"],
                    [true, "Protected"],
                    [false, "Not protected"],
                  ] as const
                ).map(([v, l]) => (
                  <button key={l} className={prot === v ? "on" : ""} onClick={() => setProt(v)}>
                    {l}
                  </button>
                ))}
              </div>
            </div>
          </section>

          <section className="card grow">
            <div className="seg-ctrl tabs">
              <button className={listTab === "segments" ? "on" : ""} onClick={() => setListTab("segments")}>
                Segments
              </button>
              <button className={listTab === "hotspots" ? "on" : ""} onClick={() => setListTab("hotspots")}>
                Hotspot zones
              </button>
            </div>
            <h2>
              {listTab === "segments" ? "Segments" : "Hotspot zones"}{" "}
              <span className="muted">sorted by decreasing risk score</span>
            </h2>
            {listTab === "segments" ? (
              <SegmentList
                key={`${types.join(",")}|${prot}|${version}`}
                data={data}
                visible={visible}
                selectedId={selected?.segment_id ?? null}
                onSelect={pickSegment}
              />
            ) : (
              <HotspotList hotspots={hotspots} active={focus} onSelect={setFocus} />
            )}
          </section>
        </aside>

        <main className="map-wrap">
          {error && <div className="error">⚠ {error}</div>}
          {!data && !error && <div className="loading">Loading coastline…</div>}
          {data && (
            <RiskMap
              data={data}
              colorBy={colorBy}
              breaks={breaks}
              visible={visible}
              filterKey={`${types.join(",")}|${prot}`}
              hotspots={hotspots}
              focus={focus}
              selectedId={selected?.segment_id ?? null}
              onSelectSegment={selectSegment}
              onSelectHotspot={setFocus}
              currentField={showCurrents ? field : null}
              currentBreaks={currentBreaks}
              flyBounds={flyBounds}
            />
          )}
          <Legend colorBy={colorBy} breaks={breaks} />
          {showCurrents && field && <CurrentLegend field={field} breaks={currentBreaks} />}
          <SegmentPanel seg={selected} onClose={() => setSelected(null)} />
        </main>
      </div>
    </div>
  );
}
