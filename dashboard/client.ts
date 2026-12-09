// Typed client for the CoastPulse FastAPI backend (proxied at /api by Vite).

export type SegmentProps = {
  c: number; // risk class 0..4
  s: number; // risk score 0..1
  p: number; // priority score 0..1
  t: string | null; // beach type
  pa: number; // protected (0/1)
  d?: number | null; // mean onshore drift (m/s)
  u?: number | null; // mean onshore current, positive part (m/s) - Copernicus
  w?: number | null; // mean onshore wind, positive part (m/s) - Open-Meteo or ERA5
};

export type SegmentCollection = GeoJSON.FeatureCollection<GeoJSON.Geometry, SegmentProps>;

export type Meta = {
  source_file: string;
  model_version: string;
  physics_available: boolean;
  currents_available: boolean;
  wind_available: boolean;
  substitutions: Record<string, string>;
  current_sample_methods: Record<string, number> | null;
  data_period: [string, string] | null;
  current_dataset: string | null;
  wind_dataset: string | null;
  alpha_windage: number | null;
  weights: Record<string, number>;
  normalization: string;
  classification: string;
  beach_type_pressure: Record<string, number>;
  protected_beta: number;
  n_segments: number;
  n_duplicates_removed: number;
  created_utc: string | null;
};

export type Stats = {
  n_segments: number;
  coast_km: number;
  n_high_or_very_high: number;
  km_high_or_very_high: number;
  km_very_high: number;
  protected_km: number;
  protected_high_share: number | null;
  km_by_category: Record<string, number>;
  by_beach_type: { type: string; km: number; high_share: number }[];
  n_hotspots: number;
};

export type Hotspot = {
  hotspot_id: number;
  segment_ids: number[];
  n_segments: number;
  length_km: number;
  mean_risk_score: number;
  max_risk_score: number;
  mean_priority_score: number;
  dominant_beach_type: string | null;
  protected_share: number;
  drift_onshore_mean: number | null;
  current_onshore_mean: number | null;
  lat: number;
  lon: number;
  bbox: [number, number, number, number];
};

export type CurrentField = {
  source: string;
  mode: "live" | "period";
  dataset_id: string;
  period: [string, string];
  valid_until?: string;
  bbox: [number, number, number, number];
  statistic: string;
  grid_step_deg: number;
  n_vectors: number;
  speed_max: number;
  speed_p95: number;
  points: [number, number, number, number][]; // lon, lat, u (east), v (north) in m/s
};

export type RefreshStatus = {
  state: "idle" | "running" | "done" | "error";
  days: number | null;
  started_utc: string | null;
  finished_utc: string | null;
  error: string | null;
};

export type SegmentDetail = Record<string, string | number | boolean | null> & { segment_id: number };

// ---- P6 AutoML scientific agent (src/automl_agent/agent.py)
export type Experiment = {
  id: string;
  group: "seeds" | "resolution" | "precision" | "teachers";
  ckpt: string;
  imgsz: number;
  precision: "fp32" | "int8";
  teacher: string;
  seed: number | null;
  train_epochs: number | null;
  mask_map50_95: number;
  mask_map50: number;
  miou: number;
  per_class_ap: Record<string, number>;
  latency_p50_ms: number;
  latency_p95_ms: number;
  teacher_ms: number;
  model_mb: number;
  duration_s: number;
  timestamp: string;
  j_per_image: number | null;
  pareto: boolean;
  versions: Record<string, string>;
};

type SeedStat = { n: number; mean: number; std: number | null; runs: number[] };
type Pick = { id: string; mask_map50_95: number; latency_p95_ms: number } | null;

export type AutomlSummary = {
  experiments: Experiment[];
  pareto_front: string[];
  seed_stats: Record<string, SeedStat>;
  decision: Record<string, Pick>;
  updated_utc: string;
  energy_file: boolean;
};

export type AgentStatus = {
  state: "idle" | "running" | "done" | "error";
  mode: "report" | "run" | null;
  only: string[];
  started_utc: string | null;
  finished_utc: string | null;
  returncode: number | null;
  log: string[];
  current: string | null;
};

async function get<T>(path: string, init?: RequestInit): Promise<T> {
  const r = await fetch(`/api${path}`, init);
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`;
    try {
      const body = await r.json();
      if (body?.detail) msg = body.detail;
    } catch {
      /* not JSON */
    }
    throw new Error(msg);
  }
  return r.json() as Promise<T>;
}

export const api = {
  meta: () => get<Meta>("/meta"),
  segments: () => get<SegmentCollection>("/segments"),
  segment: (id: number) => get<SegmentDetail>(`/segments/${id}`),
  hotspots: () => get<Hotspot[]>("/hotspots?limit=100"),
  // Live: mean of the last 24 hourly Copernicus fields up to now, 1° around the coast.
  currentField: () => get<CurrentField>("/currents/field?mode=live&hours=24&pad=1"),
  refresh: (days: number) => get<RefreshStatus>(`/refresh?days=${days}`, { method: "POST" }),
  refreshStatus: () => get<RefreshStatus>("/refresh"),
  automl: () => get<AutomlSummary>("/automl"),
  automlStatus: () => get<AgentStatus>("/automl/status"),
  automlRun: (mode: "report" | "run", only: string[] = []) => {
    const q = new URLSearchParams({ mode });
    only.forEach((o) => q.append("only", o));
    return get<AgentStatus>(`/automl/run?${q}`, { method: "POST" });
  },
  stats: (types: string[], prot: boolean | null) => {
    const q = new URLSearchParams();
    types.forEach((t) => q.append("beach_type", t));
    if (prot !== null) q.set("protected", String(prot));
    return get<Stats>(`/stats?${q}`);
  },
};
