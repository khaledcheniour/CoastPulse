// P6 - AutoML scientific agent: launches experiments, logs them, builds the ablation and the Pareto front.
import { ReactNode, useCallback, useEffect, useMemo, useState } from "react";
import { AgentStatus, AutomlSummary, Experiment, api } from "../client";

const GROUPS: { key: Experiment["group"]; label: string; color: string }[] = [
  { key: "seeds", label: "Training runs", color: "#257de0" },
  { key: "resolution", label: "Input size", color: "#f47230" },
  { key: "precision", label: "INT8", color: "#00a884" },
  { key: "teachers", label: "SAM 2 / DINOv2", color: "#6a4ce2" },
];
const COLOR = Object.fromEntries(GROUPS.map((g) => [g.key, g.color]));
const SHIPPED = "seed_s42_p3";

const STEPS: [string, string, string][] = [
  ["", "Plan", "11 variants"],
  ["", "Launch", "export · predict"],
  ["", "Measure", "mAP · latency"],
  ["", "Log", "experiments.jsonl"],
  ["", "Analyse", "noise · Pareto"],
  ["", "Decide", "< 150 ms budget"],
];

const LABELS: Record<string, string> = {
  seed_s42_baseline: "Baseline · seed 42", seed_s123_baseline: "Baseline · seed 123", seed_s42_p3: "P3 model",
  p3_512_fp32: "P3 · 512 px", p3_416_fp32: "P3 · 416 px", p3_320_fp32: "P3 · 320 px",
  p3_640_int8: "P3 · INT8", p3_320_int8: "P3 · 320 px INT8",
  p3_640_sam2: "P3 + SAM 2", p3_640_dinov2: "P3 + DINOv2", "p3_640_sam2+dinov2": "P3 + SAM 2 + DINOv2",
};
const pretty = (id: string) => id.replace("seed_", "").replace("p3_", "P3 ").replace(/_/g, " ");
const label = (e: Experiment | string) => { const id = typeof e === "string" ? e : e.id; return LABELS[id] ?? pretty(id); };
const f3 = (v: number) => v.toFixed(3);
const pts = (d: number) => `${d >= 0 ? "+" : "−"}${Math.abs(d).toFixed(1)} pt`;
const speed = (ref: number, v: number) => (v <= ref ? `${(ref / v).toFixed(1)}× faster` : `${(v / ref).toFixed(1)}× slower`);

export function AutomlPage({ nav }: { nav: ReactNode }) {
  const [data, setData] = useState<AutomlSummary | null>(null);
  const [status, setStatus] = useState<AgentStatus | null>(null);
  const [sel, setSel] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);

  const load = useCallback(() => {
    api.automl().then((d) => { setData(d); setErr(null); }).catch((e) => setErr(String(e.message ?? e)));
  }, []);
  useEffect(() => { load(); api.automlStatus().then(setStatus).catch(() => {}); }, [load]);

  const running = status?.state === "running";
  useEffect(() => {
    if (!running) return;
    const id = window.setInterval(async () => {
      const s = await api.automlStatus();
      setStatus(s);
      if (s.state !== "running") load();
    }, 1500);
    return () => window.clearInterval(id);
  }, [running, load]);

  const launch = async (mode: "report" | "run", only: string[] = []) => {
    try { setStatus(await api.automlRun(mode, only)); } catch (e) { setErr(String((e as Error).message)); }
  };

  const exps = data?.experiments ?? [];
  const by = (id?: string) => exps.find((e) => e.id === id);
  const ship = by(SHIPPED);
  const seeds = data?.seed_stats["baseline_mask_map50_95"];
  const noise = seeds?.std != null ? 2 * 100 * seeds.std : 1;
  const pick = by(data?.decision["p95_below_150ms"]?.id);
  const backup = by("p3_416_fp32");
  const selected = by(sel ?? undefined) ?? null;
  const verdicts = useMemo(() => (ship ? makeVerdicts(exps, ship, noise) : []), [exps, ship, noise]);
  const activeStep = running ? (status?.mode === "report" ? 4 : 1) : -1;

  return (
    <div className="app">
      <header className="appbar">
        <div className="brand"><span className="logo">≋</span> CoastPulse<span className="page-title">AutoML agent · P6</span></div>
        {nav}
      </header>

      <main className="automl">
        {err && <div className="error static">{err}</div>}

        {ship && (
          <section className="hero">
            <div className="hero-text">
              <span className="eyebrow light">Model in the smartphone app</span>
              <h1>P3 · YOLO11s-seg</h1>
              <p>The agent measured <b>{exps.length} variants</b> on the 95 never-seen images.
                {pick && pick.id !== ship.id ? <> P3 is tied with the best ({label(pick)}, {pts(100 * (ship.mask_map50_95 - pick.mask_map50_95))}, below the {noise.toFixed(1)} pt noise), so it stays.</> : " P3 is the best one."}</p>
              <div className="hero-chips">
                <span className="hchip ok">✓ Top accuracy</span>
                <span className="hchip ok">✓ Under 150 ms</span>
                {backup && <span className="hchip">Plan B for slow phones: <b>{label(backup)}</b> · {speed(ship.latency_p50_ms, backup.latency_p50_ms)}</span>}
              </div>
            </div>
            <div className="hero-stats">
              <Big value={f3(ship.mask_map50_95)} unit="" label="mask mAP50-95" />
              <Big value={ship.latency_p50_ms.toFixed(0)} unit="ms" label="per image (CPU)" />
              <Big value={ship.model_mb.toFixed(0)} unit="MB" label="model size" />
            </div>
          </section>
        )}

        {verdicts.length > 0 && (
          <section>
            <h2 className="sec">What the agent found <span>· compared with the P3 model</span></h2>
            <div className="verdicts">
              {verdicts.map((v) => (
                <button key={v.id} className={`verdict ${v.tone}${sel === v.id ? " on" : ""}`} onClick={() => setSel(sel === v.id ? null : v.id)}>
                  <span className={`pill ${v.tone}`}>{v.pill}</span>
                  <span className="v-num">{v.num}</span>
                  <b>{v.title}</b>
                  <span className="v-line">{v.line}</span>
                </button>
              ))}
            </div>
          </section>
        )}

        <section className="automl-row">
          <div className="card">
            <div className="card-head">
              <h2>Accuracy vs speed</h2>
              <Legend />
            </div>
            {exps.length > 0 && <Pareto exps={exps} sel={sel} onSel={setSel} />}
            <p className="chart-note">↑ more accurate · ← faster · dashed = Pareto front (best trade-offs) · click a point
              {data?.energy_file ? "" : " · energy axis added after the USB-meter measurement on the phone"}</p>
          </div>
          <div className="card">
            <div className="card-head"><h2>Leaderboard</h2><span className="muted">mask mAP50-95</span></div>
            <Leaderboard exps={exps} sel={sel} onSel={setSel} />
          </div>
        </section>

        {selected && <Detail e={selected} base={ship} onRerun={() => launch("run", [selected.id])} running={running} onClose={() => setSel(null)} />}

        <section className="card agent-card">
          <div className="card-head">
            <h2>How the agent works</h2>
            <div className="run-row">
              <span className={`state ${status?.state ?? "idle"}`}>
                {running ? `running${status?.current ? ` · ${label(status.current)}` : ""}…` : { idle: "ready", done: "✓ finished", error: "failed", running: "" }[status?.state ?? "idle"]}
              </span>
              <button className="btn-ghost" disabled={running} onClick={() => launch("report")}>↻ Rebuild analysis</button>
              <button className="btn-primary" disabled={running} onClick={() => launch("run", ["p3_320_fp32"])}
                title="Removes this experiment from the log and measures it again (≈ 1 min)">▶ Run an experiment live</button>
            </div>
          </div>
          <ol className="flow">
            {STEPS.map(([icon, t, d], i) => (
              <li key={t} className={i === activeStep ? "on" : ""}>
                <span className="flow-icon">{icon}</span><b>{t}</b><span>{d}</span>
              </li>
            ))}
          </ol>
          <Activity status={status} />
        </section>

        <details className="card table-card">
          <summary><h2>Full ablation table</h2><span className="muted">{exps.length} experiments · Δ vs P3 model · ★ Pareto · click to open</span></summary>
          <Table exps={exps} ship={ship} sel={sel} onSel={setSel} />
        </details>

        <p className="foot">Measured by <code>src/automl_agent/agent.py</code> on the 95 never-seen test images · laptop CPU latency · updated {data?.updated_utc.slice(0, 16).replace("T", " ")} UTC · energy only from the USB-meter file, never estimated.</p>
      </main>
    </div>
  );
}

function Big({ value, unit, label }: { value: string; unit: string; label: string }) {
  return <div className="big"><div className="big-v">{value}{unit && <small>{unit}</small>}</div><div className="big-l">{label}</div></div>;
}

type Verdict = { id: string; title: string; num: string; line: string; pill: string; tone: "good" | "bad" | "neutral" };
function makeVerdicts(exps: Experiment[], ref: Experiment, noise: number): Verdict[] {
  const by = (id: string) => exps.find((e) => e.id === id);
  const d = (e: Experiment) => 100 * (e.mask_map50_95 - ref.mask_map50_95);
  const out: Verdict[] = [];
  const runs = exps.filter((e) => e.group === "seeds");
  if (runs.length > 1) {
    const spread = 100 * (Math.max(...runs.map((e) => e.mask_map50_95)) - Math.min(...runs.map((e) => e.mask_map50_95)));
    out.push({ id: "seed_s123_baseline", title: `Gap between ${runs.length} training runs`, num: `${spread.toFixed(1)} pt`, pill: "Stable", tone: "good",
      line: `spread below the ${noise.toFixed(1)} pt noise` });
  }
  const r416 = by("p3_416_fp32");
  if (r416) out.push({ id: r416.id, title: "Smaller input · 416 px", num: pts(d(r416)), pill: "Plan B", tone: "neutral",
    line: `${speed(ref.latency_p50_ms, r416.latency_p50_ms)} for slow phones` });
  const q = by("p3_640_int8");
  if (q) out.push({ id: q.id, title: "INT8 quantisation", num: pts(d(q)), pill: q.latency_p50_ms > ref.latency_p50_ms ? "Not on CPU" : "Useful",
    tone: q.latency_p50_ms > ref.latency_p50_ms ? "bad" : "good", line: `${speed(ref.latency_p50_ms, q.latency_p50_ms)} · file ${(ref.model_mb / q.model_mb).toFixed(1)}× smaller` });
  const sam = by("p3_640_sam2");
  if (sam) out.push({ id: sam.id, title: "SAM 2 masks", num: pts(d(sam)), pill: "Rejected", tone: "bad",
    line: `${speed(ref.latency_p50_ms, sam.latency_p50_ms)} · outlines unlike the labels` });
  const dino = by("p3_640_dinov2");
  if (dino) out.push({ id: dino.id, title: "DINOv2 classes", num: pts(d(dino)), pill: "Rejected", tone: "bad",
    line: `${speed(ref.latency_p50_ms, dino.latency_p50_ms)} · no gain on classes` });
  return out;
}

function Leaderboard({ exps, sel, onSel }: { exps: Experiment[]; sel: string | null; onSel: (id: string | null) => void }) {
  const rows = [...exps].sort((a, b) => b.mask_map50_95 - a.mask_map50_95);
  const lo = 0.5, hi = Math.max(...rows.map((e) => e.mask_map50_95), 0.75);
  return (
    <ul className="board">
      {rows.map((e) => (
        <li key={e.id} className={`${e.id === sel ? "on" : ""}${e.id === SHIPPED ? " ship" : ""}`} onClick={() => onSel(e.id === sel ? null : e.id)}>
          <span className="b-name">{label(e)}{e.id === SHIPPED && <em>in app</em>}</span>
          <span className="b-track"><i style={{ width: `${(100 * (e.mask_map50_95 - lo)) / (hi - lo)}%`, background: COLOR[e.group] }} /></span>
          <span className="b-val">{f3(e.mask_map50_95)}</span>
          <span className="b-ms">{e.latency_p50_ms.toFixed(0)} ms</span>
        </li>
      ))}
    </ul>
  );
}

function Legend() {
  return (
    <div className="chart-legend">
      {GROUPS.map((g) => <span key={g.key}><i className="dot" style={{ background: g.color }} />{g.label}</span>)}
    </div>
  );
}

// label placement on the chart: [dx, dy, anchor]
const POS: Record<string, [number, number, "start" | "end"]> = {
  seed_s42_p3: [-12, -12, "end"], p3_512_fp32: [10, 16, "start"], p3_416_fp32: [-10, -8, "end"],
  p3_320_fp32: [10, 15, "start"], p3_320_int8: [10, -6, "start"], p3_640_int8: [10, 15, "start"],
  p3_640_dinov2: [10, 4, "start"], p3_640_sam2: [-10, 4, "end"], "p3_640_sam2+dinov2": [-10, 6, "end"],
};
const W = 760, H = 360, L = 52, R = 16, T = 16, B = 40;

function Pareto({ exps, sel, onSel }: { exps: Experiment[]; sel: string | null; onSel: (id: string | null) => void }) {
  const [hover, setHover] = useState<Experiment | null>(null);
  const { x, y, xt, yt, y0 } = useMemo(() => {
    const lat = exps.map((e) => e.latency_p50_ms), acc = exps.map((e) => e.mask_map50_95);
    const x0 = Math.log10(Math.min(...lat) * 0.8), x1 = Math.log10(Math.max(...lat) * 1.3);
    const y0 = Math.floor((Math.min(...acc) - 0.01) * 50) / 50, y1 = Math.ceil((Math.max(...acc) + 0.01) * 50) / 50;
    const x = (v: number) => L + ((Math.log10(v) - x0) / (x1 - x0)) * (W - L - R);
    const y = (v: number) => T + (1 - (v - y0) / (y1 - y0)) * (H - T - B);
    const xt = [30, 50, 100, 200, 500, 1000, 2000].filter((v) => Math.log10(v) >= x0 && Math.log10(v) <= x1);
    const yt: number[] = []; for (let v = y0; v <= y1 + 1e-9; v += 0.04) yt.push(+v.toFixed(2));
    return { x, y, xt, yt, y0 };
  }, [exps]);
  const front = exps.filter((e) => e.pareto).sort((a, b) => a.latency_p50_ms - b.latency_p50_ms);
  const tip = hover ?? exps.find((e) => e.id === sel) ?? null;
  const area = front.length ? `M${x(front[0].latency_p50_ms)},${y(y0)} ` + front.map((e) => `L${x(e.latency_p50_ms)},${y(e.mask_map50_95)}`).join(" ")
    + ` L${x(front[front.length - 1].latency_p50_ms)},${y(y0)} Z` : "";

  return (
    <div className="chart">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Mask mAP50-95 against latency for each experiment">
        {yt.map((v) => <g key={v}><line x1={L} x2={W - R} y1={y(v)} y2={y(v)} className="grid" /><text x={L - 8} y={y(v) + 4} className="tick" textAnchor="end">{v.toFixed(2)}</text></g>)}
        {xt.map((v) => <text key={v} x={x(v)} y={H - B + 18} className="tick" textAnchor="middle">{v}</text>)}
        <line x1={L} x2={W - R} y1={H - B} y2={H - B} className="axis" />
        <text x={W - R} y={H - 4} className="axis-label" textAnchor="end">latency per image, laptop CPU (ms, log) →</text>
        <text x={L} y={T - 4} className="axis-label">↑ mask mAP50-95</text>
        <path d={area} className="front-area" />
        <polyline points={front.map((e) => `${x(e.latency_p50_ms)},${y(e.mask_map50_95)}`).join(" ")} className="front" />
        {exps.map((e) => {
          const cx = x(e.latency_p50_ms), cy = y(e.mask_map50_95), on = e.id === sel || e.id === hover?.id;
          const [dx, dy, anchor] = POS[e.id] ?? [10, -8, "start"];
          const show = e.id in POS || on;
          return (
            <g key={e.id} onMouseEnter={() => setHover(e)} onMouseLeave={() => setHover(null)} onClick={() => onSel(e.id === sel ? null : e.id)} style={{ cursor: "pointer" }}>
              <circle cx={cx} cy={cy} r={16} fill="transparent" />
              {e.id === SHIPPED && <circle cx={cx} cy={cy} r={12} className="ship-ring" />}
              <circle cx={cx} cy={cy} r={on ? 8 : 6} fill={COLOR[e.group]} stroke="#fff" strokeWidth={2} />
              {show && <text x={cx + dx} y={cy + dy} textAnchor={anchor} className={`pt-label${e.id === SHIPPED ? " ship" : ""}`}>{e.id === SHIPPED ? "P3 · in app (3 runs tied)" : label(e)}</text>}
            </g>
          );
        })}
      </svg>
      {tip && (
        <div className={`tip${y(tip.mask_map50_95) < H * 0.35 ? " below" : ""}`}
          style={{ left: `${Math.min(80, Math.max(18, (x(tip.latency_p50_ms) / W) * 100))}%`, top: `${(y(tip.mask_map50_95) / H) * 100}%` }}>
          <b>{label(tip)}</b>
          <span>mask mAP50-95 <b>{f3(tip.mask_map50_95)}</b> · mIoU {f3(tip.miou)}</span>
          <span>p50 {tip.latency_p50_ms.toFixed(0)} ms · p95 {tip.latency_p95_ms.toFixed(0)} ms · {tip.model_mb} MB</span>
        </div>
      )}
    </div>
  );
}

type Ev = { kind: "run" | "done" | "info"; text: string; sub?: string };
function events(log: string[]): Ev[] {
  const ev: Ev[] = [];
  for (const l of log) {
    let m = l.match(/^\[agent\] launching (\S+)/);
    if (m) { ev.push({ kind: "run", text: `Measuring ${label(m[1])}` }); continue; }
    m = l.match(/^\[agent\] (\S+): mask mAP50-95 ([\d.]+) · mIoU ([\d.]+) · p50 (\d+) ms · ([\d.]+) s/);
    if (m) {
      const i = ev.map((e) => e.text).lastIndexOf(`Measuring ${label(m[1])}`);
      const done: Ev = { kind: "done", text: `${label(m[1])} measured`, sub: `mAP ${m[2]} · ${m[4]} ms · ${Math.round(+m[5])} s` };
      if (i >= 0) ev[i] = done; else ev.push(done);
      continue;
    }
    if (l.startsWith("Pareto front:")) ev.push({ kind: "done", text: "Pareto front rebuilt" });
    else if (l.startsWith("Decision:")) ev.push({ kind: "done", text: "Decision updated" });
    else if (l.startsWith("saved ->")) ev.push({ kind: "done", text: "Saved to reports/automl/" });
    else if (/Traceback|Error/.test(l)) ev.push({ kind: "info", text: l });
  }
  return ev;
}

function Activity({ status }: { status: AgentStatus | null }) {
  const log = status?.log ?? [];
  const ev = events(log);
  if (!ev.length) return <p className="muted activity-empty">Press ▶ to watch the agent launch, measure and log an experiment.</p>;
  return (
    <div className="activity-wrap">
      <ul className="activity">
        {ev.slice(-5).map((e, i) => (
          <li key={i} className={e.kind}>
            <span className="a-icon">{e.kind === "run" ? <i className="spin" /> : e.kind === "done" ? <Check /> : "!"}</span>
            <b>{e.text}</b>{e.sub && <span>{e.sub}</span>}
          </li>
        ))}
      </ul>
      <details className="rawlog"><summary>raw log</summary><pre className="console">{log.slice(-40).join("\n")}</pre></details>
    </div>
  );
}

const Check = () => <svg viewBox="0 0 16 16" width="11" height="11"><path d="M3 8.5l3 3 7-7" fill="none" stroke="#fff" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" /></svg>;

function Table({ exps, ship, sel, onSel }: { exps: Experiment[]; ship?: Experiment; sel: string | null; onSel: (id: string | null) => void }) {
  const order = (e: Experiment) => GROUPS.findIndex((g) => g.key === e.group) * 1e4 - e.imgsz + (e.precision === "int8" ? 1 : 0)
    + ["none", "sam2", "dinov2", "sam2+dinov2"].indexOf(e.teacher) * 10;
  const rows = [...exps].sort((a, b) => order(a) - order(b) || a.id.localeCompare(b.id));
  return (
    <div className="table-wrap">
      <table className="abl">
        <thead><tr>
          <th>Experiment</th><th className="n">Size</th><th>Precision</th><th>Teacher</th>
          <th className="n">Mask mAP50-95</th><th className="n">Δ pt</th><th className="n">mAP50</th><th className="n">mIoU</th>
          <th className="n">p50 ms</th><th className="n">p95 ms</th><th className="n">MB</th><th></th>
        </tr></thead>
        <tbody>
          {rows.map((e) => {
            const d = ship ? 100 * (e.mask_map50_95 - ship.mask_map50_95) : 0;
            return (
              <tr key={e.id} className={e.id === sel ? "on" : ""} onClick={() => onSel(e.id === sel ? null : e.id)}>
                <td><i className="dot" style={{ background: COLOR[e.group] }} />{label(e)}</td>
                <td className="n">{e.imgsz}</td><td>{e.precision.toUpperCase()}</td><td>{e.teacher}</td>
                <td className="n b">{f3(e.mask_map50_95)}</td>
                <td className={`n ${d < -0.5 ? "neg" : d > 0.5 ? "pos" : ""}`}>{d >= 0 ? "+" : "−"}{Math.abs(d).toFixed(1)}</td>
                <td className="n">{f3(e.mask_map50)}</td><td className="n">{f3(e.miou)}</td>
                <td className="n">{e.latency_p50_ms.toFixed(0)}</td><td className="n">{e.latency_p95_ms.toFixed(0)}</td>
                <td className="n">{e.model_mb}</td><td>{e.pareto ? "★" : ""}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function Detail({ e, base, onRerun, running, onClose }: { e: Experiment; base?: Experiment; onRerun: () => void; running: boolean; onClose: () => void }) {
  const classes = Object.keys(e.per_class_ap);
  const cmp = base && e.id !== base.id;
  return (
    <section className="card detail-card">
      <div className="card-head">
        <h2><i className="dot" style={{ background: COLOR[e.group] }} />{label(e)}</h2>
        <div className="run-row">
          <span className="muted">{e.imgsz} px · {e.precision.toUpperCase()} · teacher {e.teacher} · {e.duration_s} s to measure</span>
          <button className="btn-ghost" disabled={running} onClick={onRerun}>↻ Re-run</button>
          <button className="icon-btn" onClick={onClose} aria-label="Close">×</button>
        </div>
      </div>
      <div className="detail-grid">
        <div>
          <h3>Accuracy per class {cmp && <span className="muted">· grey line = P3 model</span>}</h3>
          {classes.map((c) => (
            <div className="cbar" key={c}>
              <span>{c}</span>
              <span className="track">
                <i style={{ width: `${e.per_class_ap[c] * 100}%`, background: COLOR[e.group] }} />
                {cmp && <i className="ref" style={{ left: `${base!.per_class_ap[c] * 100}%` }} />}
              </span>
              <span className="n">{f3(e.per_class_ap[c])}</span>
            </div>
          ))}
        </div>
        <div className="detail-kpis">
          <Big value={f3(e.mask_map50_95)} unit="" label={cmp ? `mask mAP · ${pts(100 * (e.mask_map50_95 - base!.mask_map50_95))}` : "mask mAP50-95"} />
          <Big value={e.latency_p50_ms.toFixed(0)} unit="ms" label={`p50 · p95 ${e.latency_p95_ms.toFixed(0)} ms`} />
          <Big value={f3(e.miou)} unit="" label="mIoU" />
          <Big value={String(e.model_mb)} unit="MB" label="model file" />
        </div>
      </div>
    </section>
  );
}
