/* CoastPulse smartphone app - YOLO11s-seg running on the phone with ONNX Runtime Web.
 * Model: 1x3x640x640 RGB [0,1] -> output0 [1, 4+7+32, 8400] (cx,cy,w,h, class scores, mask coefs),
 *                                output1 [1, 32, 160, 160] (mask prototypes).
 */
"use strict";

const MODEL_URL = "models/rombatakaya_yolo11s_seg.onnx";          // 640 x 640: Analyse + Benchmark
const LIVE_URL = "models/rombatakaya_yolo11s_seg_320.onnx";      // same weights at 320 x 320: live camera (about 4x less compute)
const SIZE = 640, NC = 7, NM = 32;
/** Geometry of a YOLO11-seg export at input size s: anchors (strides 8/16/32) and mask prototype side (s/4). */
const geo = s => ({ size: s, na: (s / 8) ** 2 + (s / 16) ** 2 + (s / 32) ** 2, ps: s / 4 });
const G640 = geo(640);
const NAMES = ["Cardboard", "Fabrics", "Glass", "Metal", "Other", "Plastic", "Wood"];
const COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"];
const RGB = COLORS.map(h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16)));
// Coastal-EcoAgent knowledge base (assumptions: mean mass per item, marine toxicity 1-10, recyclable)
const ECO = [[0.12, 2.5, 1], [0.25, 6.8, 0], [0.32, 6.5, 1], [0.035, 7.0, 1], [0.15, 7.5, 0], [0.045, 9.2, 1], [0.65, 2.0, 1]];
const SAMPLES = [1, 2, 3, 4, 5, 6].map(i => `samples/beach_${i}.jpg`);

const $ = id => document.getElementById(id);
const S = { session: null, backend: "", threads: 1, loadMs: 0, modelMB: 0, conf: 0.35, iou: 0.5,
            last: null, bench: null, busy: false, live: false, liveSession: null, liveSize: 320 };

/* ---------------------------------------------------------------- model */
function setStatus(text, cls) { $("statusText").textContent = text; $("status").className = "status " + cls; }

async function fetchModel(url = MODEL_URL) {
  const res = await fetch(url);
  if (!res.ok) throw new Error("model not found (" + res.status + ")");
  const total = +res.headers.get("Content-Length") || 40.6e6;
  const reader = res.body.getReader(); const chunks = []; let got = 0;
  for (;;) {
    const { done, value } = await reader.read(); if (done) break;
    chunks.push(value); got += value.length;
    const msg = `${(got / 1e6).toFixed(0)}/${(total / 1e6).toFixed(0)} MB`;
    if (url === MODEL_URL) setStatus("Downloading model " + msg, "loading"); else $("liveFps").textContent = "Fast model " + msg;
  }
  const buf = new Uint8Array(got); let o = 0; for (const c of chunks) { buf.set(c, o); o += c.length; }
  if (url === MODEL_URL) S.modelMB = got / 2 ** 20;
  return buf;
}

let MODEL_BYTES = null;
async function loadModel() {
  setStatus("Loading model…", "loading");
  try {
    if (!MODEL_BYTES) MODEL_BYTES = await fetchModel();
    ort.env.wasm.wasmPaths = new URL("vendor/", location.href).href;
    S.threads = self.crossOriginIsolated ? Math.min(navigator.hardwareConcurrency || 4, 8) : 1;
    ort.env.wasm.numThreads = S.threads;
    const want = $("backend").value;
    const order = want === "wasm" ? ["wasm"] : want === "webgpu" ? ["webgpu"] : (navigator.gpu ? ["webgpu", "wasm"] : ["wasm"]);
    let err = null;
    if (S.session) { try { await S.session.release(); } catch (_) {} S.session = null; }
    // Self-test: the Python pipeline finds 7 objects (best score 0.93) in samples/beach_1.jpg.
    // Some mobile GPUs return zeros through WebGPU (every score = 0.50): such a backend is rejected.
    const testImg = await loadImage(SAMPLES[0]);
    S.selfTest = [];
    for (const ep of order) {
      let sess = null;
      try {
        setStatus(`Compiling for ${ep === "webgpu" ? "GPU" : "CPU"}…`, "loading");
        const t0 = performance.now();
        sess = await ort.InferenceSession.create(MODEL_BYTES, { executionProviders: [ep], graphOptimizationLevel: "all" });
        S.session = sess;
        setStatus(`Self-test on ${ep === "webgpu" ? "GPU" : "CPU"}…`, "loading");
        const pre = preprocess(testImg, 0, 0, testImg.naturalWidth, testImg.naturalHeight);
        const { o0, o1 } = await infer(pre);
        const best = maxScore(o0), n = postprocess(o0, o1, 0.35).dets.length;
        S.selfTest.push(`${ep}: best score ${Number.isFinite(best) ? best.toFixed(2) : "NaN"}, ${n} objects (expected 0.93, 7)`);
        if (!Number.isFinite(best) || best < 0.6 || n < 3 || n > 30) throw new Error(`wrong output (best score ${best.toFixed(2)}, ${n} objects)`);
        S.loadMs = performance.now() - t0; S.backend = ep; break;
      } catch (e) {
        err = e; console.warn(ep, e); S.session = null;
        if (sess) { try { await sess.release(); } catch (_) {} }
        if (!S.selfTest.at(-1)?.startsWith(ep)) S.selfTest.push(`${ep}: failed (${e.message})`);
      }
    }
    if (!S.session) throw new Error((err ? err.message : "no backend") + " | " + S.selfTest.join(" | "));
    const fellBack = order[0] !== S.backend;
    setStatus(`Ready · ${S.backend === "webgpu" ? "WebGPU (GPU)" : `WASM CPU ×${S.threads}`}${fellBack ? " · GPU failed check" : ""}`, "ready");
    fillDevice();
  } catch (e) {
    console.error(e); setStatus("Error: " + e.message, "error");
  }
}

/* ---------------------------------------------------------------- pre / post processing */
const prepCanvas = document.createElement("canvas");
const prepCtx = prepCanvas.getContext("2d", { willReadFrequently: true });

/** Letterbox `src` (sx,sy,sw,sh region) into g.size x g.size and return the CHW float tensor + geometry. */
function preprocess(src, sx, sy, sw, sh, g = G640) {
  const Z = g.size;
  if (prepCanvas.width !== Z) prepCanvas.width = prepCanvas.height = Z;
  const r = Math.min(Z / sw, Z / sh), nw = Math.round(sw * r), nh = Math.round(sh * r);
  const px = Math.floor((Z - nw) / 2), py = Math.floor((Z - nh) / 2);
  prepCtx.fillStyle = "rgb(114,114,114)"; prepCtx.fillRect(0, 0, Z, Z);
  prepCtx.drawImage(src, sx, sy, sw, sh, px, py, nw, nh);
  const d = prepCtx.getImageData(0, 0, Z, Z).data, n = Z * Z, f = new Float32Array(3 * n);
  for (let i = 0, j = 0; i < n; i++, j += 4) { f[i] = d[j] / 255; f[i + n] = d[j + 1] / 255; f[i + 2 * n] = d[j + 2] / 255; }
  return { tensor: new ort.Tensor("float32", f, [1, 3, Z, Z]), r, px, py, sw, sh, g };
}

async function infer(pre, session = S.session) {
  const t0 = performance.now();
  const out = await session.run({ [session.inputNames[0]]: pre.tensor });
  const t1 = performance.now();
  const o0 = out[session.outputNames[0]].data, o1 = out[session.outputNames[1]].data;
  return { o0, o1, modelMs: t1 - t0 };
}

function iou(a, b) {
  const x1 = Math.max(a[0], b[0]), y1 = Math.max(a[1], b[1]), x2 = Math.min(a[2], b[2]), y2 = Math.min(a[3], b[3]);
  const i = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9);
}

function maxScore(o0, NA = G640.na) {
  let best = -Infinity;
  for (let i = 4 * NA; i < (4 + NC) * NA; i++) { const v = o0[i]; if (!(v <= best)) best = v; } // NaN propagates
  return best;
}

/** Boxes + class-wise NMS + masks (ps x ps RGBA overlay in letterbox space). */
function postprocess(o0, o1, conf, iouThr = S.iou, maxDet = 100, g = G640) {
  const NA = g.na, PS = g.ps, cand = [];
  for (let j = 0; j < NA; j++) {
    let best = 0, c = -1;
    for (let k = 0; k < NC; k++) { const s = o0[(4 + k) * NA + j]; if (s > best) { best = s; c = k; } }
    if (best < conf) continue;
    const cx = o0[j], cy = o0[NA + j], w = o0[2 * NA + j], h = o0[3 * NA + j];
    cand.push({ j, c, score: best, box: [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2] });
  }
  cand.sort((a, b) => b.score - a.score);
  const keep = [];
  for (const d of cand) {
    if (keep.length >= maxDet) break;
    if (keep.every(k => k.c !== d.c || iou(k.box, d.box) < iouThr)) keep.push(d);
  }
  // masks: sigmoid(coef . proto) inside the box, painted low score first so the best detection wins
  const rgba = new Uint8ClampedArray(PS * PS * 4), owner = new Int16Array(PS * PS).fill(-1);
  const pp = PS * PS;
  keep.slice().reverse().forEach(d => {
    const coef = new Float32Array(NM);
    for (let m = 0; m < NM; m++) coef[m] = o0[(4 + NC + m) * NA + d.j];
    const x1 = Math.max(0, Math.floor(d.box[0] / 4)), y1 = Math.max(0, Math.floor(d.box[1] / 4));
    const x2 = Math.min(PS, Math.ceil(d.box[2] / 4)), y2 = Math.min(PS, Math.ceil(d.box[3] / 4));
    let area = 0; const [r, g, b] = RGB[d.c];
    for (let y = y1; y < y2; y++) for (let x = x1; x < x2; x++) {
      const p = y * PS + x; let v = 0;
      for (let m = 0; m < NM; m++) v += coef[m] * o1[m * pp + p];
      if (v > 0) { // sigmoid(v) > 0.5
        const q = p * 4; rgba[q] = r; rgba[q + 1] = g; rgba[q + 2] = b; rgba[q + 3] = 125; owner[p] = d.c; area++;
      }
    }
    d.maskCells = area;
  });
  return { dets: keep, rgba };
}

/* ---------------------------------------------------------------- drawing */
const maskCanvas = document.createElement("canvas");
const maskCtx = maskCanvas.getContext("2d");

/** Draw image region + detections on `canvas` (sized to the region aspect).
 *  overlayOnly: transparent canvas with masks and boxes only (the live video plays underneath). */
function render(canvas, src, sx, sy, sw, sh, pre, res, overlayOnly = false) {
  const maxW = Math.min(overlayOnly ? 720 : 1280, sw), scale = maxW / sw;
  const W = Math.round(sw * scale), H = Math.round(sh * scale);
  if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
  const ctx = canvas.getContext("2d");
  if (overlayOnly) ctx.clearRect(0, 0, W, H); else ctx.drawImage(src, sx, sy, sw, sh, 0, 0, W, H);
  // letterbox (model space) -> display: x_disp = (x_lb - px) / r * scale
  const PS = pre.g.ps, Z = pre.g.size;
  const k = scale / pre.r, ox = -pre.px * k, oy = -pre.py * k;
  if (maskCanvas.width !== PS) maskCanvas.width = maskCanvas.height = PS;
  maskCtx.putImageData(new ImageData(res.rgba, PS, PS), 0, 0);
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(maskCanvas, 0, 0, PS, PS, ox, oy, Z * k, Z * k);
  const fs = Math.max(12, Math.round(canvas.width / 45));
  ctx.font = `600 ${fs}px system-ui, sans-serif`; ctx.lineWidth = Math.max(2, canvas.width / 400);
  for (const d of res.dets) {
    const [x1, y1, x2, y2] = d.box.map((v, i) => v * k + (i % 2 ? oy : ox));
    ctx.strokeStyle = COLORS[d.c]; ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    const label = `${NAMES[d.c]} ${(d.score * 100).toFixed(0)}%`, tw = ctx.measureText(label).width + 10;
    const ty = y1 - fs - 6 < 0 ? y1 : y1 - fs - 6;
    ctx.fillStyle = COLORS[d.c]; ctx.fillRect(x1, ty, tw, fs + 6);
    ctx.fillStyle = "#fff"; ctx.fillText(label, x1 + 5, ty + fs);
  }
}

/* ---------------------------------------------------------------- analyse tab */
async function analyse(img) {
  if (!S.session || S.busy) return; S.busy = true;
  try {
    $("placeholder").classList.add("hidden");
    const t0 = performance.now();
    const w = img.naturalWidth || img.width, h = img.naturalHeight || img.height;
    const pre = preprocess(img, 0, 0, w, h);
    const { o0, o1, modelMs } = await infer(pre);
    const res = postprocess(o0, o1, S.conf);
    render($("view"), img, 0, 0, w, h, pre, res);
    const total = performance.now() - t0;
    $("kObjects").textContent = res.dets.length;
    $("kModel").textContent = modelMs.toFixed(0) + " ms";
    $("kTotal").textContent = total.toFixed(0) + " ms";
    showClasses(res.dets, pre);
    S.last = { img, pre, res };
  } catch (e) { console.error(e); setStatus("Error: " + e.message, "error"); }
  S.busy = false;
}

function showClasses(dets, pre) {
  const n = Array(NC).fill(0); dets.forEach(d => n[d.c]++);
  const max = Math.max(1, ...n);
  $("classBars").innerHTML = n.map((v, c) => v ? `<div class="bar"><span class="name"><i class="sw" style="background:${COLORS[c]}"></i>${NAMES[c]}</span>
    <span class="track"><i style="width:${(100 * v / max).toFixed(0)}%;background:${COLORS[c]}"></i></span><span class="n">${v}</span></div>` : "").join("");
  // Coastal-EcoAgent summary
  const eco = $("eco");
  if (!dets.length) { eco.classList.add("hidden"); return; }
  let kg = 0, tox = 0, rec = 0;
  dets.forEach(d => { kg += ECO[d.c][0]; tox += ECO[d.c][1]; rec += ECO[d.c][2]; });
  tox /= dets.length;
  const level = tox >= 7.5 || dets.length >= 15 ? ["Critical", "#c0392b", "clean within 24 h"]
              : tox >= 5 || dets.length >= 5 ? ["High", "#d98a00", "plan cleaning within 72 h"] : ["Moderate", "#1fa37a", "routine monitoring"];
  eco.innerHTML = `<h3>Coastal-EcoAgent</h3><span class="alert" style="background:${level[1]}">${level[0]}</span> ${level[2]}
    <div class="row3"><div class="kpi"><span class="k">Est. mass</span><span class="v">${kg.toFixed(2)}</span><span class="u">kg</span></div>
    <div class="kpi"><span class="k">Toxicity</span><span class="v">${tox.toFixed(1)}</span><span class="u">/ 10</span></div>
    <div class="kpi"><span class="k">Recyclable</span><span class="v">${(100 * rec / dets.length).toFixed(0)}</span><span class="u">%</span></div></div>
    <p class="hint">Mass and toxicity per item are expert assumptions, not measurements.</p>`;
  eco.classList.remove("hidden");
}

function loadImage(url) {
  return new Promise((ok, ko) => { const im = new Image(); im.onload = () => ok(im); im.onerror = ko; im.src = url; });
}

/* ---------------------------------------------------------------- live camera */
let stream = null;
async function toggleLive() {
  if (S.live) { S.live = false; stream?.getTracks().forEach(t => t.stop()); $("liveBtn").textContent = "Start camera"; return; }
  if (!S.session) return;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment", width: { ideal: 1280 }, height: { ideal: 1280 } }, audio: false });
  } catch (e) { alert("Camera unavailable: " + e.message + "\nOpen the https:// address."); return; }
  const v = $("video"); v.srcObject = stream; await v.play();
  S.live = true; $("liveBtn").textContent = "Stop camera"; $("livePlaceholder").classList.add("hidden");
  v.hidden = false;
  let ema = 0;
  while (S.live) {
    const fast = S.liveSize === 320;
    let session = S.session, g = G640;
    if (fast) {
      if (!S.liveSession) {
        $("liveFps").textContent = "Loading fast model…";
        try {
          S.liveSession = await ort.InferenceSession.create(await fetchModel(LIVE_URL), { executionProviders: [S.backend], graphOptimizationLevel: "all" });
        } catch (e) { console.error(e); S.liveSize = 640; $("liveRes").value = "640"; continue; }
        if (!S.live) break;
      }
      session = S.liveSession; g = geo(320);
    }
    const t0 = performance.now();
    const s = Math.min(v.videoWidth, v.videoHeight), sx = (v.videoWidth - s) / 2, sy = (v.videoHeight - s) / 2;
    const pre = preprocess(v, sx, sy, s, s, g);
    const { o0, o1 } = await infer(pre, session);
    const res = postprocess(o0, o1, S.conf, S.iou, 100, g);
    if (!S.live) break;
    render($("liveView"), v, sx, sy, s, s, pre, res, true);
    const fps = 1000 / (performance.now() - t0); ema = ema ? 0.8 * ema + 0.2 * fps : fps;
    $("liveFps").textContent = `${ema.toFixed(1)} FPS · ${res.dets.length} obj · ${g.size} px`;
    await new Promise(r => requestAnimationFrame(r));
  }
  v.hidden = true; $("liveView").getContext("2d").clearRect(0, 0, $("liveView").width, $("liveView").height);
}

/* ---------------------------------------------------------------- benchmark */
const pct = (a, p) => { const s = [...a].sort((x, y) => x - y); return s[Math.min(s.length - 1, Math.floor(p / 100 * s.length))]; };
const mean = a => a.reduce((x, y) => x + y, 0) / a.length;

function drawChart(series, warmIdx = -1) {
  const c = $("chart"), dpr = devicePixelRatio || 1, W = c.clientWidth, H = 160;
  c.width = W * dpr; c.height = H * dpr; const ctx = c.getContext("2d"); ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, W, H);
  if (!series.length) return;
  const max = Math.max(...series) * 1.1, min = 0, L = 40, B = 18, T = 8;
  ctx.strokeStyle = "#e6e6e6"; ctx.fillStyle = "#666"; ctx.font = "11px system-ui"; ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const y = T + (H - T - B) * i / 4, val = max - (max - min) * i / 4;
    ctx.beginPath(); ctx.moveTo(L, y); ctx.lineTo(W - 4, y); ctx.stroke(); ctx.fillText(val.toFixed(0), 4, y + 4);
  }
  ctx.fillText("ms", 4, H - 4); ctx.fillText("run →", W - 40, H - 4);
  ctx.strokeStyle = "#257de0"; ctx.lineWidth = 2; ctx.beginPath();
  series.forEach((v, i) => { const x = L + (W - L - 4) * i / Math.max(1, series.length - 1), y = T + (H - T - B) * (1 - v / max);
    i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
  ctx.stroke();
}

async function benchmark(sustainMin = 0) {
  if (!S.session || S.busy) return; S.busy = true;
  const btns = [$("benchBtn"), $("sustainBtn")]; btns.forEach(b => b.disabled = true);
  try {
    const img = await loadImage(SAMPLES[0]);
    const pre = preprocess(img, 0, 0, img.naturalWidth, img.naturalHeight);
    const nRuns = +$("nRuns").value, nWarm = +$("nWarm").value;
    const model = [], e2e = [], stamps = [];
    $("benchMsg").textContent = "Warming up…";
    for (let i = 0; i < nWarm; i++) await infer(pre);
    const tEnd = sustainMin ? performance.now() + sustainMin * 60e3 : Infinity, t00 = performance.now();
    for (let i = 0; sustainMin ? performance.now() < tEnd : i < nRuns; i++) {
      const t0 = performance.now();
      const p = preprocess(img, 0, 0, img.naturalWidth, img.naturalHeight);
      const r = await infer(p); postprocess(r.o0, r.o1, 0.25);
      model.push(r.modelMs); e2e.push(performance.now() - t0); stamps.push((performance.now() - t00) / 1000);
      const frac = sustainMin ? (performance.now() - t00) / (sustainMin * 60e3) : (i + 1) / nRuns;
      $("benchBar").style.width = (100 * Math.min(1, frac)).toFixed(1) + "%";
      if (i % 5 === 0) { $("benchMsg").textContent = `Run ${i + 1} · ${r.modelMs.toFixed(0)} ms`; drawChart(model); }
    }
    const res = summarise(model, e2e, stamps, sustainMin);
    S.bench = res; showBench(res); drawChart(model);
    $("benchMsg").textContent = `Done: ${model.length} runs at 640 × 640 on ${res.device.backend}.`;
    $("exportBtn").disabled = false;
  } catch (e) { console.error(e); $("benchMsg").textContent = "Error: " + e.message; }
  btns.forEach(b => b.disabled = false); S.busy = false;
}

function summarise(model, e2e, stamps, sustainMin) {
  const r = {
    date: new Date().toISOString(), input: "1x3x640x640 float32", runs: model.length,
    model_ms: { p50: pct(model, 50), p95: pct(model, 95), mean: mean(model), min: Math.min(...model), max: Math.max(...model) },
    end_to_end_ms: { p50: pct(e2e, 50), p95: pct(e2e, 95), mean: mean(e2e) },
    fps_model: 1000 / mean(model), fps_end_to_end: 1000 / mean(e2e),
    device: deviceInfo(), per_run_model_ms: model.map(v => +v.toFixed(2)), per_run_time_s: stamps.map(v => +v.toFixed(2)),
  };
  if (sustainMin) {
    const first = model.filter((_, i) => stamps[i] <= 60), last = model.filter((_, i) => stamps[i] >= stamps.at(-1) - 60);
    r.sustained = { minutes: sustainMin, first_minute_p50: pct(first, 50), last_minute_p50: pct(last, 50),
                    slowdown_pct: 100 * (pct(last, 50) / pct(first, 50) - 1) };
  }
  if (performance.memory) r.js_heap_mb = performance.memory.usedJSHeapSize / 2 ** 20;
  return r;
}

function showBench(r) {
  $("bP50").textContent = r.model_ms.p50.toFixed(0); $("bP95").textContent = r.model_ms.p95.toFixed(0);
  $("bFps").textContent = r.fps_model.toFixed(1); $("bE2E").textContent = r.end_to_end_ms.p50.toFixed(0);
  const rows = [["Runs", r.runs], ["Backend", r.device.backend], ["Model latency mean / min / max",
    `${r.model_ms.mean.toFixed(1)} / ${r.model_ms.min.toFixed(1)} / ${r.model_ms.max.toFixed(1)} ms`],
    ["End-to-end p50 / p95", `${r.end_to_end_ms.p50.toFixed(1)} / ${r.end_to_end_ms.p95.toFixed(1)} ms`],
    ["End-to-end FPS", r.fps_end_to_end.toFixed(2)]];
  if (r.sustained) rows.push(["Thermal: p50 first → last minute", `${r.sustained.first_minute_p50.toFixed(0)} → ${r.sustained.last_minute_p50.toFixed(0)} ms (${r.sustained.slowdown_pct >= 0 ? "+" : ""}${r.sustained.slowdown_pct.toFixed(0)} %)`]);
  if (r.js_heap_mb) rows.push(["JS heap used", r.js_heap_mb.toFixed(0) + " MB"]);
  rows.push(["Battery", batteryText]);
  $("benchTable").innerHTML = rows.map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join("");
}

function exportBench() {
  const blob = new Blob([JSON.stringify(S.bench, null, 2)], { type: "application/json" });
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob);
  a.download = `rombatakaya_phone_benchmark_${Date.now()}.json`; a.click();
}

/* ---------------------------------------------------------------- device info */
let batteryText = "n/a", gpuText = "–";
function deviceInfo() {
  return { userAgent: navigator.userAgent, cores: navigator.hardwareConcurrency, device_memory_gb: navigator.deviceMemory,
           backend: S.backend === "webgpu" ? "WebGPU (GPU)" : `WebAssembly CPU, ${S.threads} threads`, gpu: gpuText,
           cross_origin_isolated: self.crossOriginIsolated, model: MODEL_URL, model_size_mb: +S.modelMB.toFixed(1),
           model_load_and_compile_ms: Math.round(S.loadMs), self_test: S.selfTest, battery: batteryText, ort_version: ort.env.versions?.web || "" };
}
async function fillDevice() {
  try { if (navigator.gpu) { const a = await navigator.gpu.requestAdapter(); const i = a?.info || {}; gpuText = [i.vendor, i.architecture, i.device].filter(Boolean).join(" ") || "available"; } } catch (_) {}
  try { if (navigator.getBattery) { const b = await navigator.getBattery(); const upd = () => batteryText = `${Math.round(b.level * 100)} %${b.charging ? " (charging)" : ""}`; upd(); b.onlevelchange = b.onchargingchange = upd; } } catch (_) {}
  const d = deviceInfo();
  const rows = [["Backend", d.backend], ["GPU", d.gpu], ["CPU cores", d.cores], ["Device memory", d.device_memory_gb ? d.device_memory_gb + " GB" : "n/a"],
    ["Cross-origin isolated", d.cross_origin_isolated ? "yes (multi-thread)" : "no (1 thread)"], ["Model file", `${d.model_size_mb} MB, FP32 ONNX`],
    ["Load + compile", d.model_load_and_compile_ms + " ms"], ["Self-test", (S.selfTest || []).join("<br>") || "–"], ["Battery", d.battery], ["Runtime", "ONNX Runtime Web " + d.ort_version], ["Browser", d.userAgent]];
  $("deviceTable").innerHTML = rows.map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join("");
}

/* ---------------------------------------------------------------- wiring */
document.querySelectorAll(".tab").forEach(t => t.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach(x => x.classList.toggle("active", x === t));
  document.querySelectorAll(".panel").forEach(p => p.classList.toggle("active", p.id === "tab-" + t.dataset.tab));
  if (t.dataset.tab !== "live" && S.live) toggleLive();
  if (t.dataset.tab === "about") fillDevice();
}));
/* ---- user images: camera, gallery (several at once), image URL (downloaded by the laptop), clipboard paste */
function pickMsg(text) { const m = $("pickMsg"); m.textContent = text || ""; m.classList.toggle("hidden", !text); }

/** Put user images at the front of the thumbnail strip and analyse the first one. */
async function addUserImages(urls, label) {
  if (!urls.length) return;
  const strip = $("samples");
  const thumbs = urls.map((u, i) => {
    const im = document.createElement("img");
    im.src = u; im.className = "user"; im.alt = `${label} ${i + 1}`;
    return im;
  });
  strip.prepend(...thumbs); strip.scrollLeft = 0;
  document.querySelectorAll(".samples img").forEach(x => x.classList.toggle("sel", x === thumbs[0]));
  pickMsg(urls.length > 1 ? `${urls.length} images added: tap a thumbnail to analyse the next one.` : "");
  try { analyse(await loadImage(urls[0])); } catch (_) { pickMsg("This file is not an image the browser can read."); }
}
const filesToUrls = files => [...files].filter(f => f.type.startsWith("image/")).map(f => URL.createObjectURL(f));
$("camInput").addEventListener("change", e => { addUserImages(filesToUrls(e.target.files), "Camera photo"); e.target.value = ""; });
$("galInput").addEventListener("change", e => { addUserImages(filesToUrls(e.target.files), "Gallery photo"); e.target.value = ""; });
$("urlBtn").addEventListener("click", () => { $("urlForm").classList.toggle("hidden"); $("urlField").focus(); });
$("urlForm").addEventListener("submit", async e => {
  e.preventDefault();
  const u = $("urlField").value.trim(); if (!u) return;
  pickMsg("Downloading the image through the laptop…");
  try {
    const r = await fetch("fetch?url=" + encodeURIComponent(u));
    if (!r.ok) throw new Error(await r.text());
    addUserImages([URL.createObjectURL(await r.blob())], "Web image");
    $("urlForm").classList.add("hidden"); $("urlField").value = "";
  } catch (err) {
    pickMsg("Could not load it: " + (err.message || err) + ". Use the image's own address (long-press the picture → Copy image address), "
      + "or save the picture to the phone and use Gallery. The laptop needs internet for links.");
  }
});
document.addEventListener("paste", e => {
  const files = [...(e.clipboardData?.items || [])].filter(i => i.type.startsWith("image/")).map(i => i.getAsFile());
  if (files.length) addUserImages(filesToUrls(files), "Pasted image");
});
$("samples").innerHTML = SAMPLES.map((s, i) => `<img src="${s}" alt="Drone test image ${i + 1}" data-i="${i}">`).join("");
$("samples").addEventListener("click", async e => {
  if (e.target.tagName !== "IMG") return;
  document.querySelectorAll(".samples img").forEach(x => x.classList.toggle("sel", x === e.target));
  analyse(await loadImage(e.target.src));
});
$("conf").addEventListener("input", e => { S.conf = +e.target.value; $("confVal").textContent = S.conf.toFixed(2); });
$("conf").addEventListener("change", () => { if (S.last) analyse(S.last.img); });
$("liveBtn").addEventListener("click", toggleLive);
$("liveRes").addEventListener("change", e => { S.liveSize = +e.target.value; });
$("benchBtn").addEventListener("click", () => benchmark(0));
$("sustainBtn").addEventListener("click", () => benchmark(+$("nMinutes").value));
$("exportBtn").addEventListener("click", exportBench);
// ONNX Runtime initialises its WebAssembly once per page: change backend by reloading with ?backend=...
$("reloadBtn").addEventListener("click", () => { location.search = "?backend=" + $("backend").value; });
const urlBackend = new URLSearchParams(location.search).get("backend");
if (["auto", "webgpu", "wasm"].includes(urlBackend)) $("backend").value = urlBackend;
window.addEventListener("resize", () => S.bench && drawChart(S.bench.per_run_model_ms));

loadModel().then(async () => { if (S.session) { const im = await loadImage(SAMPLES[0]); document.querySelector(".samples img")?.classList.add("sel"); analyse(im); } });
