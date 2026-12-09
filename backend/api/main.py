"""CoastPulse API - Stage 1 coastal risk overview.

Run from the CoastPulse folder:

    python -m uvicorn backend.api.main:app --reload --port 8000

Override the indicator layer with COASTPULSE_INDICATORS=<path to .gpkg>.
"""

from __future__ import annotations

import logging
import threading
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

from backend.services.data_store import Store

logging.basicConfig(level=logging.INFO)

app = FastAPI(title="CoastPulse API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

_store: Store | None = None


def store() -> Store:
    global _store
    if _store is None:
        try:
            _store = Store.load()
        except FileNotFoundError as e:
            raise HTTPException(503, str(e))
    return _store


@app.get("/health")
def health():
    return {"status": "ok", "data_loaded": _store is not None}


@app.get("/meta")
def meta():
    return store().meta()


@app.get("/segments")
def segments():
    """All scored segments as GeoJSON (simplified, EPSG:4326, short property keys:
    c=risk_class 0-4, s=risk_score, p=priority_score, t=beach type, pa=protected, d=drift)."""
    return Response(store().geojson, media_type="application/geo+json",
                    headers={"Cache-Control": "max-age=300"})


@app.get("/segments/{segment_id}")
def segment(segment_id: int):
    s = store()
    if segment_id not in s.segments.index:
        raise HTTPException(404, f"segment {segment_id} not found")
    return s.segment(segment_id)


@app.get("/stats")
def stats(beach_type: list[str] | None = Query(None), protected: bool | None = None):
    s = store()
    mask = None
    seg = s.segments
    if beach_type:
        mask = seg["type"].isin(beach_type)
    if protected is not None:
        m2 = (seg["protected_area"].fillna(0) == 1) == protected
        mask = m2 if mask is None else mask & m2
    return s.stats(mask)


@app.get("/hotspots")
def hotspots(limit: int = 50):
    hs = store().hotspots
    return [] if hs.empty else hs.head(limit).to_dict(orient="records")


@app.get("/currents/field")
def currents_field(
    mode: str = Query("live", pattern="^(live|period)$"),
    hours: int = Query(24, ge=1, le=72, description="live mode: average of the last N hourly fields"),
    start: str | None = None,
    end: str | None = None,
    pad: float = Query(1.0, ge=0.0, le=3.0, description="degrees added around the coastline"),
    stride: int = Query(2, ge=1, le=6),
):
    """Real Copernicus surface-current vectors for the map overlay.

    mode=live (default): mean of the last ``hours`` hourly analysis fields up to now.
    mode=period: daily mean over start..end (defaults to the loaded indicator run period).
    """
    from backend.services.current_field import current_field, live_current_field

    s = store()
    b = s.segments.total_bounds
    bbox = (b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad)
    try:
        if mode == "live":
            return live_current_field(bbox, hours=hours, stride=stride)
        period = s.run_meta.get("period") or [None, None]
        start, end = start or period[0], end or period[1]
        if not (start and end):
            raise HTTPException(400, "No period: pass start and end (YYYY-MM-DD)")
        dataset = s.run_meta.get("current_dataset") or None
        return current_field(bbox, start, end, **({"dataset_id": dataset} if dataset else {}), stride=stride)
    except HTTPException:
        raise
    except Exception as e:  # surface API/credential problems to the UI
        raise HTTPException(502, f"Copernicus Marine request failed: {e}")


@app.post("/reload")
def reload():
    """Reload after a new indicator run has been written."""
    global _store
    _store = None
    return store().meta()


# ---------------------------------------------------------------- near-real-time refresh
_refresh = {"state": "idle", "days": None, "started_utc": None, "finished_utc": None, "error": None}
_refresh_lock = threading.Lock()


def _run_refresh(days: int) -> None:
    global _store
    from src.oceanography.transport_indicators import _load_env, build_parser, run

    try:
        _load_env()
        run(build_parser().parse_args(["--last-days", str(days)]))
        _store = None
        store()
        _refresh.update(state="done", error=None)
    except Exception as e:  # report to the UI instead of dying silently
        logging.exception("refresh failed")
        _refresh.update(state="error", error=str(e))
    finally:
        _refresh["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")


@app.post("/refresh")
def refresh(days: int = Query(7, ge=1, le=60)):
    """Recompute the transport indicators for the last ``days`` days up to today
    (Copernicus currents + Open-Meteo wind), then reload the scores. Runs in the background."""
    with _refresh_lock:
        if _refresh["state"] == "running":
            return _refresh
        _refresh.update(state="running", days=days, error=None, finished_utc=None,
                        started_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        threading.Thread(target=_run_refresh, args=(days,), daemon=True).start()
    return _refresh


@app.get("/refresh")
def refresh_status():
    return _refresh


# ---------------------------------------------------------------- P6 AutoML scientific agent
# The dashboard reads the agent's results and can launch it (src/automl_agent/agent.py) as a subprocess.
import json  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

_ROOT = Path(__file__).resolve().parents[2]
_AUTOML = _ROOT / "reports" / "automl"
_AGENT_LOG = _AUTOML / "agent_run.log"
_agent = {"state": "idle", "mode": None, "only": [], "started_utc": None, "finished_utc": None,
          "returncode": None, "proc": None}
_agent_lock = threading.Lock()
_NOISE = ("Warning", "warnings.warn", "xFormers", "%|")


def _agent_watch(proc: subprocess.Popen) -> None:
    rc = proc.wait()
    _agent.update(state="done" if rc == 0 else "error", returncode=rc, proc=None,
                  finished_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))


def _agent_public() -> dict:
    lines = []
    if _AGENT_LOG.exists():
        lines = [l for l in _AGENT_LOG.read_text(encoding="utf-8", errors="replace").splitlines()
                 if l.strip() and not any(n in l for n in _NOISE)]
    current = next((l.split("launching", 1)[1].strip(" …") for l in reversed(lines) if "launching" in l), None)
    return {k: v for k, v in _agent.items() if k != "proc"} | {"log": lines[-60:], "current": current}


@app.get("/automl")
def automl_results():
    """Experiments, seed statistics, Pareto front and decision written by the agent."""
    f = _AUTOML / "summary.json"
    if not f.exists():
        raise HTTPException(404, "No agent results yet: run src/automl_agent/agent.py")
    data = json.loads(f.read_text(encoding="utf-8"))
    data["updated_utc"] = datetime.fromtimestamp(f.stat().st_mtime, timezone.utc).isoformat(timespec="seconds")
    data["energy_file"] = (_AUTOML / "energy_measurements.json").exists()
    return data


@app.get("/automl/status")
def automl_status():
    return _agent_public()


@app.post("/automl/run")
def automl_run(mode: str = Query("report", pattern="^(report|run)$"), only: list[str] = Query(default=[])):
    """mode=report: rebuild tables / Pareto from the log (seconds). mode=run: launch the experiments that are not
    in the log yet; with ``only`` the listed experiments are removed from the log first and re-run live."""
    with _agent_lock:
        if _agent["state"] == "running":
            return _agent_public()
        log = _AUTOML / "experiments.jsonl"
        if mode == "run" and only and log.exists():
            known = {json.loads(l)["id"] for l in log.read_text(encoding="utf-8").splitlines() if l.strip()}
            bad = [o for o in only if o not in known]
            if bad:
                raise HTTPException(400, f"unknown experiment id(s): {bad}")
            keep = [l for l in log.read_text(encoding="utf-8").splitlines() if l.strip() and json.loads(l)["id"] not in only]
            log.write_text("\n".join(keep) + "\n", encoding="utf-8")
        cmd = [sys.executable, "-u", str(_ROOT / "src" / "automl_agent" / "agent.py")]
        cmd += ["--report"] if mode == "report" else (["--only", *only] if only else [])
        _AUTOML.mkdir(parents=True, exist_ok=True)
        out = open(_AGENT_LOG, "w", encoding="utf-8")
        proc = subprocess.Popen(cmd, cwd=_ROOT, stdout=out, stderr=subprocess.STDOUT,
                                env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        _agent.update(state="running", mode=mode, only=only, returncode=None, proc=proc, finished_utc=None,
                      started_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        threading.Thread(target=_agent_watch, args=(proc,), daemon=True).start()
    return _agent_public()
