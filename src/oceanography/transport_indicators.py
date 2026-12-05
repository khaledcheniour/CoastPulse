"""CoastPulse §6.2 + §6.3 — in-memory ocean-current & wind transport indicators.

Pipeline
--------
1. Load coastline segments (GeoPackage, metric CRS).
2. Compute midpoint + unit seaward normal (n_x, n_y) per segment
   (true east/north components; seaward side checked against a land polygon).
3. Stream surface currents (Copernicus Marine, ARCO/Zarr) and 10 m wind
   (Open-Meteo by default, or ERA5 via the CDS API) into memory — no netCDF written to disk.
4. Interpolate (u, v) and (u10, v10) to midpoints.
5. u_onshore = u·(−n_x) + v·(−n_y);  w_onshore = u10·(−n_x) + v10·(−n_y)
   drift_onshore = max(0, u_onshore) + α·max(0, w_onshore)
6. Aggregate over time and write one GeoPackage of per-segment indicators
   (+ a JSON sidecar with run metadata).

Run from the CoastPulse folder:

    python -m src.oceanography.transport_indicators --start 2025-01-01 --end 2025-12-31

Near-real-time run (last 7 days up to today, Open-Meteo wind + Copernicus analysis):

    python -m src.oceanography.transport_indicators --last-days 7
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from src.data_acquisition.copernicus_currents import DEFAULT_CURRENT_DATASET, open_surface_currents
from src.data_acquisition.era5_wind import DEFAULT_HOURS, ERA5_DATASET, fetch_era5_wind
from src.data_acquisition.openmeteo_wind import DATASET_LABEL as OPENMETEO_DATASET, fetch_openmeteo_wind
from src.geospatial.segment_geometry import compute_midpoints_and_normals, load_land
from src.oceanography.onshore import DEFAULT_ALPHA, compute_transport_indicators
from src.oceanography.sampling import sample_vectors

log = logging.getLogger("coastpulse.transport")

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SEGMENTS = ROOT / "data/processed/coastline_segments/coastline_tun.gpkg"
DEFAULT_OUT_DIR = ROOT / "data/processed/environmental_indicators"


def _load_env() -> None:
    """Pick up credentials from CoastPulse/.env and CoastPulse/.cdsapirc if present."""
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    rc = ROOT / ".cdsapirc"
    if "CDSAPI_RC" not in os.environ and rc.exists() and rc.stat().st_size > 0:
        os.environ["CDSAPI_RC"] = str(rc)


def resolve_period(args: argparse.Namespace) -> None:
    """--last-days N overrides --start/--end with [today - N + 1, today] (UTC)."""
    if getattr(args, "last_days", None):
        today = pd.Timestamp.utcnow().tz_localize(None).normalize()
        args.start = (today - pd.Timedelta(days=args.last_days - 1)).strftime("%Y-%m-%d")
        args.end = today.strftime("%Y-%m-%d")


def fetch_wind(bbox, args):
    if args.wind_source == "era5":
        return fetch_era5_wind(bbox, args.start, args.end, hours=tuple(args.wind_hours)), ERA5_DATASET
    return fetch_openmeteo_wind(bbox, args.start, args.end, hours=tuple(args.wind_hours)), OPENMETEO_DATASET


def run(args: argparse.Namespace) -> gpd.GeoDataFrame:
    resolve_period(args)
    segs = gpd.read_file(args.segments)
    log.info("Loaded %d segments (%s)", len(segs), segs.crs)

    bounds_ll = tuple(segs.to_crs(4326).total_bounds)
    land = load_land(bounds_ll, args.land)
    geom = compute_midpoints_and_normals(segs, land)
    out = segs.join(geom)

    pad = args.pad_deg
    bbox = (bounds_ll[0] - pad, bounds_ll[1] - pad, bounds_ll[2] + pad, bounds_ll[3] + pad)
    lon, lat = geom["mid_lon"].values, geom["mid_lat"].values

    currents_s = wind_s = None
    wind_dataset = None
    if not args.geometry_only:
        if not args.skip_currents:
            cur = open_surface_currents(bbox, args.start, args.end, args.current_dataset)
            currents_s = sample_vectors(cur, lon, lat, max_fallback_km=args.current_fallback_km)
            del cur
        if not args.skip_wind:
            wnd, wind_dataset = fetch_wind(bbox, args)
            wind_s = sample_vectors(wnd, lon, lat, max_fallback_km=args.wind_fallback_km)
            del wnd
        ind = compute_transport_indicators(
            currents_s, wind_s, geom["n_x"].values, geom["n_y"].values,
            alpha=args.alpha, strong_wind_ms=args.strong_wind,
        )
        ind.index = out.index
        out = out.join(ind)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = "segment_normals" if args.geometry_only else f"transport_indicators_{args.start}_{args.end}"
    gpkg = out_dir / f"{stem}.gpkg"
    out.to_file(gpkg, layer="segment_transport", driver="GPKG")

    meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "segments": str(args.segments),
        "n_segments": int(len(out)),
        "period": [args.start, args.end],
        "bbox_wgs84": [round(b, 4) for b in bbox],
        "current_dataset": None if (args.geometry_only or args.skip_currents) else args.current_dataset,
        "wind_dataset": wind_dataset,
        "wind_hours_utc": list(args.wind_hours),
        "alpha_windage": args.alpha,
        "strong_wind_ms": args.strong_wind,
        "temporal_resolution": "daily means (vector components), drift computed per day then averaged",
        "normal_convention": "n = unit seaward normal (east, north); inward = -n; positive onshore = towards coast",
        "land_source": args.land or "Natural Earth 10m land",
        "normal_sources": geom["normal_source"].value_counts().to_dict(),
        "n_normal_local_disagrees_with_chain": int((~geom["normal_local_agrees"]).sum()),
        "n_normal_ambiguous": int(geom["normal_ambiguous"].sum()),
        "n_duplicate_geometries": int(segs.geometry.normalize().to_wkb().duplicated().sum()),
    }
    if currents_s is not None:
        meta["current_sample_methods"] = pd.Series(currents_s["sample_method"].values).value_counts().to_dict()
    if wind_s is not None:
        meta["wind_sample_methods"] = pd.Series(wind_s["sample_method"].values).value_counts().to_dict()
    gpkg.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    log.info("Wrote %s", gpkg)
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--segments", default=str(DEFAULT_SEGMENTS))
    p.add_argument("--start", default="2025-01-01")
    p.add_argument("--end", default="2025-12-31")
    p.add_argument("--last-days", type=int, default=None,
                   help="near-real-time: use the last N days up to today (overrides --start/--end)")
    p.add_argument("--wind-source", choices=["openmeteo", "era5"], default="openmeteo",
                   help="openmeteo: seconds, near real time (default); era5: CDS queue, ~5-day lag")
    p.add_argument("--alpha", type=float, default=DEFAULT_ALPHA, help="windage coefficient")
    p.add_argument("--strong-wind", type=float, default=8.0, help="strong onshore wind threshold (m/s)")
    p.add_argument("--current-dataset", default=DEFAULT_CURRENT_DATASET)
    p.add_argument("--wind-hours", nargs="+", default=list(DEFAULT_HOURS))
    p.add_argument("--current-fallback-km", type=float, default=10.0,
                   help="max distance to nearest valid sea cell when bilinear hits the land mask")
    p.add_argument("--wind-fallback-km", type=float, default=30.0)
    p.add_argument("--pad-deg", type=float, default=0.5, help="bbox padding around segments")
    p.add_argument("--land", default=None,
                   help="land polygon file for the seaward test (default: Natural Earth 10m, streamed)")
    p.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    p.add_argument("--geometry-only", action="store_true",
                   help="only compute midpoints + seaward normals (no API calls)")
    p.add_argument("--skip-currents", action="store_true")
    p.add_argument("--skip-wind", action="store_true")
    return p


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    _load_env()
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
