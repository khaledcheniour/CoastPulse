"""10 m wind from Open-Meteo (open data, free, no API key), in memory.

Why this instead of ERA5/CDS: the CDS API queues requests (minutes to hours for a
whole-country week) and ERA5 lags real time by ~5 days. Open-Meteo answers in
seconds and covers the past ~3 months *and* the next days from its forecast API
(ECMWF IFS / ICON / GFS blend); older dates come from its archive API, which
is itself built on ERA5, so the two sources are consistent.

Returns the same layout as ``era5_wind.fetch_era5_wind``: ``u`` / ``v`` (m/s,
eastward / northward) on dims ``(time, latitude, longitude)``.

Licence: Open-Meteo data is CC BY 4.0; the free API is for non-commercial use.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
import xarray as xr

log = logging.getLogger(__name__)

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_PAST_DAYS = 92          # the forecast API serves this many past days
POINTS_PER_REQUEST = 100         # multi-location requests, kept well under URL limits
DATASET_LABEL = "open-meteo 10m wind (forecast/archive API)"


def _grid(bbox, step):
    min_lon, min_lat, max_lon, max_lat = bbox
    lons = np.round(np.arange(min_lon, max_lon + 1e-9, step), 4)
    lats = np.round(np.arange(min_lat, max_lat + 1e-9, step), 4)
    return lons, lats


def _endpoint(start: pd.Timestamp) -> str:
    oldest_forecast = pd.Timestamp.utcnow().tz_localize(None).normalize() - pd.Timedelta(days=FORECAST_PAST_DAYS - 1)
    return FORECAST_URL if start >= oldest_forecast else ARCHIVE_URL


def _get(url: str, params: dict, retries: int = 4) -> list[dict]:
    for attempt in range(retries):
        r = requests.get(url, params=params, timeout=120)
        if r.status_code == 429 and attempt < retries - 1:  # rate limited: back off
            time.sleep(5 * (attempt + 1))
            continue
        if not r.ok:
            raise RuntimeError(f"Open-Meteo {r.status_code}: {r.text[:300]}")
        out = r.json()
        return out if isinstance(out, list) else [out]
    raise RuntimeError("Open-Meteo: too many retries")


def fetch_openmeteo_wind(
    bbox: tuple[float, float, float, float],
    start: str,
    end: str,
    step_deg: float = 0.25,
    hours: tuple[str, ...] | None = None,
    max_workers: int = 3,
) -> xr.Dataset:
    """Hourly 10 m wind on a regular ``step_deg`` grid covering ``bbox``.

    ``hours`` (e.g. ``("00:00", "06:00")``) keeps only those UTC hours; ``None`` keeps all.
    """
    s, e = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    url = _endpoint(s)
    lons, lats = _grid(bbox, step_deg)
    lon2, lat2 = np.meshgrid(lons, lats)
    pts = np.column_stack([lat2.ravel(), lon2.ravel()])
    chunks = [pts[i:i + POINTS_PER_REQUEST] for i in range(0, len(pts), POINTS_PER_REQUEST)]
    log.info("Open-Meteo %s: %d points (%d requests) %s..%s",
             "forecast" if url == FORECAST_URL else "archive", len(pts), len(chunks), s.date(), e.date())

    def one(chunk):
        params = {
            "latitude": ",".join(f"{v:.4f}" for v in chunk[:, 0]),
            "longitude": ",".join(f"{v:.4f}" for v in chunk[:, 1]),
            "hourly": "wind_speed_10m,wind_direction_10m",
            "wind_speed_unit": "ms",
            "timezone": "UTC",
            "start_date": s.strftime("%Y-%m-%d"),
            "end_date": e.strftime("%Y-%m-%d"),
            "cell_selection": "sea",  # prefer sea grid cells along the coast
        }
        return _get(url, params)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        results = [loc for part in pool.map(one, chunks) for loc in part]

    times = pd.to_datetime(results[0]["hourly"]["time"]).astype("datetime64[ns]")
    spd = np.array([r["hourly"]["wind_speed_10m"] for r in results], dtype=float)
    deg = np.array([r["hourly"]["wind_direction_10m"] for r in results], dtype=float)
    # Meteorological convention: direction the wind blows FROM -> components it blows TO.
    rad = np.deg2rad(deg)
    u = (-spd * np.sin(rad)).T.reshape(len(times), len(lats), len(lons))
    v = (-spd * np.cos(rad)).T.reshape(len(times), len(lats), len(lons))

    ds = xr.Dataset(
        {"u": (("time", "latitude", "longitude"), u.astype("float32")),
         "v": (("time", "latitude", "longitude"), v.astype("float32"))},
        coords={"time": times, "latitude": lats, "longitude": lons},
        attrs={"source": DATASET_LABEL, "endpoint": url},
    )
    if hours:
        keep = ds["time"].dt.strftime("%H:%M").isin(list(hours))
        ds = ds.sel(time=keep)
    # The forecast API returns NaN for hours that are not available yet.
    ds = ds.dropna("time", how="all")
    log.info("Wind loaded: %s, %.1f MB", dict(ds.sizes), ds.nbytes / 1e6)
    return ds
