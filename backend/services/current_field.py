"""Surface-current vector field for the map, fetched live from Copernicus Marine.

Two modes:

* ``live``   - the hourly surface product (``HOURLY_SURFACE_DATASET``), averaged over
  the last ``hours`` hours up to now (UTC). Cached per clock hour, so the map
  refreshes on its own as new model hours appear.
* ``period`` - the daily product averaged over a date range (e.g. the period of
  the loaded indicator run).

The field is streamed in memory (no file on disk) and returned as sea-cell vectors.
"""

from __future__ import annotations

import logging
import threading
from functools import lru_cache

import numpy as np
import pandas as pd

from src.data_acquisition.copernicus_currents import (
    DEFAULT_CURRENT_DATASET,
    HOURLY_SURFACE_DATASET,
    open_surface_currents,
)
from src.oceanography.transport_indicators import _load_env

log = logging.getLogger(__name__)
_lock = threading.Lock()


def _vectors(ds, stride: int) -> dict:
    mean = ds.mean("time", skipna=True)
    if stride > 1:
        mean = mean.coarsen(latitude=stride, longitude=stride, boundary="trim").mean()
    lon2, lat2 = np.meshgrid(mean["longitude"].values, mean["latitude"].values)
    u, v = mean["u"].values, mean["v"].values
    ok = np.isfinite(u) & np.isfinite(v)
    speed = np.hypot(u, v)
    points = np.column_stack([lon2[ok], lat2[ok], u[ok], v[ok]]).round(5)
    lon, lat = mean["longitude"].values, mean["latitude"].values
    return {
        "grid_step_deg": float(abs(lon[1] - lon[0])),
        "bbox": [round(float(x), 3) for x in (lon.min(), lat.min(), lon.max(), lat.max())],
        "n_vectors": int(ok.sum()),
        "speed_max": round(float(np.nanmax(speed)), 4),
        "speed_p95": round(float(np.nanpercentile(speed[ok], 95)), 4),
        "points": points.tolist(),  # [lon, lat, u (m/s east), v (m/s north)]
    }


@lru_cache(maxsize=8)
def _fetch_period(bbox: tuple, start: str, end: str, dataset_id: str, stride: int) -> dict:
    _load_env()
    ds = open_surface_currents(bbox, start, end, dataset_id)
    return {
        "source": "Copernicus Marine Service",
        "mode": "period",
        "dataset_id": dataset_id,
        "period": [start, end],
        "statistic": "time-mean of daily surface velocity (top model level ~1 m)",
        **_vectors(ds, stride),
    }


@lru_cache(maxsize=8)
def _fetch_live(bbox: tuple, hour_key: str, hours: int, stride: int) -> dict:
    """``hour_key`` is the current UTC hour: it only exists to expire the cache hourly."""
    _load_env()
    end = pd.Timestamp(hour_key)
    start = end - pd.Timedelta(hours=hours - 1)
    ds = open_surface_currents(bbox, start.isoformat(), end.isoformat(), HOURLY_SURFACE_DATASET)
    t = pd.to_datetime(ds["time"].values)
    return {
        "source": "Copernicus Marine Service",
        "mode": "live",
        "dataset_id": HOURLY_SURFACE_DATASET,
        "period": [t.min().strftime("%Y-%m-%d %H:%M"), t.max().strftime("%Y-%m-%d %H:%M")],
        "statistic": f"mean of the last {len(t)} hourly surface fields up to now (UTC)",
        "valid_until": t.max().isoformat(),
        **_vectors(ds, stride),
    }


def _round_bbox(bbox) -> tuple:
    return tuple(round(float(b), 3) for b in bbox)


def current_field(bbox, start: str, end: str, dataset_id: str = DEFAULT_CURRENT_DATASET,
                  stride: int = 2) -> dict:
    with _lock:  # one Copernicus download at a time
        return _fetch_period(_round_bbox(bbox), start, end, dataset_id, stride)


def live_current_field(bbox, hours: int = 24, stride: int = 2) -> dict:
    hour_key = pd.Timestamp.utcnow().tz_localize(None).floor("h").isoformat()
    with _lock:
        return _fetch_live(_round_bbox(bbox), hour_key, hours, stride)
