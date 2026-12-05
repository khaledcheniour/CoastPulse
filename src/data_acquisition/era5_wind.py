"""ERA5 10 m wind from the ECMWF Climate Data Store, streamed in memory.

``cdsapi`` normally writes the result to a file; here the job is submitted with
``cdsapi`` and the finished result is fetched from its URL straight into a
``BytesIO`` buffer and opened with ``h5netcdf`` — nothing is written to disk.

Credentials: ``~/.cdsapirc``, the ``CDSAPI_URL`` / ``CDSAPI_KEY`` env vars, or a
``.cdsapirc`` file pointed to by ``CDSAPI_RC``.
"""

from __future__ import annotations

import calendar
import io
import logging
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests
import xarray as xr

log = logging.getLogger(__name__)

ERA5_DATASET = "reanalysis-era5-single-levels"
DEFAULT_HOURS = ("00:00", "06:00", "12:00", "18:00")


def _month_chunks(start: str, end: str) -> list[tuple[int, int, list[int]]]:
    """Split [start, end] into (year, month, days) requests."""
    s, e = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    chunks = []
    for month_start in pd.date_range(s.replace(day=1), e, freq="MS"):
        y, m = month_start.year, month_start.month
        first = s.day if (y, m) == (s.year, s.month) else 1
        last = e.day if (y, m) == (e.year, e.month) else calendar.monthrange(y, m)[1]
        chunks.append((y, m, list(range(first, last + 1))))
    return chunks


def _open_bytes(payload: bytes) -> xr.Dataset:
    """Open a netCDF (or a zip of netCDFs) held in memory."""
    if payload[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(payload)) as zf:
            parts = [
                xr.open_dataset(io.BytesIO(zf.read(name)), engine="h5netcdf").load()
                for name in zf.namelist() if name.endswith(".nc")
            ]
        return xr.merge(parts, compat="override")
    return xr.open_dataset(io.BytesIO(payload), engine="h5netcdf").load()


def _normalise(ds: xr.Dataset) -> xr.Dataset:
    if "valid_time" in ds.dims or "valid_time" in ds.coords:
        ds = ds.rename({"valid_time": "time"})
    ds = ds.drop_vars([c for c in ("number", "expver") if c in ds.variables], errors="ignore")
    ds = ds.rename({"u10": "u", "v10": "v"})[["u", "v"]]
    return ds.sortby("latitude")  # ERA5 is north->south; make it ascending


def fetch_era5_wind(
    bbox: tuple[float, float, float, float],
    start: str,
    end: str,
    hours: tuple[str, ...] = DEFAULT_HOURS,
    max_workers: int = 4,
    client=None,
) -> xr.Dataset:
    """Return an in-memory Dataset with ``u`` / ``v`` (10 m wind, m/s) on dims
    ``(time, latitude, longitude)``. One CDS request per calendar month,
    submitted in parallel.
    """
    import cdsapi  # imported lazily: optional dependency

    client = client or cdsapi.Client(quiet=True, progress=False)
    min_lon, min_lat, max_lon, max_lat = bbox

    def one_month(chunk):
        y, m, days = chunk
        request = {
            "product_type": ["reanalysis"],
            "variable": ["10m_u_component_of_wind", "10m_v_component_of_wind"],
            "year": [str(y)],
            "month": [f"{m:02d}"],
            "day": [f"{d:02d}" for d in days],
            "time": list(hours),
            "area": [max_lat, min_lon, min_lat, max_lon],  # N, W, S, E
            "data_format": "netcdf",
            "download_format": "unarchived",
        }
        log.info("CDS request ERA5 %d-%02d (%d days)", y, m, len(days))
        result = client.retrieve(ERA5_DATASET, request)  # no target -> no file
        url = result.location
        resp = requests.get(url, timeout=600)
        resp.raise_for_status()
        return _normalise(_open_bytes(resp.content))

    chunks = _month_chunks(start, end)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        parts = list(pool.map(one_month, chunks))
    ds = xr.concat(parts, dim="time").sortby("time")
    log.info("Wind loaded: %s, %.1f MB", dict(ds.sizes), ds.nbytes / 1e6)
    return ds
