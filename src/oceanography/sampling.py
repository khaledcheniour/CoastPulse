"""Interpolate gridded (u, v) fields to segment midpoints.

1. Bilinear interpolation at the midpoint (``xarray.Dataset.interp``).
   Any land-masked (NaN) corner makes the result NaN, so coastal points next to
   the model land mask are not contaminated by land values.
2. Fallback for points left NaN: the **nearest valid sea cell** within
   ``max_fallback_km`` (README §6.2 step 3 — coarse ocean grids leave gaps along
   the coast).

The method used and the fallback distance are returned per segment so the
sampling quality can be audited and filtered.
"""

from __future__ import annotations

import numpy as np
import xarray as xr
from scipy.spatial import cKDTree

KM_PER_DEG_LAT = 110.574
KM_PER_DEG_LON_EQ = 111.320


def sample_vectors(
    ds: xr.Dataset,
    lon: np.ndarray,
    lat: np.ndarray,
    max_fallback_km: float = 10.0,
) -> xr.Dataset:
    """Return a Dataset with ``u``, ``v`` on dims ``(time, segment)`` plus
    per-segment ``sample_method`` (``bilinear`` / ``nearest_sea`` / ``none``)
    and ``sample_dist_km`` (0 for bilinear).
    """
    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)
    n = len(lon)

    pts = dict(
        longitude=xr.DataArray(lon, dims="segment"),
        latitude=xr.DataArray(lat, dims="segment"),
    )
    out = ds[["u", "v"]].interp(**pts, method="linear")
    out = out.drop_vars(["longitude", "latitude"])

    ok = (out["u"].notnull() & out["v"].notnull()).any("time").values
    method = np.where(ok, "bilinear", "none").astype(object)
    dist_km = np.where(ok, 0.0, np.nan)

    missing = np.flatnonzero(~ok)
    if missing.size:
        sea = (ds["u"].notnull() & ds["v"].notnull()).any("time")
        lat2d, lon2d = xr.broadcast(ds["latitude"], ds["longitude"])
        lat2d, lon2d = lat2d.transpose(*sea.dims).values, lon2d.transpose(*sea.dims).values
        sea_idx = np.flatnonzero(sea.values.ravel())
        if sea_idx.size:
            coslat = np.cos(np.radians(np.nanmean(lat)))
            def to_km(lo, la):
                return np.column_stack([lo * KM_PER_DEG_LON_EQ * coslat, la * KM_PER_DEG_LAT])
            tree = cKDTree(to_km(lon2d.ravel()[sea_idx], lat2d.ravel()[sea_idx]))
            d, j = tree.query(to_km(lon[missing], lat[missing]))
            use = d <= max_fallback_km
            flat_cells = sea_idx[j[use]]
            iy, ix = np.unravel_index(flat_cells, sea.shape)
            ydim, xdim = sea.dims
            for var in ("u", "v"):
                vals = ds[var].transpose("time", ydim, xdim).values[:, iy, ix]
                arr = out[var].values
                arr[:, missing[use]] = vals
                out[var] = (("time", "segment"), arr)
            method[missing[use]] = "nearest_sea"
            dist_km[missing[use]] = d[use]

    out = out.assign_coords(
        segment=np.arange(n),
        sample_method=("segment", method.astype(str)),
        sample_dist_km=("segment", dist_km),
    )
    return out
