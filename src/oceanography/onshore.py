"""Onshore projections and the combined surface-drift proxy (README §6.2–6.3).

Conventions
-----------
* ``(n_x, n_y)``: unit **seaward** normal (east, north components).
* Inward normal: ``n_in = (-n_x, -n_y)``.
* Velocities ``(u, v)`` are east / north components (oceanographic "towards").
  Positive onshore = moving towards the coast.

    u_onshore     = u   · (−n_x) + v   · (−n_y)
    w_onshore     = u10 · (−n_x) + v10 · (−n_y)
    drift_onshore = max(0, u_onshore) + α · max(0, w_onshore)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

DEFAULT_ALPHA = 0.03  # windage coefficient (documented assumption; test sensitivity)
SEASONS = ("DJF", "MAM", "JJA", "SON")


def onshore_component(u, v, n_x, n_y):
    """Project (u, v) on the inward normal (−n_x, −n_y). Broadcasts."""
    return u * (-n_x) + v * (-n_y)


def drift_onshore(u_onshore, w_onshore, alpha: float = DEFAULT_ALPHA):
    """max(0, u_onshore) + α · max(0, w_onshore). NaN-propagating."""
    return np.maximum(0, u_onshore) + alpha * np.maximum(0, w_onshore)


def to_daily(da: xr.DataArray) -> xr.DataArray:
    """Daily mean of a (time, …) vector component (vector averaging per component)."""
    return da.resample(time="1D").mean()


def _vector_to_deg(u, v):
    """Direction the vector points TOWARDS, degrees clockwise from north."""
    return (np.degrees(np.arctan2(u, v)) + 360.0) % 360.0


def compute_transport_indicators(
    currents: xr.Dataset | None,
    wind: xr.Dataset | None,
    n_x: np.ndarray,
    n_y: np.ndarray,
    alpha: float = DEFAULT_ALPHA,
    strong_wind_ms: float = 8.0,
) -> pd.DataFrame:
    """Aggregate per-segment indicators over time.

    ``currents`` / ``wind`` are sampled Datasets with ``u``, ``v`` on
    ``(time, segment)`` (see :func:`sampling.sample_vectors`). Both are averaged
    to daily resolution and aligned on common days before the drift proxy is
    computed.
    """
    nx = xr.DataArray(np.asarray(n_x, float), dims="segment")
    ny = xr.DataArray(np.asarray(n_y, float), dims="segment")
    cols: dict[str, np.ndarray] = {}

    def season_means(da: xr.DataArray, prefix: str):
        g = da.groupby("time.season").mean("time")
        for s in SEASONS:
            cols[f"{prefix}_{s}"] = g.sel(season=s).values if s in g.season else np.full(da.sizes["segment"], np.nan)

    u_on = w_on = None
    if currents is not None:
        cu, cv = to_daily(currents["u"]), to_daily(currents["v"])
        u_on = onshore_component(cu, cv, nx, ny)
        um, vm = cu.mean("time"), cv.mean("time")
        cols["current_speed_mean"] = np.hypot(cu, cv).mean("time").values
        cols["current_onshore_signed_mean"] = u_on.mean("time").values
        cols["current_onshore_mean"] = np.maximum(0, u_on).mean("time").values
        cols["current_onshore_freq"] = (u_on > 0).where(u_on.notnull()).mean("time").values
        cols["current_to_deg_mean"] = _vector_to_deg(um, vm).values
        season_means(np.maximum(0, u_on), "current_onshore_mean")
        cols["current_sample_method"] = currents["sample_method"].values
        cols["current_sample_dist_km"] = currents["sample_dist_km"].values

    if wind is not None:
        wu, wv = to_daily(wind["u"]), to_daily(wind["v"])
        w_on = onshore_component(wu, wv, nx, ny)
        wum, wvm = wu.mean("time"), wv.mean("time")
        # Speed from the sub-daily samples (daily vector means underestimate speed).
        cols["wind_speed_mean"] = np.hypot(wind["u"], wind["v"]).mean("time").values
        cols["wind_onshore_signed_mean"] = w_on.mean("time").values
        cols["wind_onshore_mean"] = np.maximum(0, w_on).mean("time").values
        cols["wind_onshore_freq"] = (w_on > 0).where(w_on.notnull()).mean("time").values
        w_on_raw = onshore_component(wind["u"], wind["v"], nx, ny)
        cols["wind_strong_onshore_freq"] = (
            (w_on_raw > strong_wind_ms).where(w_on_raw.notnull()).mean("time").values
        )
        to_deg = _vector_to_deg(wum, wvm).values
        cols["wind_to_deg_mean"] = to_deg
        cols["wind_from_deg_mean"] = (to_deg + 180.0) % 360.0
        season_means(np.maximum(0, w_on), "wind_onshore_mean")

    if u_on is not None and w_on is not None:
        u_on_a, w_on_a = xr.align(u_on, w_on, join="inner")
        if u_on_a.sizes["time"] == 0:
            raise ValueError("Currents and wind have no overlapping days")
        drift = drift_onshore(u_on_a, w_on_a, alpha)
        cols["drift_onshore_mean"] = drift.mean("time").values
        cols["drift_onshore_p90"] = drift.quantile(0.9, dim="time").values
        cols["drift_onshore_freq"] = (drift > 0).where(drift.notnull()).mean("time").values
        cols["n_days"] = drift.notnull().sum("time").values
        season_means(drift, "drift_onshore_mean")

    return pd.DataFrame(cols)
