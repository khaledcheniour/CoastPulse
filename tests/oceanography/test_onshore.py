import numpy as np
import pandas as pd
import pytest
import xarray as xr

from src.oceanography.onshore import (
    compute_transport_indicators,
    drift_onshore,
    onshore_component,
)
from src.oceanography.sampling import sample_vectors

# Coast with the sea to the north: seaward normal n = (0, 1), inward = (0, -1).
NX, NY = 0.0, 1.0


def test_onshore_sign_convention():
    assert onshore_component(0.0, -0.2, NX, NY) == pytest.approx(0.2)   # southward = towards coast
    assert onshore_component(0.0, 0.2, NX, NY) == pytest.approx(-0.2)   # northward = offshore
    assert onshore_component(0.3, 0.0, NX, NY) == pytest.approx(0.0)    # alongshore


def test_drift_formula():
    # current 0.2 m/s onshore + 10 m/s onshore wind at alpha 0.03 -> 0.2 + 0.3
    assert drift_onshore(0.2, 10.0, 0.03) == pytest.approx(0.5)
    # offshore components are clipped to 0 separately
    assert drift_onshore(-0.2, 10.0, 0.03) == pytest.approx(0.3)
    assert drift_onshore(0.2, -10.0, 0.03) == pytest.approx(0.2)
    assert drift_onshore(-0.2, -10.0, 0.03) == 0.0


def _grid(u_fn, v_fn, times, land_cols=()):
    lon = np.arange(10.0, 11.01, 0.1)
    lat = np.arange(35.0, 36.01, 0.1)
    L, A = np.meshgrid(lon, lat)
    u = np.stack([u_fn(L, A, k) for k in range(len(times))])
    v = np.stack([v_fn(L, A, k) for k in range(len(times))])
    for c in land_cols:
        u[:, :, c] = np.nan
        v[:, :, c] = np.nan
    dims = ("time", "latitude", "longitude")
    return xr.Dataset({"u": (dims, u), "v": (dims, v)},
                      coords={"time": times, "latitude": lat, "longitude": lon})


def test_bilinear_is_exact_on_linear_field():
    t = pd.date_range("2025-01-01", periods=2, freq="D")
    ds = _grid(lambda L, A, k: L + 2 * A, lambda L, A, k: A - L + k, t)
    s = sample_vectors(ds, np.array([10.234]), np.array([35.567]))
    assert s["u"].values[:, 0] == pytest.approx([10.234 + 2 * 35.567] * 2)
    assert s["v"].values[:, 0] == pytest.approx([35.567 - 10.234, 35.567 - 10.234 + 1])
    assert s["sample_method"].values[0] == "bilinear"


def test_land_masked_point_falls_back_to_nearest_sea_cell():
    t = pd.date_range("2025-01-01", periods=1, freq="D")
    ds = _grid(lambda L, A, k: L * 0 + 1.0, lambda L, A, k: L * 0 + 2.0, t,
               land_cols=range(0, 6))  # lon 10.0..10.5 is land
    s = sample_vectors(ds, np.array([10.55, 10.05]), np.array([35.5, 35.5]), max_fallback_km=10)
    assert s["sample_method"].values[0] == "nearest_sea"
    assert s["u"].values[0, 0] == 1.0
    assert 0 < s["sample_dist_km"].values[0] < 10
    # 10.05 E is ~50 km from the first sea column -> beyond the fallback radius
    assert s["sample_method"].values[1] == "none"
    assert np.isnan(s["u"].values[0, 1])


def test_indicators_daily_alignment_and_values():
    seg = np.arange(2)
    t_cur = pd.date_range("2025-01-01", periods=4, freq="D")
    t_wind = pd.date_range("2025-01-01", periods=16, freq="6h")
    # day 0,1: current onshore 0.1 ; day 2,3: offshore 0.1
    cv = np.repeat(np.array([-0.1, -0.1, 0.1, 0.1])[:, None], 2, axis=1)
    cur = xr.Dataset({"u": (("time", "segment"), np.zeros_like(cv)), "v": (("time", "segment"), cv)},
                     coords={"time": t_cur, "segment": seg,
                             "sample_method": ("segment", ["bilinear"] * 2),
                             "sample_dist_km": ("segment", [0.0, 0.0])})
    wv = np.full((16, 2), -10.0)  # constant 10 m/s onshore wind
    wind = xr.Dataset({"u": (("time", "segment"), np.zeros_like(wv)), "v": (("time", "segment"), wv)},
                      coords={"time": t_wind, "segment": seg,
                              "sample_method": ("segment", ["bilinear"] * 2),
                              "sample_dist_km": ("segment", [0.0, 0.0])})
    ind = compute_transport_indicators(cur, wind, [NX, NX], [NY, NY], alpha=0.03, strong_wind_ms=8)
    assert ind["current_onshore_freq"].tolist() == [0.5, 0.5]
    assert ind["current_onshore_mean"].iloc[0] == pytest.approx(0.05)
    assert ind["wind_onshore_mean"].iloc[0] == pytest.approx(10.0)
    assert ind["wind_strong_onshore_freq"].iloc[0] == 1.0
    assert ind["wind_from_deg_mean"].iloc[0] == pytest.approx(0.0)  # southward wind blows FROM north
    # drift: days 0-1 = 0.1 + 0.3, days 2-3 = 0 + 0.3
    assert ind["drift_onshore_mean"].iloc[0] == pytest.approx(0.35)
    assert ind["n_days"].iloc[0] == 4
