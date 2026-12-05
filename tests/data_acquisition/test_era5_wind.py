import io
import zipfile

import numpy as np
import pandas as pd
import xarray as xr

from src.data_acquisition import era5_wind
from src.data_acquisition.era5_wind import _month_chunks, _normalise, _open_bytes


def _era5_like(times):
    lat = np.array([37.0, 36.75, 36.5])  # ERA5 is north -> south
    lon = np.array([10.0, 10.25])
    shape = (len(times), 3, 2)
    return xr.Dataset(
        {"u10": (("valid_time", "latitude", "longitude"), np.ones(shape, "f4")),
         "v10": (("valid_time", "latitude", "longitude"), -np.ones(shape, "f4"))},
        coords={"valid_time": times, "latitude": lat, "longitude": lon,
                "number": 0, "expver": ("valid_time", ["0001"] * len(times))},
    )


def _nc_bytes(ds):
    return bytes(ds.to_netcdf(engine="h5netcdf"))


def test_month_chunks_partial_months():
    c = _month_chunks("2025-01-30", "2025-03-02")
    assert [(y, m) for y, m, _ in c] == [(2025, 1), (2025, 2), (2025, 3)]
    assert c[0][2] == [30, 31] and len(c[1][2]) == 28 and c[2][2] == [1, 2]


def test_open_bytes_netcdf_and_zip_in_memory():
    t = pd.date_range("2025-01-01", periods=2, freq="6h")
    raw = _nc_bytes(_era5_like(t))
    ds = _normalise(_open_bytes(raw))
    assert set(ds.data_vars) == {"u", "v"} and "time" in ds.dims
    assert np.all(np.diff(ds.latitude) > 0)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("data_stream-oper.nc", raw)
    ds2 = _normalise(_open_bytes(buf.getvalue()))
    xr.testing.assert_equal(ds, ds2)


def test_fetch_uses_result_url_not_disk(monkeypatch):
    t = pd.date_range("2025-02-01", periods=4, freq="6h")
    payload = _nc_bytes(_era5_like(t))
    requests_seen = []

    class FakeResult:
        location = "https://example.invalid/result.nc"

        def download(self, target=None):  # must never be called
            raise AssertionError("download() writes to disk")

    class FakeClient:
        def retrieve(self, name, request, target=None):
            assert target is None
            requests_seen.append(request)
            return FakeResult()

    class FakeResp:
        content = payload

        def raise_for_status(self):
            pass

    monkeypatch.setattr(era5_wind.requests, "get", lambda url, timeout: FakeResp())
    ds = era5_wind.fetch_era5_wind((10, 36.5, 10.25, 37), "2025-02-01", "2025-02-01", client=FakeClient())
    assert requests_seen[0]["area"] == [37, 10, 36.5, 10.25]
    assert requests_seen[0]["day"] == ["01"]
    assert ds.sizes["time"] == 4
