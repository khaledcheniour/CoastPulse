"""Surface ocean currents from the Copernicus Marine Service, streamed in memory.

Uses ``copernicusmarine.open_dataset`` (ARCO / Zarr over HTTPS): only the
requested subset is transferred and nothing is written to disk.

Credentials: ``COPERNICUSMARINE_SERVICE_USERNAME`` / ``COPERNICUSMARINE_SERVICE_PASSWORD``
environment variables (e.g. in ``CoastPulse/.env``) or a prior ``copernicusmarine login``.
"""

from __future__ import annotations

import logging
import os

import xarray as xr

log = logging.getLogger(__name__)

# Mediterranean Sea Physics Analysis & Forecast (MEDSEA_ANALYSISFORECAST_PHY_006_013),
# daily means, 1/24° (~4.2 km). Coverage starts Nov 2024.
# For multi-year climatologies use the reanalysis: "cmems_mod_med_phy-cur_my_4.2km_P1D-m"
# (MEDSEA_MULTIYEAR_PHY_006_004).
DEFAULT_CURRENT_DATASET = "cmems_mod_med_phy-cur_anfc_4.2km_P1D-m"
# Same model, hourly surface-only (2D) field: updated daily, from Nov 2024 up to
# +10 days of forecast. Used for the near-real-time map overlay.
HOURLY_SURFACE_DATASET = "cmems_mod_med_phy-cur_anfc_4.2km-2D_PT1H-m"


def open_surface_currents(
    bbox: tuple[float, float, float, float],
    start: str,
    end: str,
    dataset_id: str = DEFAULT_CURRENT_DATASET,
    variables: tuple[str, str] = ("uo", "vo"),
) -> xr.Dataset:
    """Return an in-memory Dataset with ``u`` / ``v`` (m/s, eastward / northward)
    on dims ``(time, latitude, longitude)`` for the shallowest model level.

    ``bbox`` = (min_lon, min_lat, max_lon, max_lat) in degrees.
    """
    import copernicusmarine  # imported lazily: optional dependency

    min_lon, min_lat, max_lon, max_lat = bbox
    log.info("Opening %s %s..%s bbox=%s", dataset_id, start, end, bbox)
    # 2D (surface-only) products have no depth axis: do not send a depth subset.
    depth = {} if "-2D_" in dataset_id else {"minimum_depth": 0.0, "maximum_depth": 2.0}
    ds = copernicusmarine.open_dataset(
        dataset_id=dataset_id,
        variables=list(variables),
        minimum_longitude=min_lon,
        maximum_longitude=max_lon,
        minimum_latitude=min_lat,
        maximum_latitude=max_lat,
        start_datetime=start,
        end_datetime=end,
        **depth,  # top level of the Med model is ~1.02 m
        username=os.getenv("COPERNICUSMARINE_SERVICE_USERNAME") or os.getenv("COPERNICUSMARINE_USER"),
        password=os.getenv("COPERNICUSMARINE_SERVICE_PASSWORD") or os.getenv("COPERNICUSMARINE_PASSWORD"),
    )
    if "depth" in ds.dims:
        ds = ds.isel(depth=0, drop=True)
    ds = ds.rename({variables[0]: "u", variables[1]: "v"})[["u", "v"]]
    ds = ds.load()  # pull the subset into RAM (lazy until here)
    log.info("Currents loaded: %s, %.1f MB", dict(ds.sizes), ds.nbytes / 1e6)
    return ds
