import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString, MultiLineString, box

from src.geospatial.segment_geometry import compute_midpoints_and_normals

CRS = "EPSG:32632"
Y0 = 4_000_000.0  # northing of a straight east-west coast
X0 = 500_000.0    # UTM 32N central meridian (9 deg E): grid north == true north


def _coast(n=8, reverse=False):
    xs = X0 + 250.0 * np.arange(n + 1)
    segs = [LineString([(xs[i], Y0), (xs[i + 1], Y0)]) for i in range(n)]
    if reverse:
        segs = [LineString(list(s.coords)[::-1]) for s in segs[::-1]]
    return gpd.GeoDataFrame(geometry=[MultiLineString([s]) for s in segs], crs=CRS)


def _land_south():
    return gpd.GeoDataFrame(geometry=[box(X0 - 50_000, Y0 - 50_000, X0 + 50_000, Y0)], crs=CRS)


@pytest.mark.parametrize("reverse", [False, True])
def test_seaward_normal_points_to_sea_whatever_the_line_direction(reverse):
    res = compute_midpoints_and_normals(_coast(reverse=reverse), _land_south())
    np.testing.assert_allclose(res["n_x"], 0.0, atol=1e-3)
    np.testing.assert_allclose(res["n_y"], 1.0, atol=1e-6)
    assert (res["normal_source"] == "chain_vote").all()
    np.testing.assert_allclose(np.hypot(res["n_x"], res["n_y"]), 1.0)


def test_midpoint():
    res = compute_midpoints_and_normals(_coast(n=1), _land_south(), min_chain_segments=1)
    assert res["mid_x"].iloc[0] == pytest.approx(X0 + 125.0)
    assert res["mid_y"].iloc[0] == pytest.approx(Y0)


def test_chain_vote_overrides_local_land_mask_error():
    # Along x in [X0+1000, X0+2000] the land polygon is flipped (land north, sea south),
    # like a coarse land mask misplacing a lagoon: local probes there vote wrong.
    south = box(X0 - 50_000, Y0 - 50_000, X0 + 50_000, Y0).difference(
        box(X0 + 1000, Y0 - 5000, X0 + 2000, Y0))
    north = box(X0 + 1000, Y0, X0 + 2000, Y0 + 5000)
    land = gpd.GeoDataFrame(geometry=[south, north], crs=CRS)
    res = compute_midpoints_and_normals(_coast(n=12), land)
    assert (res["n_y"] > 0.99).all()
    # the 4 segments inside the flipped stretch are flagged, and outvoted by the chain
    wrong = (res["mid_x"] > X0 + 1000) & (res["mid_x"] < X0 + 2000)
    assert wrong.sum() == 4
    assert (res["normal_local_agrees"] == ~wrong).all()
    assert res["normal_chain_agreement"].iloc[0] == pytest.approx(8 / 12)


def test_rejects_geographic_crs():
    with pytest.raises(ValueError):
        compute_midpoints_and_normals(_coast().to_crs(4326), _land_south())
