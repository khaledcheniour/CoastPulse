"""Per-segment geometry for transport indicators (README §6.1 step 5).

Computes, for each coastline segment:

* the midpoint (metric CRS and WGS 84),
* the unit **seaward** normal ``(n_x, n_y)`` expressed as **true east / true north**
  components, so it can be dotted directly with ``(u, v)`` velocity fields
  (Copernicus ``uo/vo``, ERA5 ``u10/v10``) which are also east/north.

Seaward side
------------
1. Each segment probes both sides at several distances against a land polygon and
   compares a signed distance to the coast (+ at sea, - on land).
2. Segments joined end -> start form directed chains; along a chain the sea stays
   on the same side, so the side is decided by summing the votes of the whole
   chain. This outvotes local errors of a coarse land polygon (lagoons, Gulf of
   Gabes, small islands). Short chains (< ``min_chain_segments``) use their own vote.
"""

from __future__ import annotations

import logging

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer
from scipy.spatial import cKDTree

log = logging.getLogger(__name__)

# Natural Earth 1:10m land, streamed (GDAL /vsicurl/) - nothing is written to disk.
NATURAL_EARTH_LAND_URL = (
    "/vsizip//vsicurl/https://naciscdn.org/naturalearth/10m/physical/ne_10m_land.zip"
)
DEFAULT_PROBE_DISTANCES_M = (250.0, 500.0, 1000.0, 2000.0)


def _first_line(geom) -> shapely.LineString | None:
    """Return a single LineString from a (Multi)LineString (longest part)."""
    if geom is None or geom.is_empty:
        return None
    if geom.geom_type == "LineString":
        return geom
    if geom.geom_type == "MultiLineString":
        return max(geom.geoms, key=lambda g: g.length)
    return None


def load_land(bounds_wgs84: tuple[float, float, float, float], land_path: str | None = None,
              pad_deg: float = 0.5) -> gpd.GeoDataFrame:
    """Load land polygons clipped to a padded bbox (EPSG:4326 bounds)."""
    minx, miny, maxx, maxy = bounds_wgs84
    bbox = (minx - pad_deg, miny - pad_deg, maxx + pad_deg, maxy + pad_deg)
    src = land_path or NATURAL_EARTH_LAND_URL
    log.info("Loading land polygons from %s", src)
    land = gpd.read_file(src, bbox=bbox)
    if land.crs is None:
        land = land.set_crs(4326)
    # Clip in WGS 84 first: continent-sized polygons break when reprojected to UTM far
    # outside the zone.
    land = land.to_crs(4326)
    land["geometry"] = shapely.make_valid(land.geometry.values)
    land = land.clip(bbox)
    return land[~land.geometry.is_empty]


def compute_midpoints_and_normals(
    segments: gpd.GeoDataFrame,
    land: gpd.GeoDataFrame,
    probe_distances_m: tuple[float, ...] = DEFAULT_PROBE_DISTANCES_M,
    min_chain_segments: int = 3,
) -> pd.DataFrame:
    """Return a DataFrame (same index as ``segments``) with columns

    ``mid_x, mid_y`` (segment CRS), ``mid_lon, mid_lat`` (EPSG:4326),
    ``n_x, n_y`` (unit seaward normal, true east/north components),
    ``normal_source`` (``chain_vote`` / ``local_probe``), ``normal_chain_id``,
    ``normal_chain_agreement`` (share of the chain whose own vote agrees),
    ``normal_local_agrees``, ``normal_confidence_m`` (local signed-distance gap)
    and ``normal_ambiguous`` (decided locally and both sides looked identical).

    ``segments`` must be in a projected metric CRS.
    """
    if segments.crs is None or not segments.crs.is_projected:
        raise ValueError("segments must be in a projected (metric) CRS, e.g. EPSG:32632")

    lines = [_first_line(g) for g in segments.geometry]
    n = len(lines)
    mid = np.full((n, 2), np.nan)
    tan = np.full((n, 2), np.nan)
    for i, ln in enumerate(lines):
        if ln is None or ln.length == 0:
            continue
        p = ln.interpolate(0.5, normalized=True)
        mid[i] = (p.x, p.y)
        # Chord direction (robust to vertex noise on ~250 m segments).
        c = np.asarray(ln.coords)
        d = c[-1, :2] - c[0, :2]
        if np.hypot(*d) < 1e-6:  # closed / degenerate: local tangent around midpoint
            a = ln.interpolate(max(0.0, 0.5 * ln.length - 5))
            b = ln.interpolate(min(ln.length, 0.5 * ln.length + 5))
            d = np.array([b.x - a.x, b.y - a.y])
        norm = np.hypot(*d)
        if norm > 0:
            tan[i] = d / norm

    left = np.column_stack([-tan[:, 1], tan[:, 0]])  # tangent rotated +90 deg

    # ---- signed distance to the coast: + at sea, - on land -------------------
    land_m = land.to_crs(segments.crs)
    land_union = shapely.union_all(land_m.geometry.values)
    shapely.prepare(land_union)
    # Index every 2-point edge of the coast so nearest-distance queries stay fast.
    edges = []
    for ring in shapely.get_parts(shapely.boundary(land_union)):
        c = np.asarray(ring.coords)[:, :2]
        edges.append(np.stack([c[:-1], c[1:]], axis=1))
    tree = shapely.STRtree(shapely.linestrings(np.concatenate(edges)))

    def signed_distance(xy: np.ndarray) -> np.ndarray:
        out = np.full(len(xy), np.nan)
        ok = np.isfinite(xy).all(axis=1)
        pts = shapely.points(xy[ok])
        _, dist = tree.query_nearest(pts, return_distance=True, all_matches=False)
        on_land = shapely.contains_xy(land_union, xy[ok, 0], xy[ok, 1])
        out[ok] = np.where(on_land, -dist, dist)
        return out

    score_left = np.zeros(n)
    score_right = np.zeros(n)
    land_votes_left = np.zeros(n, dtype=int)
    land_votes_right = np.zeros(n, dtype=int)
    for d in probe_distances_m:
        sl = signed_distance(mid + d * left)
        sr = signed_distance(mid - d * left)
        score_left += sl
        score_right += sr
        land_votes_left += sl < 0
        land_votes_right += sr < 0
    k = len(probe_distances_m)
    vote = (score_left - score_right) / k  # > 0: sea on the left of the line direction
    tie = land_votes_left == land_votes_right  # e.g. both all-sea (tiny islet) or all-land

    # ---- chain vote: along a directed chain the sea stays on the same side ----
    chain_id = _directed_chains(lines)
    chain_vote = pd.Series(vote).groupby(chain_id).transform("sum").to_numpy()
    chain_size = pd.Series(chain_id).map(pd.Series(chain_id).value_counts()).to_numpy()
    use_chain = (chain_size >= min_chain_segments) & np.isfinite(chain_vote)
    seaward_is_left = np.where(use_chain, chain_vote > 0, vote > 0)
    local_agrees = (vote > 0) == seaward_is_left
    chain_agreement = pd.Series(local_agrees).groupby(chain_id).transform("mean").to_numpy()
    normal_grid = np.where(seaward_is_left[:, None], left, -left)
    confidence = np.abs(vote)
    ambiguous = ~use_chain & tie

    # ---- grid north (UTM) -> true north --------------------------------------
    to_ll = Transformer.from_crs(segments.crs, 4326, always_xy=True)
    lon, lat = to_ll.transform(mid[:, 0], mid[:, 1])
    lon2, lat2 = to_ll.transform(mid[:, 0] + 10 * normal_grid[:, 0], mid[:, 1] + 10 * normal_grid[:, 1])
    de = (np.asarray(lon2) - lon) * np.cos(np.radians(lat))
    dn = np.asarray(lat2) - lat
    nn = np.hypot(de, dn)
    with np.errstate(invalid="ignore", divide="ignore"):
        n_x, n_y = de / nn, dn / nn

    log.info("Seaward side: %d chains; %d segments decided by chain vote, %d by local probes "
             "(%d ambiguous); local probes disagree with chain on %d segments",
             len(np.unique(chain_id)), int(use_chain.sum()), int((~use_chain).sum()),
             int(ambiguous.sum()), int((~local_agrees).sum()))

    return pd.DataFrame(
        {
            "mid_x": mid[:, 0],
            "mid_y": mid[:, 1],
            "mid_lon": lon,
            "mid_lat": lat,
            "n_x": n_x,
            "n_y": n_y,
            "normal_source": np.where(use_chain, "chain_vote", "local_probe"),
            "normal_chain_id": chain_id,
            "normal_chain_agreement": chain_agreement,
            "normal_local_agrees": local_agrees,
            "normal_confidence_m": confidence,
            "normal_ambiguous": ambiguous,
        },
        index=segments.index,
    )


def _directed_chains(lines: list, tol: float = 0.01) -> np.ndarray:
    """Label segments joined end -> start (same direction) with a common chain id.

    Segments chained this way share the side the sea lies on. Reversed pieces do not
    link end -> start, so they end up in their own chain.
    """
    n = len(lines)
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    valid = [i for i, ln in enumerate(lines) if ln is not None and ln.length > 0]
    if not valid:
        return parent
    starts = np.array([lines[i].coords[0][:2] for i in valid])
    ends = np.array([lines[i].coords[-1][:2] for i in valid])
    tree = cKDTree(starts)
    for a, nbrs in enumerate(tree.query_ball_point(ends, tol)):
        for b in nbrs:
            ra, rb = find(valid[a]), find(valid[b])
            if ra != rb:
                parent[rb] = ra
    return np.array([find(i) for i in range(n)])
