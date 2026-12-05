"""Loads the newest Stage-1 indicator layer, scores it and caches web-ready outputs."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from backend.services.risk import find_hotspots, score_segments

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
INDICATOR_DIR = ROOT / "data/processed/environmental_indicators"

# Attributes sent with every map feature (short keys keep the GeoJSON small).
MAP_PROPS = {
    "risk_class": "c",
    "risk_score": "s",
    "priority_score": "p",
    "type": "t",
    "protected_area": "pa",
}


def find_indicator_file() -> Path:
    """$COASTPULSE_INDICATORS, else newest transport_indicators_*.gpkg, else segment_normals.gpkg."""
    env = os.getenv("COASTPULSE_INDICATORS")
    if env:
        return Path(env)
    runs = sorted(INDICATOR_DIR.glob("transport_indicators_*.gpkg"), key=lambda p: p.stat().st_mtime)
    if runs:
        return runs[-1]
    fallback = INDICATOR_DIR / "segment_normals.gpkg"
    if fallback.exists():
        return fallback
    raise FileNotFoundError(
        "No indicator layer found. Run: python -m src.oceanography.transport_indicators "
        "(or --geometry-only for a beach-type-only preview)."
    )


@dataclass
class Store:
    source: Path
    segments: gpd.GeoDataFrame          # scored, deduplicated, EPSG:4326
    config: dict
    run_meta: dict
    hotspots: pd.DataFrame
    geojson: bytes = field(repr=False)
    n_duplicates_removed: int = 0

    @classmethod
    def load(cls, path: Path | None = None) -> "Store":
        path = Path(path or find_indicator_file())
        log.info("Loading %s", path)
        gdf = gpd.read_file(path, fid_as_index=True)
        gdf.index.name = "segment_id"

        dup = gdf.geometry.normalize().to_wkb().duplicated()
        gdf = gdf[~dup.values]

        scored, config = score_segments(gdf)
        hotspots = find_hotspots(scored)

        meta_path = path.with_suffix(".json")
        run_meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}

        web = scored.to_crs(4326)
        web["geometry"] = web.geometry.simplify(0.00005, preserve_topology=False)
        geojson = _to_geojson(web)
        return cls(path, web, config, run_meta, hotspots, geojson, int(dup.sum()))

    # ------------------------------------------------------------------ API helpers
    def meta(self) -> dict:
        period = self.run_meta.get("period") if self.config["physics_available"] else None
        return {
            "source_file": self.source.name,
            "model_version": self.config["model_version"],
            "physics_available": self.config["physics_available"],
            "currents_available": self.config["currents_available"],
            "wind_available": self.config["wind_available"],
            "substitutions": self.config["substitutions"],
            "current_sample_methods": self.run_meta.get("current_sample_methods"),
            "data_period": period,
            "current_dataset": self.run_meta.get("current_dataset"),
            "wind_dataset": self.run_meta.get("wind_dataset"),
            "alpha_windage": self.run_meta.get("alpha_windage"),
            "weights": self.config["weights_used"],
            "normalization": self.config["normalization"],
            "classification": self.config["classification"],
            "beach_type_pressure": self.config["beach_type_pressure"],
            "protected_beta": self.config["protected_beta"],
            "n_segments": int(len(self.segments)),
            "n_duplicates_removed": self.n_duplicates_removed,
            "created_utc": self.run_meta.get("created_utc"),
        }

    def stats(self, mask: pd.Series | None = None) -> dict:
        s = self.segments if mask is None else self.segments[mask]
        length_km = s["length"] / 1000
        high = s["risk_class"] >= 3
        prot = s["protected_area"].fillna(0) == 1
        by_cat = s.groupby("risk_category")["length"].sum().div(1000).round(1).to_dict()
        by_type = (s.assign(high=high).groupby("type")
                     .agg(km=("length", lambda x: round(x.sum() / 1000, 1)),
                          high_share=("high", "mean")).round(3).reset_index()
                     .to_dict(orient="records"))
        return {
            "n_segments": int(len(s)),
            "coast_km": round(float(length_km.sum()), 1),
            "n_high_or_very_high": int(high.sum()),
            "km_high_or_very_high": round(float(length_km[high].sum()), 1),
            "km_very_high": round(float(length_km[s["risk_class"] == 4].sum()), 1),
            "protected_km": round(float(length_km[prot].sum()), 1),
            "protected_high_share": round(float(high[prot].mean()), 3) if prot.any() else None,
            "km_by_category": by_cat,
            "by_beach_type": by_type,
            "n_hotspots": int(len(self.hotspots)),
        }

    def segment(self, segment_id: int) -> dict:
        row = self.segments.loc[segment_id].drop(labels="geometry")
        rec = {k: _jsonable(v) for k, v in row.items()}
        rec["segment_id"] = int(segment_id)
        return rec


def _jsonable(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else round(float(v), 6)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    return v if isinstance(v, (int, str, bool)) else str(v)


def _to_geojson(web: gpd.GeoDataFrame) -> bytes:
    import shapely
    feats = []
    extra = {"drift_onshore_mean": "d", "current_onshore_mean": "u", "wind_onshore_mean": "w"}
    cols = [c for c in MAP_PROPS if c in web.columns] + [c for c in extra if c in web.columns]
    short = {**MAP_PROPS, **extra}
    for sid, geom, *vals in zip(web.index, web.geometry, *[web[c] for c in cols]):
        if geom is None or geom.is_empty:
            continue
        g = shapely.geometry.mapping(shapely.set_precision(geom, 1e-5))
        props = {short[c]: _jsonable(v) for c, v in zip(cols, vals)}
        feats.append({"type": "Feature", "id": int(sid), "geometry": g, "properties": props})
    return json.dumps({"type": "FeatureCollection", "features": feats},
                      separators=(",", ":")).encode()
