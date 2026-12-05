"""MVP multi-criteria accumulation score and beach hotspots (README §6.4).

The score is a **relative ranking** of coastline segments, not a probability.

* Indicators are percentile-ranked to [0, 1] across segments.
* Beach type -> land-based pressure proxy through an explicit lookup table;
  unknown types get the median pressure and are flagged.
* ``risk_score = Σ w_i · x_i`` (Σ w_i = 1), renormalised over the indicators
  that are actually available.
* ``risk_category`` = quintiles of ``risk_score``.
* ``priority_score = risk_score · (1 + β · protected)`` rescaled to [0, 1].
* Hotspots: adjacent segments in the top category grouped into coastal zones.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

MODEL_VERSION = "mvp-0.1"

CATEGORIES = ["Very Low", "Low", "Moderate", "High", "Very High"]

# Initial expert values (README §6.4 step 2) - to be reviewed and documented.
BEACH_TYPE_PRESSURE = {
    "urban": 1.0,
    "touristic": 0.85,
    "semi-urban": 0.7,
    "semi-rural": 0.4,
    "remote": 0.15,
}

# Physical transport indicators are expected to dominate the hazard score.
WEIGHTS = {
    "drift_onshore_mean": 0.40,   # combined current + windage drift towards the coast
    "drift_onshore_freq": 0.20,   # how often drift is onshore
    "land_pressure": 0.40,        # beach-type proxy for land-based litter sources
}
PROTECTED_BETA = 0.5


PHYSICS_FALLBACK = {
    "drift_onshore_mean": "current_onshore_mean",
    "drift_onshore_freq": "current_onshore_freq",
}


def _has(df: pd.DataFrame, col: str) -> bool:
    return bool(col in df.columns and df[col].notna().any())


def _pct_rank(s: pd.Series) -> pd.Series:
    return s.rank(pct=True, method="average")


def score_segments(df: pd.DataFrame, weights: dict | None = None,
                   beta: float = PROTECTED_BETA) -> tuple[pd.DataFrame, dict]:
    """Add ``land_pressure``, ``risk_score``, ``risk_category``, ``priority_score``.

    Returns the scored frame and the configuration actually used.
    """
    weights = dict(weights or WEIGHTS)
    out = df.copy()

    btype = out.get("type", pd.Series(index=out.index, dtype=object)).str.lower()
    pressure = btype.map(BEACH_TYPE_PRESSURE)
    out["beach_type_known"] = pressure.notna()
    out["land_pressure"] = pressure.fillna(float(np.median(list(BEACH_TYPE_PRESSURE.values()))))

    # Drift needs currents AND wind; while wind is missing use the onshore current alone.
    substitutions = {}
    for drift_key, current_key in PHYSICS_FALLBACK.items():
        if drift_key in weights and not _has(out, drift_key) and _has(out, current_key):
            weights[current_key] = weights.pop(drift_key)
            substitutions[drift_key] = current_key

    used = {k: w for k, w in weights.items() if _has(out, k) and w > 0}
    total = sum(used.values())
    used = {k: w / total for k, w in used.items()}

    score = pd.Series(0.0, index=out.index)
    for k, w in used.items():
        x = _pct_rank(out[k])
        score += w * x.fillna(x.median())
    out["risk_score"] =(score - score.min()) / (score.max() - score.min() or 1)

    q = pd.qcut(score.rank(method="first"), 5, labels=CATEGORIES)
    out["risk_category"] = q.astype(str)
    out["risk_class"] = q.cat.codes.astype(int)  # 0..4

    prot = out.get("protected_area", pd.Series(0, index=out.index)).fillna(0).astype(float)
    pr = out["risk_score"] * (1 + beta * prot)
    out["priority_score"] = (pr - pr.min()) / (pr.max() - pr.min() or 1)

    config = {
        "model_version": MODEL_VERSION,
        "weights_used": used,
        "weights_configured": weights,
        "normalization": "percentile rank",
        "classification": "quintiles of risk_score",
        "beach_type_pressure": BEACH_TYPE_PRESSURE,
        "protected_beta": beta,
        "physics_available": any(k != "land_pressure" for k in used),
        "currents_available": _has(out, "current_onshore_mean"),
        "wind_available": _has(out, "wind_onshore_mean"),
        "substitutions": substitutions,
    }
    return out, config


def find_hotspots(df: pd.DataFrame, min_class: int = 4, link_m: float = 600.0,
                  min_segments: int = 2) -> pd.DataFrame:
    """Group nearby top-category segments into hotspot zones.

    ``df`` needs ``mid_x``/``mid_y`` (metric), ``mid_lon``/``mid_lat``, ``risk_class``,
    ``risk_score``, ``priority_score``, ``length``, ``type``, ``protected_area``.
    Segments whose midpoints are within ``link_m`` are chained into the same zone.
    """
    hot = df[df["risk_class"] >= min_class]
    if hot.empty:
        return pd.DataFrame()
    xy = hot[["mid_x", "mid_y"]].to_numpy()
    pairs = cKDTree(xy).query_pairs(link_m, output_type="ndarray")
    from scipy.sparse import coo_matrix
    n = len(hot)
    adj = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)) if len(pairs) \
        else coo_matrix((n, n))
    _, labels = connected_components(adj, directed=False)
    hot = hot.assign(_zone=labels)

    rows = []
    for _, g in hot.groupby("_zone"):
        if len(g) < min_segments:
            continue
        types = g["type"].dropna()
        rows.append({
            "segment_ids": g.index.tolist(),
            "n_segments": len(g),
            "length_km": round(float(g["length"].sum()) / 1000, 2),
            "mean_risk_score": round(float(g["risk_score"].mean()), 3),
            "max_risk_score": round(float(g["risk_score"].max()), 3),
            "mean_priority_score": round(float(g["priority_score"].mean()), 3),
            "dominant_beach_type": types.mode().iloc[0] if not types.empty else None,
            "protected_share": round(float(g["protected_area"].fillna(0).mean()), 2),
            "drift_onshore_mean": (round(float(g["drift_onshore_mean"].mean()), 4)
                                   if _has(g, "drift_onshore_mean") else None),
            "current_onshore_mean": (round(float(g["current_onshore_mean"].mean()), 4)
                                     if _has(g, "current_onshore_mean") else None),
            "lat": round(float(g["mid_lat"].mean()), 5),
            "lon": round(float(g["mid_lon"].mean()), 5),
            "bbox": [round(float(v), 5) for v in (g["mid_lon"].min(), g["mid_lat"].min(),
                                                   g["mid_lon"].max(), g["mid_lat"].max())],
        })
    hs = pd.DataFrame(rows)
    if hs.empty:
        return hs
    # Rank by decreasing risk score (mean, then max), longer zones first on ties.
    hs = hs.sort_values(["mean_risk_score", "max_risk_score", "length_km"],
                        ascending=False).reset_index(drop=True)
    hs.insert(0, "hotspot_id", np.arange(1, len(hs) + 1))
    return hs
