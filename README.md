<div align="center">

# 🌊 CoastPulse

### *From coastal intelligence to proactive pollution prevention.*

**An AI-powered geospatial platform to anticipate marine litter accumulation along the Tunisian coastline and inspect high-risk beaches with drone imagery and computer vision.**

`GREENATHON Tunisia` · `Challenge: Coastal-FoundationSeg` · `Status: Project initialization — no features implemented yet`

</div>

---

> [!IMPORTANT]
> **Project status.** This repository currently contains **documentation and an empty directory structure only**.
> Every component described below is **proposed**, **planned**, or **to be developed**. Nothing in this README should be read as a claim that a feature already works.
> Dataset characteristics marked **⚠ to verify** have not yet been checked against the official source and must be confirmed before use.

---

## 📑 Table of Contents

1. [Project Overview](#1-project-overview)
2. [Environmental Problem Statement](#2-environmental-problem-statement)
3. [Motivation and Innovation](#3-motivation-and-innovation)
4. [Project Objectives](#4-project-objectives)
5. [Two-Stage Solution](#5-two-stage-solution)
6. [Stage 1 Methodology — Coastal Litter Accumulation Risk](#6-stage-1-methodology--coastal-litter-accumulation-risk)
7. [Stage 2 Methodology — AI Litter Detection from UAV Imagery](#7-stage-2-methodology--ai-litter-detection-from-uav-imagery)
8. [Dashboard](#8-dashboard)
9. [Data Sources and References](#9-data-sources-and-references)
10. [Proposed Technologies and Libraries](#10-proposed-technologies-and-libraries)
11. [Technical Architecture](#11-technical-architecture)
12. [Data Flow](#12-data-flow)
13. [Proposed Database Structure](#13-proposed-database-structure)
14. [Directory Structure](#14-directory-structure)
15. [Development Roadmap](#15-development-roadmap)
16. [Evaluation Methodology](#16-evaluation-methodology)
17. [Limitations and Assumptions](#17-limitations-and-assumptions)
18. [Future Improvements](#18-future-improvements)
19. [Expected Hackathon Demonstration](#19-expected-hackathon-demonstration)

---

## 📦 Current Assets vs. Planned Components

| Category | Item | Status |
|---|---|---|
| Data | Tunisian coastline shapefile (~110 features) | ✅ **Available** to the team (not yet in repo) |
| Data | Tunisian beach classification (~650 beach-line features, field `type`) | ✅ **Available** to the team (not yet in repo) |
| Data | TUN-MED-MAR-UAV-LITTER UAV dataset | 🔎 **Identified**, not downloaded; annotation format ⚠ to verify |
| Data | Ocean currents (Copernicus Marine) | 📋 Planned acquisition |
| Data | Wind (ERA5) | 📋 Planned acquisition |
| Data | Protected areas (WDPA) | 📋 Planned acquisition |
| Data | Admin boundaries (governorates) | 📋 Planned acquisition (source ⚠ to verify) |
| Code | Coastline segmentation & enrichment | 🛠 To be developed |
| Code | Current / wind transport indicators | 🛠 To be developed |
| Code | Risk scoring model | 🛠 To be developed |
| Code | Particle-tracking simulation (OpenDrift) | 🧪 Optional / stretch goal |
| Model | Litter instance-segmentation model | 🛠 To be fine-tuned |
| App | FastAPI backend | 🛠 To be developed |
| App | React dashboard (4 pages) | 🛠 To be developed |
| Repo | Directory structure | ✅ Created (empty) |
| Repo | This README | ✅ Created |

---

## 1. Project Overview

**CoastPulse** is a proposed two-stage environmental intelligence platform:

| Stage | Question answered | Scale | Main method | Main output |
|---|---|---|---|---|
| **1 — Predict** | *Where along the coast is litter most likely to accumulate?* | National coastline, ~100 m segments | Geospatial multi-criteria scoring + (optional) Lagrangian particle tracking | Coastal risk heatmap (GIS layer) |
| **2 — Inspect** | *What litter is actually present on a given beach, and how much?* | Single beach / single image | Deep-learning instance segmentation of UAV imagery | Per-object masks, category counts, coverage, density |

The two stages are linked by a **prioritization loop**: Stage 1 tells field teams *where to fly the drone*; Stage 2 tells them *what is really there*. Over time, Stage 2 observations become the ground truth needed to turn the Stage 1 risk score into a validated predictive model.

---

## 2. Environmental Problem Statement

The Mediterranean is a semi-enclosed basin with limited water exchange, high coastal population density and heavy tourism and maritime traffic — conditions widely associated with high marine-litter loads. Tunisia's coastline combines dense urban fronts (e.g., the Greater Tunis area, Sousse, Sfax), major seasonal tourism zones, fishing activity and ecologically sensitive areas such as islands, lagoons and wetlands.

Current beach clean-up and monitoring efforts face three practical problems:

1. **Monitoring is reactive.** Beaches are usually surveyed after pollution becomes visible or after complaints.
2. **Resources are limited.** Not every kilometre of coast can be surveyed regularly; there is no objective way to decide *which* beaches to visit first.
3. **Manual surveys are slow and subjective.** Visual counting along transects is labour-intensive and hard to standardize across teams.

CoastPulse proposes to address (1) and (2) with a spatial risk model, and (3) with automated computer-vision inspection.

---

## 3. Motivation and Innovation

| Aspect | Conventional practice | CoastPulse proposal |
|---|---|---|
| Survey planning | Ad-hoc, complaint-driven | Risk-ranked coastal segments guide where to inspect |
| Drivers considered | Usually none, or only local activity | Ocean currents + wind + land-use pressure + ecological sensitivity |
| Inspection | Manual transect counts | UAV imagery + instance segmentation, seven waste categories |
| Output | Paper reports / spreadsheets | Interactive GIS dashboard and per-beach intelligence reports |
| Scientific honesty | Often implicit | Explicit separation of **predicted risk**, **observed litter**, and **simulated demonstrations** |

**Key innovations proposed:**

- **Coupling of physical drivers and land-use context** in a single, transparent, segment-level risk score.
- **Separation of hazard and priority**: physical accumulation exposure is kept distinct from conservation sensitivity (protected areas), so the model does not falsely imply that protected beaches are dirtier.
- **Traceable classification provenance**: every coastline segment records whether its beach type is *observed*, *inferred*, or *unclassified*.
- **Closed feedback loop**: AI inspections are designed to be stored in a structure that can later serve as training labels for a supervised predictive model.

---

## 4. Project Objectives

| # | Objective | Type |
|---|---|---|
| O1 | Segment the Tunisian coastline into ~100 m units enriched with beach type, protection status and administrative attributes | MVP |
| O2 | Derive current- and wind-driven onshore transport indicators per segment from Copernicus Marine and ERA5 data | MVP |
| O3 | Produce a configurable, documented multi-criteria **accumulation risk score** and a 5-class risk map | MVP |
| O4 | Fine-tune (or at minimum evaluate) a pretrained instance-segmentation model on TUN-MED-MAR-UAV-LITTER | MVP |
| O5 | Deliver an interactive dashboard integrating the risk map and AI inspection workflow | MVP |
| O6 | Generate a per-beach intelligence report combining predicted risk and observed litter | MVP (simplified) |
| O7 | Simulate floating-litter trajectories with OpenDrift to identify stranding hotspots | Optional |
| O8 | Lay the data foundations for a future supervised (ML) accumulation model | Future |

---

## 5. Two-Stage Solution

```mermaid
flowchart LR
    subgraph S1["STAGE 1 — Predict where litter accumulates"]
        A1["Ocean currents<br/>Copernicus Marine"] --> R["Segment-level<br/>risk scoring"]
        A2["Wind<br/>ERA5"] --> R
        A3["Beach classification<br/>~650 features"] --> R
        A4["Protected areas<br/>WDPA"] --> P["Intervention<br/>priority"]
        R --> H["Coastal risk<br/>heatmap"]
        R --> P
    end

    subgraph S2["STAGE 2 — Inspect what is actually there"]
        B1["UAV imagery<br/>or dataset sample"] --> B2["Instance<br/>segmentation"]
        B2 --> B3["Litter statistics<br/>per beach"]
    end

    H -->|"select high-risk beaches"| B1
    P -->|"rank inspection targets"| B1
    B3 --> D["Beach Intelligence<br/>Report and Dashboard"]
    H --> D
    B3 -.->|"future: ground truth<br/>for supervised model"| R
```

---

## 6. Stage 1 Methodology — Coastal Litter Accumulation Risk

### 6.1 Coastal segmentation and enrichment *(to be developed)*

**Inputs:** coastline shapefile (~110 features), beach classification (~650 beach-line features), WDPA polygons, administrative boundaries.

**Proposed steps:**

1. **Inspect and clean** both shapefiles: CRS, geometry validity, multi-part features, duplicates, gaps, attribute values of `type`.
2. **Reproject** to a metric CRS. **Proposed:** WGS 84 / UTM zone 32N (`EPSG:32632`), which covers longitudes 6°E–12°E and therefore the Tunisian coast. All lengths, distances and buffers are computed in this CRS; outputs for the web are exported in `EPSG:4326`.
3. **Merge and orient** coastline lines so that the sea is consistently on one side (required to compute onshore/offshore direction later).
4. **Split** into segments of a configurable length (default **100 m**; remainders shorter than a minimum length are merged with neighbours). This yields a number of segments in the order of 10⁴, depending on the coastline's detail.
5. **Compute per-segment geometry attributes:** length, midpoint, local **seaward normal vector** (perpendicular to segment direction, pointing to sea).
6. **Transfer beach classification** with a nearest-neighbour spatial join (`geopandas.sjoin_nearest` or QGIS *Join attributes by nearest*) **with provenance**:

| `classification_source` | Rule (thresholds configurable) | Meaning |
|---|---|---|
| `observed` | Segment intersects or lies within a small tolerance (e.g., ≤ 50 m) of a classified beach line | The segment is part of a classified beach |
| `inferred` | Nearest classified beach within a maximum distance (e.g., ≤ 1 km) | Beach type assumed from a neighbour — **not ground truth** |
| `unclassified` | No classified beach within the maximum distance | `beach_type = NULL`; handled explicitly in scoring |

   The distance used is stored in `nearest_class_distance_m`, so inference quality can be filtered and audited.

7. **Protected-area enrichment** (WDPA): spatial join to obtain `is_protected`, `wdpa_id`, `protected_area_name`, `iucn_category` (when available) and `distance_to_protected_m`. A `near_protected` flag can be set for segments within a configurable buffer (e.g., 1 km).
8. **Administrative enrichment:** spatial join with governorate boundaries to support dashboard filtering.
9. **Export** to GeoPackage (`data/processed/coastline_segments/`) and, if used, load into PostGIS.

> [!NOTE]
> Protected status is treated as **environmental sensitivity / conservation importance**, not as a driver of physical litter accumulation. It influences *intervention priority*, not the *accumulation hazard* (see §6.4).

### 6.2 Ocean-current transport indicators *(to be developed)*

**Proposed source:** Copernicus Marine Service, Mediterranean Sea physics products (surface `uo` / `vo` velocities). See §9 for candidate products — **⚠ product ID, resolution and time coverage to verify in the catalogue**.

**Proposed processing:**

1. Download a bounding box around Tunisia (approx. 7°E–12°E, 30°N–38°N, to verify) for the surface level, over a representative period (e.g., at least one full year to capture seasonality; MVP may start with one season).
2. Derive:
   - Speed: `|U| = sqrt(u² + v²)`
   - Direction the current flows **towards** (oceanographic convention): `θ = atan2(u, v)` in degrees clockwise from north.
3. For each segment, sample the nearest **valid sea** grid cells within a nearshore buffer (coarse grids leave gaps along the coast; land-masked cells must be skipped).
4. Compute the **onshore component** by projecting the velocity onto the inward normal:
   `u_onshore = −(u·n_x + v·n_y)` where `n` is the unit **seaward** normal of the segment. Positive values = water moving towards the coast.
5. Aggregate over time into segment indicators:

| Indicator | Definition |
|---|---|
| `current_speed_mean` | Mean surface speed (m/s) |
| `current_onshore_mean` | Mean positive onshore component (m/s) |
| `current_onshore_freq` | Fraction of time steps with onshore flow |
| `current_onshore_seasonal` | Same indicators per season (DJF, MAM, JJA, SON) |

**Approach A — Physical transport modelling (optional / stretch):** Lagrangian particle tracking with **OpenDrift**:
- Seed virtual particles at plausible sources (river mouths, ports, urban outfalls, offshore shipping lanes — sources to be documented) or uniformly across the domain.
- Force with Copernicus currents (+ windage from ERA5, + optionally Stokes drift if a suitable wave product is verified).
- Record particles stranding on the coastline and count **stranding density per segment**, normalized by number of seeded particles.
- **Feasibility assessment required:** compute cost, coastline resolution of the land mask vs. 100 m segments, forcing resolution (km-scale) vs. beach scale, and absence of beach-specific stranding/resuspension physics. Results would be interpreted as **relative regional exposure**, not beach-level truth.

### 6.3 Wind transport indicators *(to be developed)*

**Proposed source:** ERA5 hourly single-level reanalysis — `10m_u_component_of_wind` (`u10`) and `10m_v_component_of_wind` (`v10`).

> [!WARNING]
> **Direction conventions must not be mixed.**
> - **Meteorological wind direction** = the direction the wind blows **FROM** (a "north wind" comes from the north).
> - **Debris transport direction** = the direction the wind pushes objects **TOWARDS** = meteorological direction + 180°.
> - **Ocean-current direction** (oceanographic convention) = direction the water flows **TOWARDS**.
>
> CoastPulse will store vectors as `(u, v)` components internally and derive directions only for display, labelling each one explicitly (`wind_from_deg`, `wind_to_deg`, `current_to_deg`).

**Proposed processing:**
1. `wind_speed = sqrt(u10² + v10²)`; `wind_from_deg = (270 − atan2(v10, u10)·180/π) mod 360`; `wind_to_deg = (wind_from_deg + 180) mod 360`.
2. Project onto the segment inward normal (as for currents) → `wind_onshore` component.
3. Aggregate: mean onshore wind, frequency of onshore wind, frequency of strong onshore wind (above a configurable threshold), seasonal wind roses for selected beaches.
4. **Windage:** floating debris drifts with a fraction of the wind speed, depending on how much of the object is exposed above water. A windage coefficient on the order of a few percent of wind speed is commonly used in drift modelling; the value(s) chosen will be **documented as an assumption** and tested with a sensitivity analysis.
5. **Combined surface-drift proxy** (planned): `drift_onshore = u_onshore_current + α · u_onshore_wind`, with `α` = windage coefficient.

### 6.4 Approach B — Multi-criteria spatial risk scoring *(MVP)*

The MVP uses a transparent, configurable weighted-sum model. Two separate scores are proposed to avoid conflating physics and conservation value:

```mermaid
flowchart TB
    subgraph H["Accumulation hazard — physical and anthropogenic pressure"]
        I1["Current onshore exposure"]
        I2["Wind onshore exposure"]
        I3["Land-based pressure proxy<br/>from beach type"]
        I4["Coastal exposure / morphology<br/>optional"]
    end
    H --> AS["accumulation_score 0 to 1"]
    AS --> RC["risk_category<br/>Very Low to Very High"]
    S["Environmental sensitivity<br/>protected-area status and distance"] --> PS["priority_score 0 to 1"]
    AS --> PS
```

**Step 1 — Normalization.** Each indicator `x_i` is rescaled to `[0, 1]` across all segments, using **percentile rank** (robust to outliers) or min–max (alternative). The method is recorded in the run metadata.

**Step 2 — Categorical indicators.** Beach type is mapped to a *land-based pressure proxy* via an explicit, documented lookup table (initial expert values, e.g. `urban` and `touristic` high, `remote` low). `unclassified` segments receive a neutral value (e.g., the median) and are flagged — never silently treated as `remote`.

**Step 3 — Accumulation score.**
`accumulation_score = Σ w_i · x_i`, with `Σ w_i = 1`, `w_i ≥ 0`.

**Step 4 — Intervention priority (separate output).**
`priority_score = accumulation_score · (1 + β · sensitivity)` (renormalized), where `sensitivity` derives from `is_protected` / distance to protected area, and `β` is configurable. This expresses *"where would litter matter most"*, not *"where litter is more likely"*.

**Step 5 — Risk categories.** Two documented options, selectable per run:

| Method | Rule | When to use |
|---|---|---|
| **Quantile (default)** | Quintiles of `accumulation_score`: bottom 20 % = Very Low … top 20 % = Very High | Relative ranking for prioritization; always yields 5 balanced classes |
| **Fixed thresholds** | e.g. `<0.2` Very Low, `<0.4` Low, `<0.6` Moderate, `<0.8` High, `≥0.8` Very High | Comparing runs across time/scenarios on an absolute scale |

#### How weights will be selected, documented and tested

| Step | Practice |
|---|---|
| **Selection** | Initial weights from literature review and team expert judgement (optionally structured with pairwise comparison, e.g. AHP). Physical transport indicators are expected to dominate the hazard score. |
| **Documentation** | Weights, normalization method, lookup tables and thresholds are stored in a versioned configuration (planned) and copied into each run's metadata (`model_version`, `weights_json`). Rationale is written in `docs/methodology/`. |
| **Sensitivity testing** | One-at-a-time perturbation (e.g. ±25 % per weight, renormalized) and random weight sampling; report **rank stability** (Spearman correlation of segment ranks, overlap of the top-10 % segments). |
| **Sanity checks** | Visual review of top-ranked segments against known context (ports, urban beaches, river mouths); check that `unclassified` segments are not systematically biased. |
| **Validation (when data exists)** | Compare ranks with any independent litter observations (see §16). |

> [!CAUTION]
> **What the score is — and is not.**
>
> | Term | Meaning | Does CoastPulse MVP produce it? |
> |---|---|---|
> | **Risk score** | A dimensionless, weighted index of exposure to accumulation drivers | ✅ Yes |
> | **Relative accumulation likelihood** | A *ranking* of segments from less to more likely to accumulate litter | ✅ Yes, as an interpretation of the score |
> | **Statistically calibrated probability** | e.g. "P = 0.73 that > N items/100 m² are present" — requires labelled observations and calibration | ❌ **No** |
>
> The `risk_score` must never be displayed as a percentage probability.

### 6.5 Future supervised machine-learning model *(future work)*

Candidate models: **Random Forest**, **XGBoost**, **LightGBM**, **Gradient Boosting**.

A reliable supervised model requires:

1. **Labels:** historical litter observations (counts, densities or presence/absence) at known locations and dates — e.g., standardized beach litter surveys, or accumulated CoastPulse georeferenced inspections.
2. **Temporal matching:** environmental features computed for the time window preceding each observation (litter accumulates over days to weeks; the lag must be justified).
3. **Spatial independence:** spatial or grouped cross-validation (blocking by beach or coastal region), because adjacent segments are strongly autocorrelated.
4. **Calibration:** probability calibration (Platt scaling / isotonic regression) evaluated with reliability diagrams and Brier score, on an independent test set.
5. **Sufficient coverage:** observations across beach types, seasons and regions; otherwise the model only learns where surveys happened.

Until these conditions are met, CoastPulse outputs remain **risk scores**, not probabilities.

### 6.6 Prediction output *(expected output)*

GIS layer (GeoPackage / GeoJSON / PostGIS table) with one feature per coastline segment:

| Attribute | Type | Description |
|---|---|---|
| `segment_id` | text / int | Stable unique identifier |
| `geometry` | LineString | Segment geometry (`EPSG:4326` for web, `EPSG:32632` for analysis) |
| `length_m` | float | Segment length |
| `governorate` | text | Administrative unit |
| `beach_type` | enum / NULL | `touristic`, `urban`, `semi-urban`, `semi-rural`, `remote` |
| `classification_source` | enum | `observed` / `inferred` / `unclassified` |
| `nearest_class_distance_m` | float | Distance to the nearest classified beach |
| `is_protected` | bool | Inside a WDPA area |
| `distance_to_protected_m` | float | Distance to nearest protected area |
| `current_speed` | float | Mean surface current speed (m/s) |
| `current_onshore_mean` | float | Mean onshore current component (m/s) |
| `wind_speed` | float | Mean 10 m wind speed (m/s) |
| `wind_onshore_mean` | float | Mean onshore wind component (m/s) |
| `risk_score` | float [0–1] | Accumulation score (not a probability) |
| `risk_category` | enum | Very Low / Low / Moderate / High / Very High |
| `priority_score` | float [0–1] | Risk × sensitivity |
| `data_timestamp` | text / date range | Period of the environmental data used |
| `model_version` | text | Identifier of the scoring configuration |

Visualized as a **continuous colour ramp** or **5-class categorized** line layer along the coast.

---

## 7. Stage 2 Methodology — AI Litter Detection from UAV Imagery

### 7.1 Dataset: TUN-MED-MAR-UAV-LITTER

- UAV imagery over Tunisian Mediterranean beaches with **polygon-based** litter annotations.
- Seven classes: **Cardboard, Fabric, Glass, Metal, Other, Plastic, Wood**.
- Sources: [Kaggle](https://www.kaggle.com/datasets/moatazharrazi/tun-med-mar-uav-litter) · [Zenodo record 21965497](https://zenodo.org/records/21965497) *(⚠ to verify both links and that they refer to the same release)*.

**Before designing the final pipeline, the following must be inspected (⚠ to verify):**

| Question | Why it matters |
|---|---|
| Annotation format (COCO JSON, YOLO-seg TXT, VOC, CVAT, LabelMe, …) | Determines conversion path (polygon → YOLO-seg / COCO masks) |
| Image size and number of images per class | Tiling strategy, class imbalance handling |
| Existing train/val/test split, and per-image survey/beach identifiers | Leakage-free splitting |
| EXIF GPS, altitude, camera model, orthomosaics | Whether georeferencing and area in m² are possible |
| Ground sampling distance (GSD) | Converting pixel areas to physical areas |
| Licence and citation requirements | Lawful use in a public demo |

### 7.2 Proposed training pipeline *(to be developed)*

```mermaid
flowchart LR
    A["Raw images<br/>+ polygon annotations"] --> B["Format inspection<br/>and validation"]
    B --> C["Convert polygons<br/>to YOLO-seg or COCO"]
    C --> D["Group-aware split<br/>by survey / beach"]
    D --> E["Tiling<br/>e.g. 640 or 1024 px<br/>with overlap"]
    E --> F["Augmentation"]
    F --> G["Fine-tune pretrained<br/>YOLO-seg"]
    G --> H["Evaluate per class<br/>mask mAP, P, R, F1"]
    H --> I["Export best weights<br/>models/trained/"]
    G -.->|"baseline comparison<br/>optional"| J["Mask R-CNN"]
```

| Technique | Proposed approach |
|---|---|
| **Primary model** | Ultralytics YOLO segmentation (e.g. a small/medium `-seg` variant), pretrained on COCO, fine-tuned via transfer learning |
| **Alternative** | Mask R-CNN (Detectron2 or torchvision) as a baseline if time allows |
| **Polygon → mask** | Convert to YOLO-seg normalized polygons or COCO RLE masks; validate by overlaying converted labels on images |
| **Small objects** | Train on tiles; at inference use sliced prediction (e.g. SAHI-style slicing) and merge overlapping detections |
| **Augmentation** | Flips, 90° rotations (nadir imagery is rotation-invariant), scale jitter, brightness/contrast/HSV shifts (sand glare, shadows), mosaic; avoid augmentations that distort object appearance unrealistically |
| **Class imbalance** | Inspect distribution; use class-aware sampling/oversampling of rare classes, tune loss weighting if supported; report per-class metrics rather than only the mean |
| **Splits** | **Group-aware** split (e.g. `GroupShuffleSplit` / `GroupKFold` by survey or beach). Overlapping/adjacent frames from the same flight must not appear in both train and test. Tiles from one image always stay in the same split. |
| **Reproducibility** | Fixed seeds, logged hyperparameters, saved split manifests, checkpoints in `models/checkpoints/` |

> [!NOTE]
> **Licensing note:** Ultralytics YOLO is distributed under **AGPL-3.0** (commercial licence available). This is acceptable for an open hackathon prototype but must be reviewed before any commercial deployment. Detectron2 is Apache-2.0.

### 7.3 AI output per image *(expected output)*

| Output | Computation |
|---|---|
| Detected objects | Instance list after confidence threshold + NMS |
| Waste category | One of 7 classes |
| Confidence score | Model score per instance |
| Segmentation mask | Polygon / binary mask per instance |
| Count per category | Aggregation of instances |
| Segmented area | **Pixels** always; **m²** only if GSD is known: `area_m² = n_pixels · GSD²`, with `GSD = (sensor_width · altitude) / (focal_length · image_width)` |
| Litter coverage | `union(mask pixels) / image pixels` (%) |
| Litter density | Objects per m² (or per 100 m²) if GSD known; otherwise objects per image / per megapixel, **labelled as such** |
| Spatial distribution | Map of detections **only** if image is georeferenced (GPS + orientation, or orthomosaic); otherwise an in-image heat/density overlay |

### 7.4 Demonstration mode and data-honesty rules

During the hackathon the team will probably **not** be able to fly new drone surveys over the selected demonstration beaches. The application will therefore support three explicitly labelled inspection modes:

| `inspection_mode` | Description | Shown on map as geo-accurate? | UI label |
|---|---|---|---|
| `dataset_sample` | Real image from TUN-MED-MAR-UAV-LITTER used to test the model | ❌ No | "Dataset sample — model test" |
| `simulated_assignment` | A dataset image associated with a selected beach **for demonstration only** | ❌ No | "⚠ SIMULATED INSPECTION — image not captured at this beach" |
| `georeferenced_field` | Image with reliable GPS/orthomosaic actually captured at the beach | ✅ Yes | "Field inspection — georeferenced" |

Rules enforced by design:
- A dataset image is **never** presented as newly captured imagery from a named beach.
- Without reliable GPS or orthomosaic information, detections are **never** drawn as a geographic litter map.
- The full inference → statistics → report workflow is still demonstrated in all modes.

---

## 8. Dashboard

### 8.1 Frontend choice: React + FastAPI (recommended)

| Criterion | Streamlit | React + FastAPI |
|---|---|---|
| Speed to first prototype | ⭐⭐⭐ Very fast, pure Python | ⭐⭐ Requires JS/TS work |
| Calling a model API robustly | Script re-runs on every interaction; long inference blocks the session unless carefully cached | Asynchronous `fetch` calls, loading states, cancellations and error handling are natural |
| Large map layers (~10⁴ segments) | Folium maps are re-rendered as HTML on reruns → slow, map state lost | Map component persists; layers updated without full reload |
| Image upload + before/after comparison | Basic uploader; comparison sliders require third-party components | Full control: drag-and-drop upload, compare slider, mask overlays with opacity toggles |
| Professional GIS look & feel | Limited theming | Full design control |
| Separation of model and UI | Model runs inside UI process | Model served once by backend; UI stays responsive |

**Decision (proposed):** a **React (Vite + TypeScript)** single-page app calling a **FastAPI** backend.
- **Maps:** Leaflet via `react-leaflet` (the same engine Folium generates, so Folium remains useful for quick map prototyping in notebooks), with GeoJSON layers.
- **Charts:** Plotly via `react-plotly.js` (Plotly is also usable in notebooks for prototyping).
- **Fallback:** if front-end capacity becomes a bottleneck, a Streamlit prototype can consume the same FastAPI endpoints.

### 8.2 Pages *(to be developed)*

#### Page 1 — Coastal Risk Overview
- Interactive map of Tunisia with the full coastline coloured by `risk_category` (or continuous `risk_score`).
- Toggleable layers: beach classification, protected areas, risk heatmap, simulated drift tracks (if Approach A is implemented).
- Risk legend with the **classification method** stated (quantile vs fixed thresholds).
- KPI cards: number of High / Very High segments, km of high-risk coast, % of protected coast at high risk.
- Environmental **data timestamp** and `model_version` always visible.
- Filters: governorate, beach type, protection status, classification source (`observed` / `inferred` / `unclassified`).
- Click a segment → side panel with all attributes and a "Send to inspection" action.

#### Page 2 — Beach Inspection & AI Analysis
- Select a beach (pre-filtered by risk).
- Upload an image **or** choose a demonstration image; the inspection mode badge (§7.4) is mandatory and visible.
- Run segmentation → original image, mask overlay, **side-by-side / slider comparison**, per-class colour legend.
- Table of detected objects with class, confidence and area; confidence-threshold slider.

#### Page 3 — Pollution Statistics
- Total detected objects; distribution across the 7 categories (bar + donut chart).
- Plastic percentage, coverage %, estimated area (pixels or m² with unit shown), object density.
- Hotspots: inside-image density grid, or on-map hotspots **only** for georeferenced inspections.
- Comparison across inspections/beaches.

#### Page 4 — Beach Intelligence Report
- Two clearly separated panels: **🔮 Predicted risk** (Stage 1) vs **👁 Observed litter** (Stage 2).
- Beach characteristics, protection status, inspection date and mode.
- Suggested intervention from a transparent rule table (e.g. *High risk + high plastic share + protected* → priority clean-up and source investigation).
- Export as PDF/HTML report (planned).

### 8.3 Visual design guidelines

| Token | Role | Suggested colour |
|---|---|---|
| Deep navy | App bar, headers, primary text on light | `#0B2545` |
| Marine blue | Primary actions, links | `#13315C` / `#1D4E89` |
| Teal | Accents, selected states, sea layers | `#0E9594` |
| Sand / beige | Panels, coastline context, land | `#F2E8CF` |
| White | Backgrounds, cards | `#FFFFFF` |
| Subtle green | Protected areas, positive indicators | `#5C9E6E` |
| Risk ramp | Very Low → Very High | Sequential, colour-blind-safe (e.g. light yellow → dark red), **distinct from the brand palette** |

Principles: the map is the hero; minimal chrome; consistent units; every derived number states its source and whether it is **predicted**, **observed** or **simulated**.

---

## 9. Data Sources and References

> Legend: ✅ widely documented characteristic · ⚠ **to verify** on the official source before use · 🔎 potential source requiring investigation.

### 9.1 Summary

| # | Source | Role in CoastPulse | Priority |
|---|---|---|---|
| 1 | Copernicus Marine Service | Surface currents → transport indicators, drift forcing | MVP |
| 2 | ERA5 (Copernicus CDS) | 10 m winds → wind transport, windage | MVP |
| 3 | Protected Planet / WDPA | Protected-area status → sensitivity | MVP |
| 4 | OpenStreetMap | Basemap, ports, river mouths, beaches, possibly admin boundaries | MVP (basemap) / optional (features) |
| 5 | Google Earth Engine | Cloud processing of Sentinel-2 / ERA5 | Optional |
| 6 | TUN-MED-MAR-UAV-LITTER | Training/evaluation of segmentation model; demo images | MVP |
| 7 | OpenDrift | Lagrangian particle-tracking framework | Optional |
| 8 | Tunisian beach classification (Zenodo) | Beach type per segment | MVP |
| 9 | Tunisia shoreline change (World Bank) | Coastal exposure / morphology indicator | 🔎 Optional |
| 10 | Sentinel-2 (Copernicus Data Space) | Visual context, coastline verification | Optional |

### 9.2 Details

#### 1. Copernicus Marine Service — <https://marine.copernicus.eu/>
| Item | Details |
|---|---|
| Information | Ocean physics analyses, forecasts and reanalyses, including sea-surface current components (`uo` eastward, `vo` northward). |
| Contribution | Current speed/direction, onshore components, seasonal circulation; forcing for OpenDrift. |
| Candidate products | Mediterranean Sea Physics **Analysis and Forecast** and Mediterranean Sea Physics **Reanalysis** products (commonly referenced as `MEDSEA_ANALYSISFORECAST_PHY_006_013` and `MEDSEA_MULTIYEAR_PHY_006_004`) — ⚠ **exact IDs, dataset names and versions to verify in the catalogue**. |
| Spatial resolution | Mediterranean physics products are documented at roughly 1/24° (~4 km) horizontal resolution — ⚠ to verify per product. Coarse relative to 100 m segments: values represent the nearshore regional regime, not surf-zone dynamics. |
| Temporal resolution | Hourly / daily / monthly means depending on dataset — ⚠ to verify. |
| Coverage | Mediterranean Sea (includes Tunisian waters). |
| Access | Free account; `copernicusmarine` Python toolbox (subset/download) or web download as **NetCDF**. |
| Licence | Free and open under the Copernicus Marine service conditions; attribution required — ⚠ to verify current terms. |

#### 2. ERA5 — <https://cds.climate.copernicus.eu/>
| Item | Details |
|---|---|
| Information | ECMWF global atmospheric reanalysis; dataset *ERA5 hourly data on single levels*, variables `10m_u_component_of_wind`, `10m_v_component_of_wind` (also wave variables in related datasets). |
| Contribution | Wind speed/direction, onshore wind component, windage forcing. |
| Spatial resolution | 0.25° × 0.25° (~25–30 km) for atmospheric single-level fields ✅ |
| Temporal resolution | Hourly ✅, from 1940 to near-present (few days' latency) ✅ |
| Coverage | Global. |
| Access | Free CDS account, acceptance of dataset licence, `cdsapi` Python client; output **NetCDF** or GRIB. Also mirrored on Google Earth Engine. |
| Licence | Copernicus licence (CC-BY 4.0 for CDS datasets) with attribution — ⚠ confirm on dataset page. |

#### 3. Protected Planet / WDPA — <https://www.protectedplanet.net/>
| Item | Details |
|---|---|
| Information | World Database on Protected Areas (UNEP-WCMC & IUCN): boundaries, names, designation, IUCN category, marine/terrestrial flag. |
| Contribution | `is_protected`, `wdpa_id`, name, IUCN category, distance to protected area → sensitivity/priority. |
| Spatial resolution | Vector polygons (some sites reported only as points) — accuracy varies by country submission. |
| Temporal resolution | Updated regularly (monthly releases) ✅ |
| Coverage | Global; country-level downloads available. |
| Access | Web download (Shapefile / File Geodatabase / CSV) per country; Protected Planet API requires a token — ⚠ to verify. |
| Licence | Free for **non-commercial** use with citation; commercial use requires permission (e.g. via IBAT) — ⚠ read current terms. Data may not be redistributed in raw form; the repo should store only derived attributes if required. |

#### 4. OpenStreetMap — <https://www.openstreetmap.org/>
| Item | Details |
|---|---|
| Information | Crowd-sourced vector data: `natural=coastline`, `natural=beach`, ports/harbours, waterways, urban areas, possibly governorate boundaries. |
| Contribution | Basemap tiles; candidate litter source locations (river mouths, ports) for particle seeding; cross-check of coastline. |
| Resolution | Vector, variable completeness. |
| Temporal | Continuously updated. |
| Access | Overpass API, country extracts (e.g. Geofabrik), `osmnx`. Tile servers have usage policies — use a compliant tile provider for the demo. |
| Licence | **ODbL** — attribution "© OpenStreetMap contributors" required; share-alike for derived databases. |

#### 5. Google Earth Engine — <https://earthengine.google.com/>
| Item | Details |
|---|---|
| Information | Cloud geospatial platform hosting large catalogues (Sentinel-2, ERA5 and others). |
| Contribution | Optional: compute Sentinel-2 composites or ERA5 statistics without downloading large archives. |
| Resolution / temporal | Depends on dataset. Asset IDs ⚠ to be verified in the GEE catalogue before use (not listed here on purpose). |
| Access | Registered Google Cloud project; Python API (`earthengine-api`, `geemap`). |
| Licence | Free for non-commercial / research use subject to registration and terms — ⚠ to verify; underlying datasets keep their own licences. |

#### 6. TUN-MED-MAR-UAV-LITTER — <https://www.kaggle.com/datasets/moatazharrazi/tun-med-mar-uav-litter> · alt. <https://zenodo.org/records/21965497>
| Item | Details |
|---|---|
| Information | UAV images of Tunisian Mediterranean beaches with polygon annotations for 7 litter classes. |
| Contribution | Model fine-tuning and evaluation; representative demo imagery. |
| Spatial resolution | GSD / flight altitude ⚠ to verify. |
| Temporal | Acquisition dates ⚠ to verify. |
| Coverage | Tunisian Mediterranean beaches — exact sites ⚠ to verify. |
| Access | Kaggle download (account / API) or Zenodo download. |
| Licence | ⚠ To verify on the dataset page; cite the authors in all outputs. |

#### 7. OpenDrift — <https://opendrift.github.io/>
| Item | Details |
|---|---|
| Information | Open-source Python framework for Lagrangian trajectory modelling (generic `OceanDrift`, plus specialised modules, including one for plastic drift — ⚠ to verify current module list). |
| Contribution | Optional simulation of floating-litter trajectories and stranding hotspots. |
| Inputs | CF-compliant NetCDF forcing (currents, winds, optionally waves/Stokes drift) through its reader system; land mask for stranding. |
| Constraints | Compute time; coastline/land-mask resolution vs 100 m segments; forcing resolution; validation absent. |
| Licence | Open source (GPL-2.0) — ⚠ verify. |

#### 8. Tunisian beach classification dataset — <https://zenodo.org/> (exact record ⚠ to document)
| Item | Details |
|---|---|
| Information | ~650 beach-line features with attribute `type` ∈ {`touristic`, `urban`, `semi-urban`, `semi-rural`, `remote`}. **Already obtained by the team.** |
| Contribution | Land-based pressure proxy and dashboard filtering. |
| Resolution / temporal | Vector lines; reference date and classification methodology ⚠ to document. |
| Access | Zenodo download (Shapefile). |
| Licence | ⚠ To verify; cite the record DOI. |

#### 9. Tunisia shoreline change — World Bank 🔎
| Item | Details |
|---|---|
| Information | Potential shoreline erosion/accretion indicators for Tunisia. |
| Contribution | Optional coastal exposure / morphology indicator. |
| Status | **Potential source requiring investigation** — exact dataset, format, resolution, period and licence unknown. |
| Licence | World Bank data is often CC-BY 4.0 — ⚠ verify for the specific dataset. |

#### 10. Sentinel-2 — <https://dataspace.copernicus.eu/>
| Item | Details |
|---|---|
| Information | Multispectral optical imagery (13 bands). |
| Contribution | Visual context of beaches, verification of coastline position and beach extent. **Not suitable for detecting individual litter items** (resolution far coarser than litter objects). |
| Spatial resolution | 10 m / 20 m / 60 m depending on band ✅ |
| Temporal resolution | ~5-day revisit with two satellites at the equator; more frequent at higher latitudes ✅ |
| Coverage | Global land and coastal waters. |
| Access | Copernicus Data Space Ecosystem (browser, APIs such as STAC/OData/Sentinel Hub), or GEE. Format: SAFE / JP2 / GeoTIFF (COG). |
| Licence | Free, full and open Copernicus data policy, attribution required. |

### 9.3 Additional potential sources (🔎 to investigate)
- **Governorate boundaries:** OSM, GADM or geoBoundaries — licence differs per source (GADM restricts commercial use).
- **Wave / Stokes drift:** Copernicus Marine Mediterranean wave products — for windage/wave-driven transport.
- **Beach litter survey data (for validation):** regional or citizen-science monitoring programmes covering Tunisia — availability unknown.

---

## 10. Proposed Technologies and Libraries

| Layer | Technologies (proposed) | Purpose |
|---|---|---|
| Language | Python 3.11+, TypeScript | Analysis & backend; frontend |
| Geospatial | GeoPandas, Shapely 2, PyProj, Fiona/Pyogrio, Rasterio, QGIS (manual QA) | Vector processing, CRS, segmentation |
| Gridded data | xarray, netCDF4, Dask (optional), `copernicusmarine`, `cdsapi` | Currents/wind access and aggregation |
| Transport modelling | OpenDrift (optional) | Particle tracking |
| Scoring / ML | NumPy, pandas, scikit-learn; XGBoost / LightGBM (future) | Risk model, sensitivity analysis |
| Computer vision | PyTorch, Ultralytics YOLO-seg, OpenCV, Pillow, pycocotools; SAHI (optional); Detectron2 (optional) | Training, inference, mask processing |
| Backend | FastAPI, Uvicorn, Pydantic, GeoAlchemy2 / SQLAlchemy (if PostGIS) | REST API, model serving |
| Database | GeoPackage files (MVP) → PostgreSQL + PostGIS (if time allows) | Storage |
| Frontend | React, Vite, TypeScript, react-leaflet, react-plotly.js | Dashboard |
| Notebooks | Jupyter, Folium, Plotly, Matplotlib | Exploration & prototyping |
| Quality | pytest, ruff/black, pre-commit | Tests & consistency |
| Experiment tracking | Ultralytics built-in logs; optional MLflow / Weights & Biases | Reproducibility |

---

## 11. Technical Architecture

```mermaid
flowchart TB
    subgraph EXT["External data sources"]
        CMEMS["Copernicus Marine<br/>NetCDF"]
        ERA["ERA5 / CDS<br/>NetCDF"]
        WDPA["WDPA<br/>Shapefile / GDB"]
        OSM["OpenStreetMap"]
        LOCAL["Team datasets<br/>coastline + beach types<br/>Shapefile"]
        UAV["TUN-MED-MAR-UAV-LITTER<br/>images + polygons"]
    end

    subgraph PIPE["Offline processing pipeline — src/"]
        ACQ["data_acquisition"]
        PRE["preprocessing"]
        GEO["geospatial<br/>segmentation and enrichment"]
        OCE["oceanography<br/>current/wind indicators<br/>OpenDrift optional"]
        PRED["prediction<br/>risk scoring"]
        CV["computer_vision<br/>training and inference"]
        ANA["analytics<br/>litter statistics"]
    end

    subgraph STORE["Storage"]
        FILES[("data/processed<br/>GeoPackage / GeoJSON / CSV")]
        DB[("PostgreSQL + PostGIS<br/>optional")]
        MODELS[("models/<br/>weights")]
        OUT[("outputs/<br/>masks, reports")]
    end

    subgraph APP["Application"]
        API["FastAPI backend<br/>api / services / schemas"]
        UI["React dashboard<br/>4 pages"]
    end

    CMEMS --> ACQ
    ERA --> ACQ
    WDPA --> ACQ
    OSM --> ACQ
    LOCAL --> PRE
    ACQ --> PRE --> GEO --> OCE --> PRED
    PRED --> FILES
    FILES -.-> DB
    UAV --> CV --> MODELS
    MODELS --> API
    FILES --> API
    DB -.-> API
    API --> ANA --> OUT
    API <-->|"REST / JSON / GeoJSON<br/>multipart image upload"| UI
```

### 11.1 Module communication and formats

| From → To | Mechanism | Format |
|---|---|---|
| External → `data_acquisition` | APIs / manual download | NetCDF, Shapefile, GDB, GeoJSON |
| `preprocessing` → `geospatial` | Files on disk | GeoPackage (`EPSG:32632`) |
| `oceanography` → `prediction` | Files on disk | NetCDF (gridded), CSV/Parquet (per-segment indicators keyed by `segment_id`) |
| `prediction` → storage | Files / DB load | GeoPackage, GeoJSON (`EPSG:4326`), PostGIS table |
| `computer_vision` training → `models/` | Files | `.pt` weights (+ optional ONNX) |
| Backend ↔ Dashboard | HTTP REST | JSON, GeoJSON, PNG/JPEG (base64 or URL), `multipart/form-data` upload |
| `analytics` → `outputs/` | Files | JSON/CSV stats, PNG overlays, HTML/PDF reports |

### 11.2 Proposed API endpoints *(to be developed)*

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness + model-loaded status |
| `GET` | `/segments` | GeoJSON segments; filters: `governorate`, `beach_type`, `is_protected`, `risk_category`, `bbox` |
| `GET` | `/segments/{segment_id}` | Full segment attributes |
| `GET` | `/beaches` | Beaches with aggregated risk |
| `GET` | `/protected-areas` | Simplified protected-area polygons |
| `GET` | `/samples` | Demo image catalogue (with `inspection_mode`) |
| `POST` | `/inspections` | Upload image (or sample id) + beach id + mode → runs inference |
| `GET` | `/inspections/{id}` | Detections, overlay image, statistics |
| `GET` | `/reports/{beach_id}` | Combined risk + inspection report |

**Robustness measures (planned):** the model is loaded **once** at startup; inference runs in a worker thread so the API stays responsive; upload size and type limits; large images are resized/tiled; clear error responses consumed by UI loading/error states; segment GeoJSON is simplified and cached.

### 11.3 Where georeferencing is required — and why

| Component | Georeferencing needed? | Reason |
|---|---|---|
| Coastline segments, beach types, WDPA | ✅ Yes, consistent CRS | Spatial joins, distances, lengths in metres |
| Current / wind grids | ✅ Yes (lat/lon grid) | Sampling at segment locations; normal-vector projections |
| Risk map | ✅ Yes | Display and filtering on the map |
| UAV image for **detection** | ❌ No | The model works in pixel space |
| UAV image for **area in m²** | ⚠ Partially | Needs GSD (altitude + camera intrinsics), not full georeferencing |
| UAV detections **on a map** | ✅ Yes (GPS + orientation, or orthomosaic GeoTIFF) | Otherwise any map placement would be fabricated |
| Linking inspection to a beach | ✅ Yes for `georeferenced_field`; ❌ for `simulated_assignment` (must be labelled) | Data honesty |

---

## 12. Data Flow

```mermaid
flowchart TD
    A["Environmental datasets<br/>NetCDF · Shapefile · GDB"] --> B["Data acquisition and preprocessing<br/>CRS harmonization, cleaning, subsetting"]
    B --> C["Coastal segmentation and geospatial enrichment<br/>100 m segments · beach type · WDPA · governorate"]
    C --> D["Current / wind transport analysis<br/>onshore components · seasonality · optional OpenDrift"]
    D --> E["Coastal accumulation risk estimation<br/>normalization · weighted score · priority"]
    E --> F["Risk heatmap generation<br/>GeoPackage / GeoJSON · 5 classes"]
    F --> G["Selection of high-risk beaches"]
    G --> H["Drone imagery or representative dataset imagery<br/>labelled by inspection_mode"]
    H --> I["AI instance segmentation<br/>YOLO-seg · tiling · masks"]
    I --> J["Beach-level litter statistics<br/>counts · coverage · area · density"]
    J --> K["CoastPulse dashboard<br/>Overview · Inspection · Statistics · Report"]
    F --> K
```

### Inference sequence (planned)

```mermaid
sequenceDiagram
    actor U as User
    participant UI as React Dashboard
    participant API as FastAPI
    participant M as Segmentation Model
    participant S as Storage

    U->>UI: Select beach + upload / choose sample image
    UI->>API: POST /inspections (image, beach_id, inspection_mode)
    API->>API: Validate file, size, mode
    API->>M: Tiled inference
    M-->>API: Instances (class, score, mask)
    API->>API: Compute counts, coverage, area, density
    API->>S: Save inspection, detections, overlay
    API-->>UI: JSON results + overlay URL
    UI-->>U: Comparison view, charts, mode badge
```

---

## 13. Proposed Database Structure

The MVP can run on **GeoPackage/GeoJSON files**; the schema below is designed so it can be migrated to **PostgreSQL + PostGIS** without changes to the API contract.

```mermaid
erDiagram
    COASTLINE_SEGMENT ||--o{ ENVIRONMENTAL_INDICATOR : has
    COASTLINE_SEGMENT ||--o{ RISK_ASSESSMENT : scored_by
    COASTLINE_SEGMENT }o--o| PROTECTED_AREA : within_or_near
    COASTLINE_SEGMENT }o--o| BEACH : belongs_to
    MODEL_RUN ||--o{ RISK_ASSESSMENT : produces
    BEACH ||--o{ INSPECTION : inspected_in
    INSPECTION ||--o{ DETECTION : contains
    INSPECTION }o--|| UAV_IMAGE : uses

    COASTLINE_SEGMENT {
        string segment_id PK
        geometry geom
        float length_m
        string governorate
        string beach_type
        string classification_source
        float nearest_class_distance_m
        bool is_protected
        string wdpa_id FK
        float distance_to_protected_m
    }
    ENVIRONMENTAL_INDICATOR {
        string segment_id FK
        string period
        float current_speed_mean
        float current_onshore_mean
        float current_onshore_freq
        float wind_speed_mean
        float wind_onshore_mean
        float stranding_density
    }
    MODEL_RUN {
        string model_version PK
        json weights_json
        string normalization
        string category_method
        string data_timestamp
        datetime created_at
    }
    RISK_ASSESSMENT {
        string segment_id FK
        string model_version FK
        float risk_score
        string risk_category
        float priority_score
    }
    PROTECTED_AREA {
        string wdpa_id PK
        string name
        string iucn_category
        string designation
        geometry geom
    }
    BEACH {
        string beach_id PK
        string name
        string beach_type
        geometry geom
    }
    UAV_IMAGE {
        string image_id PK
        string source_dataset
        string file_path
        bool has_gps
        float gsd_cm
        datetime captured_at
    }
    INSPECTION {
        string inspection_id PK
        string beach_id FK
        string image_id FK
        string inspection_mode
        datetime inspection_date
        string cv_model_version
        int total_objects
        float coverage_pct
        float area_m2
        float density
    }
    DETECTION {
        string detection_id PK
        string inspection_id FK
        string category
        float confidence
        json mask_polygon
        float area_px
        float area_m2
        geometry geom_optional
    }
```

**Important constraints (planned):** `inspection_mode ∈ {dataset_sample, simulated_assignment, georeferenced_field}`; `DETECTION.geom_optional` may only be populated when `inspection_mode = georeferenced_field`; `area_m2` is `NULL` when GSD is unknown.

---

## 14. Directory Structure

All directories below have been created **empty**. Minor addition vs. the initial plan: `data/raw/admin_boundaries/` (needed for the governorate filter).

```text
CoastPulse/
├── README.md
├── data/                              # Not intended for version control (large / licensed data)
│   ├── raw/                           # Original, untouched inputs
│   │   ├── coastline/                 # Tunisian coastline shapefile (~110 features)
│   │   ├── beach_classification/      # ~650 classified beach lines
│   │   ├── protected_areas/           # WDPA extracts
│   │   ├── admin_boundaries/          # Governorate boundaries (added)
│   │   ├── ocean_currents/            # Copernicus Marine NetCDF
│   │   ├── wind/                      # ERA5 NetCDF
│   │   └── uav_litter/                # TUN-MED-MAR-UAV-LITTER
│   ├── processed/
│   │   ├── coastline_segments/        # 100 m enriched segments (GeoPackage)
│   │   ├── environmental_indicators/  # Per-segment current/wind indicators
│   │   ├── risk_maps/                 # Scored segments per model_version
│   │   └── georeferenced_inspections/ # Only truly georeferenced inspection outputs
│   └── samples/                       # Small demo subset (images labelled by mode)
├── notebooks/
│   ├── 01_data_exploration/
│   ├── 02_coastal_preprocessing/
│   ├── 03_ocean_current_analysis/
│   ├── 04_wind_analysis/
│   ├── 05_risk_modeling/
│   ├── 06_litter_dataset_exploration/
│   └── 07_model_evaluation/
├── src/
│   ├── data_acquisition/              # Copernicus, CDS, WDPA, OSM download helpers
│   ├── preprocessing/                 # Cleaning, CRS, subsetting
│   ├── geospatial/                    # Segmentation, spatial joins, normals
│   ├── oceanography/                  # Current/wind indicators, OpenDrift wrappers
│   ├── prediction/                    # Normalization, scoring, categories, sensitivity
│   ├── computer_vision/               # Conversion, tiling, training, inference
│   ├── analytics/                     # Litter statistics, reports
│   └── utils/                         # Config, logging, I/O
├── models/
│   ├── pretrained/                    # Downloaded base weights
│   ├── trained/                       # Fine-tuned best weights
│   └── checkpoints/                   # Intermediate checkpoints
├── backend/
│   ├── api/                           # FastAPI routers
│   ├── services/                      # Risk, inference, report services
│   └── schemas/                       # Pydantic models
├── dashboard/                         # React app (structure refined at scaffold time)
│   ├── pages/                         # Overview, Inspection, Statistics, Report
│   ├── components/                    # Cards, legends, compare slider, charts
│   ├── maps/                          # Leaflet layers and styles
│   └── assets/                        # Logos, icons, palette
├── outputs/
│   ├── predictions/
│   ├── segmentation/
│   ├── visualizations/
│   └── reports/
├── tests/
│   ├── geospatial/
│   ├── prediction/
│   └── computer_vision/
└── docs/
    ├── architecture/
    ├── datasets/                      # Data cards, licences, citations
    └── methodology/                   # Weights rationale, assumptions
```

> **Note:** Git does not track empty directories. When the repository is put under version control, the team will need to either add content or agree on a convention (e.g., keep-files) — none have been created at this stage, by design.

---

## 15. Development Roadmap

### 15.1 Milestones

| # | Milestone | Key tasks | Deliverable | Depends on | Scope |
|---|---|---|---|---|---|
| **M0** | Setup | Repo, environment, data cards, licence checks | Working environment, `docs/datasets/` | — | MVP |
| **M1** | Coastal data preparation | Inspect & clean coastline + beach shapefiles, reproject, orient, split into 100 m segments | `coastline_segments` v0 | M0 | **MVP — critical path** |
| **M2** | Enrichment | Beach type with provenance, WDPA, governorates | `coastline_segments` v1 | M1, WDPA download | **MVP** |
| **M3** | Environmental data | Subset & download currents (CMEMS) and winds (ERA5); compute onshore indicators | `environmental_indicators` | M1 (normals), accounts approved | **MVP** |
| **M4** | Risk model | Normalization, weights, categories, sensitivity check | `risk_maps` v1 + methodology note | M2, M3 | **MVP** |
| **M5** | CV model | Inspect annotations, convert, group split, baseline inference with pretrained model, fine-tune | Trained weights + metrics | M0 (dataset download) — **parallel to M1–M4** | **MVP** |
| **M6** | Backend | FastAPI endpoints for segments, samples, inspections | Running API | M4 (data), M5 (weights) — can start with mock data | **MVP** |
| **M7** | Dashboard | Pages 1–3, then 4; design system | Running UI | M6 (can start on mock JSON) | **MVP** |
| **M8** | Integration & demo | End-to-end flow, demo samples, rehearsal, slides | Jury demo | M4–M7 | **MVP** |
| **M9** | Particle tracking | OpenDrift experiment, stranding density layer | Optional layer | M3 | Optional |
| **M10** | PostGIS & reports export | DB migration, PDF export | Optional | M6 | Optional |

### 15.2 Dependency graph and parallel tracks

```mermaid
flowchart LR
    M0["M0 Setup"] --> M1["M1 Coastline prep"]
    M1 --> M2["M2 Enrichment"]
    M1 --> M3["M3 Currents and wind"]
    M2 --> M4["M4 Risk model"]
    M3 --> M4
    M3 -.-> M9["M9 OpenDrift<br/>optional"]
    M0 --> M5["M5 CV model"]
    M4 --> M6["M6 Backend"]
    M5 --> M6
    M6 --> M7["M7 Dashboard"]
    M7 --> M8["M8 Integration and demo"]
    M6 -.-> M10["M10 PostGIS / PDF<br/>optional"]

    classDef mvp fill:#0E9594,color:#fff,stroke:#0B2545
    classDef opt fill:#F2E8CF,color:#0B2545,stroke:#0B2545,stroke-dasharray: 4 3
    class M0,M1,M2,M3,M4,M5,M6,M7,M8 mvp
    class M9,M10 opt
```

**Suggested team tracks (parallel):**
- 🗺 **Geo track:** M1 → M2 → M4
- 🌊 **Ocean/climate track:** M3 (→ M9 if time)
- 🤖 **CV track:** M5
- 💻 **App track:** M6 → M7 using mock data first, then real outputs

**Critical risks to dependencies:** account approval delays (Copernicus/CDS/Kaggle), coastline orientation errors (break onshore calculations), unknown annotation format, GPU availability for fine-tuning (fallback: pretrained inference + short fine-tune on a subset, or cloud notebook GPU).

### 15.3 MVP vs. optional

| ✅ MVP (must work at the demo) | ➕ Optional (if time allows) |
|---|---|
| Enriched 100 m coastline with provenance | OpenDrift stranding simulation |
| Current + wind onshore indicators | Stokes drift / waves |
| Documented weighted risk score + 5 classes | AHP-based weights |
| Risk heatmap on interactive map with filters | PostGIS backend |
| Working segmentation inference on dataset images | Mask R-CNN baseline comparison |
| Inspection page with comparison + stats | PDF report export |
| Statistics page + simplified intelligence report | Sentinel-2 context imagery layer |
| Honest labelling of inspection modes | Supervised ML risk model |

---

## 16. Evaluation Methodology

### 16.1 Stage 1 — Risk model

| Aspect | Method |
|---|---|
| Data integrity | Segment length distribution, no gaps/overlaps, CRS checks, % `observed` / `inferred` / `unclassified` |
| Physical consistency | Onshore sign checks on known configurations (e.g. dominant wind regimes vs. exposed coasts); visual vector-field review |
| Robustness | Weight sensitivity analysis — Spearman rank correlation, top-10 % overlap, category change rate |
| Plausibility | Expert review of top-ranked segments; comparison of physical-only vs. full score |
| External validation (if data found) | Rank correlation between `risk_score` and observed beach litter densities from independent surveys; for any future ML model: spatially blocked CV, ROC-AUC/PR-AUC, Brier score, reliability diagram |

### 16.2 Stage 2 — Segmentation model

| Metric | Purpose |
|---|---|
| Precision, Recall, F1 (per class and macro) | Detection quality at the chosen confidence threshold |
| Mask mAP@0.5 and mAP@0.5:0.95 | Standard instance-segmentation quality |
| Box mAP | Comparison with detection-only baselines |
| Per-class confusion matrix | Identify confused materials (e.g. plastic vs. other) |
| Count error (MAE per image, per class) | Reliability of litter statistics |
| Coverage error (predicted vs. annotated mask area) | Reliability of coverage/area indicators |
| Inference latency (s/image) | Demo usability |

All metrics are computed on a **group-held-out test set** (no shared surveys/beaches with training, where metadata allows).

### 16.3 Dashboard

End-to-end demo script executed without errors; response times acceptable for the live demo; every displayed number traceable to a source and labelled *predicted / observed / simulated*.

---

## 17. Limitations and Assumptions

| # | Limitation / assumption | Consequence | Mitigation |
|---|---|---|---|
| L1 | Current and wind grids (km-scale) are much coarser than 100 m segments | Neighbouring segments share forcing; nearshore/surf-zone processes are not resolved | Interpret as regional exposure; document resolution; consider coastline morphology indicators |
| L2 | No labelled historical litter observations available yet | Score cannot be calibrated as a probability | Report as risk score / relative ranking only (§6.4) |
| L3 | Weights are expert-based | Subjectivity | Documented rationale, sensitivity analysis, configurable weights |
| L4 | Beach type transferred by nearest neighbour | Inferred types may be wrong | Provenance field + distance threshold + `unclassified` class |
| L5 | Beach type is a proxy for land-based litter input, not for marine accumulation | Mixes two litter pathways | Kept as an explicit, separately weighted indicator |
| L6 | Protected status ≠ higher accumulation | — | Used only in `priority_score` |
| L7 | Land-based sources (rivers, wadis, outfalls, ports), fishing activity, beach cleaning frequency and tourism seasonality are not (yet) modelled | Missing drivers | Listed as future indicators |
| L8 | UAV dataset may lack GPS/GSD metadata | No m² areas, no geographic litter maps | Pixel-based statistics with explicit units; demo-mode labelling |
| L9 | Domain shift: model trained on specific beaches, altitudes, lighting | Lower accuracy on new imagery | Report per-class metrics; future fine-tuning on new surveys |
| L10 | Demo inspections are simulated assignments | Not evidence of litter at that beach | Mandatory "SIMULATED" labelling |
| L11 | OpenDrift results (if any) lack stranding/resuspension validation | Uncertain hotspot locations | Presented as optional, exploratory layer |
| L12 | Data licences (WDPA non-commercial, YOLO AGPL, OSM ODbL) | Constraints on redistribution/commercial use | Licence notes in `docs/datasets/`; store derived data only where required |

---

## 18. Future Improvements

- **Supervised risk model** (RF / XGBoost / LightGBM) trained on accumulated georeferenced inspections, with calibrated probabilities.
- **Source modelling:** rivers/wadis (especially after rainfall events), urban outfalls, ports, fishing zones, shipping lanes; seasonal tourism intensity.
- **Higher-resolution forcing:** coastal/regional ocean models and wave/Stokes-drift products; operational forecast mode ("risk for the next 7 days").
- **Full Lagrangian pipeline** with beaching/resuspension parameterizations and backtracking from polluted beaches to likely sources.
- **Orthomosaic workflow:** flight planning guidance, photogrammetric orthomosaics, georeferenced detection maps and litter density rasters (GeoTIFF).
- **Model improvements:** foundation-model-assisted labelling (e.g. promptable segmentation models), active learning, larger and more diverse training sets, edge deployment on drones.
- **Citizen science & stakeholders:** mobile reporting app, municipality/NGO accounts, clean-up campaign tracking and before/after evaluation.
- **Satellite context:** Sentinel-2 derived beach extent, land-use, and large floating-debris accumulations offshore (research-grade).

---

## 19. Expected Hackathon Demonstration

**Planned demo storyline (≈ 5 minutes):**

1. **The problem (30 s):** Tunisian coastline, limited monitoring resources, reactive clean-ups.
2. **Coastal Risk Overview (90 s):** open the national map; show the risk heatmap with legend and data timestamp; filter *governorate = X, beach type = touristic*; click a Very High segment and show its attributes, including whether its beach type is *observed* or *inferred*; toggle protected areas to show priority vs. hazard.
3. **Beach Inspection (90 s):** send the beach to inspection; pick a **demonstration image clearly badged "Simulated inspection — image from TUN-MED-MAR-UAV-LITTER, not captured at this beach"**; run the model live; show original vs. segmented comparison and the detection table.
4. **Pollution Statistics (45 s):** category distribution, plastic share, coverage, density (with honest units).
5. **Beach Intelligence Report (45 s):** predicted risk vs. observed litter side by side, protection status, suggested intervention.
6. **Credibility (30 s):** model metrics on the held-out test set, weight sensitivity result, explicit limitations, and the roadmap towards calibrated prediction.

**Expected final deliverables:**
- Enriched, scored coastline GIS layer (GeoPackage + GeoJSON).
- Fine-tuned (or evaluated pretrained) litter segmentation model with per-class metrics.
- FastAPI backend + React dashboard running locally.
- Methodology, dataset and licence documentation in `docs/`.
- Pitch presentation and demo script.

---

## 📚 Acknowledgements & Attribution (to be completed)

Data providers to be credited once data is used: Copernicus Marine Service, ECMWF / Copernicus Climate Change Service (ERA5), UNEP-WCMC & IUCN (WDPA / Protected Planet), © OpenStreetMap contributors, the authors of TUN-MED-MAR-UAV-LITTER, the authors of the Tunisian beach classification dataset, the OpenDrift developers, and the European Space Agency / Copernicus (Sentinel-2). Exact citations and DOIs will be recorded in `docs/datasets/`.

<div align="center">

**CoastPulse** — *From coastal intelligence to proactive pollution prevention.* 🌊

</div>
