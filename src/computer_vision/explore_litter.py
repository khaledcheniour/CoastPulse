"""P1 - Data exploration of TUN-MED-MAR-UAV-LITTER (Roboflow YOLOv11-seg export).

Writes figures, galleries and a statistics file for the report:

    python -m src.computer_vision.explore_litter \
        --data "data/raw/Tunisian-Mediterranean-Coastal-Marine-Litter-Trash-Dataset-Drone-Based-Real-World-Images.v1i.yolov11" \
        --out reports/p1_data_exploration

On Kaggle, pass the dataset folder under /kaggle/input as --data.

What it measures
1. Split sizes, objects and class distribution (imbalance ratio).
2. Image sources (DJI photo tiles, video frame patches, numbered images).
3. Objects per image, object size per class (COCO small / medium / large), co-occurrence.
4. Annotation quality: degenerate polygons, out-of-bounds points, duplicate polygons.
5. Duplicates and leakage: exact copies (and whether their labels agree), share of
   official valid/test images with a near-identical image in train.
6. Visual check of the masks: one gallery per class + duplicate pairs with differing labels.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.computer_vision.litter_data import (
    IMG_SIZE, SPLITS, class_names, draw_masks, exact_duplicates, fingerprints, leakage_groups,
    load_records, near_pairs, polygon_area, size_category,
)

LEAK_THRESHOLDS = (0, 5, 10, 20)   # dHash distance out of 256 bits


def savefig(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print("  wrote", path)


def same_labels(a: list, b: list, min_iou: float = 0.9) -> bool:
    """True when two annotations have the same classes and their rasterised masks overlap
    (IoU >= min_iou). Polygons of re-exported copies differ by point count / rounding only."""
    if sorted(c for c, _ in a) != sorted(c for c, _ in b):
        return False

    def raster(objs):
        z = np.zeros((160, 160), np.uint8)
        for _, p in objs:
            cv2.fillPoly(z, [np.round(p * 160).astype(np.int32)], 1)
        return z.astype(bool)

    ma, mb = raster(a), raster(b)
    return (ma & mb).sum() / max(1, (ma | mb).sum()) >= min_iou


def gallery(items, names, path: Path, cols: int = 4, title: str = "") -> None:
    """items: list of (BGR image, caption)."""
    if not items:
        return
    rows = (len(items) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4.2 * rows))
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for ax, (img, cap) in zip(np.atleast_1d(axes).ravel(), items):
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(cap, fontsize=8)
    if title:
        fig.suptitle(title)
    savefig(fig, path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="Roboflow export folder (contains data.yaml)")
    ap.add_argument("--out", default="reports/p1_data_exploration")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    root, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    names = class_names(root)
    rng = random.Random(args.seed)
    stats: dict = {"dataset": str(root), "classes": names}

    print("Loading labels...")
    recs = load_records(root)
    n = len(recs)

    # ---------------------------------------------------------------- 1. splits and classes
    rows = []
    for r in recs:
        for c, p in r.objects:
            area = polygon_area(p * IMG_SIZE)
            rows.append({"split": r.split, "image": r.stem, "cls": names[c], "points": len(p),
                         "area_px": area, "size": size_category(area),
                         "out_of_bounds": bool(((p < 0) | (p > 1)).any())})
    obj = pd.DataFrame(rows)
    per_split = obj.pivot_table(index="cls", columns="split", values="image", aggfunc="count").reindex(names)[list(SPLITS)]
    per_split["total"] = per_split.sum(axis=1)
    per_split["share_%"] = (100 * per_split["total"] / per_split["total"].sum()).round(1)
    print("\nObjects per class and split\n", per_split)
    totals = per_split["total"]
    stats["objects_per_class"] = per_split.astype(float).round(1).to_dict()
    stats["imbalance_ratio_max_over_min"] = round(float(totals.max() / totals.min()), 2)
    stats["images_per_split"] = dict(Counter(r.split for r in recs))
    stats["images_without_objects"] = sum(not r.objects for r in recs)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    per_split[list(SPLITS)].plot.bar(stacked=True, ax=ax, color=["#4C72B0", "#DD8452", "#55A868"])
    ax.set_ylabel("objects (polygons)")
    ax.set_title(f"Class distribution, official split (imbalance max/min = {stats['imbalance_ratio_max_over_min']})")
    for i, v in enumerate(totals):
        ax.text(i, v, f"{int(v)}", ha="center", va="bottom", fontsize=8)
    savefig(fig, out / "01_class_distribution_official.png")

    img_cls = pd.DataFrame([{"split": r.split, **{nm: int(nm in {names[c] for c in r.classes()}) for nm in names}}
                            for r in recs])
    stats["images_containing_class"] = img_cls[names].sum().to_dict()

    # ---------------------------------------------------------------- 2. sources
    fam = pd.crosstab(pd.Series([r.family for r in recs], name="source"), pd.Series([r.split for r in recs], name="split"))
    print("\nImage sources\n", fam)
    stats["image_sources"] = fam.to_dict()
    stats["distinct_source_names"] = len({r.source for r in recs})

    # ---------------------------------------------------------------- 3. objects per image, sizes, co-occurrence
    n_obj = pd.Series([len(r.objects) for r in recs])
    stats["objects_per_image"] = {"mean": round(float(n_obj.mean()), 2), "median": float(n_obj.median()),
                                  "max": int(n_obj.max())}
    size_tab = pd.crosstab(obj["cls"], obj["size"], normalize="index").reindex(names)[["small", "medium", "large"]]
    stats["size_category_share_per_class"] = size_tab.round(3).to_dict()
    print("\nObject size share per class (COCO: small < 32^2 px, medium < 96^2 px)\n", size_tab.round(3))

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
    axes[0].hist(n_obj, bins=range(0, int(n_obj.max()) + 2), color="#4C72B0")
    axes[0].set_xlabel("objects per image"); axes[0].set_ylabel("images"); axes[0].set_title("Objects per image")
    obj.assign(side=np.sqrt(obj["area_px"])).boxplot(column="side", by="cls", ax=axes[1], showfliers=False)
    axes[1].set_title("Object size per class (sqrt of mask area, px at 640)"); axes[1].set_xlabel("")
    axes[1].axhline(32, ls="--", c="r", lw=1); axes[1].axhline(96, ls="--", c="orange", lw=1)
    size_tab.plot.bar(stacked=True, ax=axes[2], color=["#C44E52", "#DD8452", "#55A868"])
    axes[2].set_title("COCO size category share"); axes[2].set_xlabel("")
    fig.suptitle("")
    savefig(fig, out / "02_objects_and_sizes.png")

    co = np.zeros((len(names), len(names)), int)
    for r in recs:
        cs = sorted({c for c in r.classes()})
        for a in cs:
            for b in cs:
                co[a, b] += 1
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(co, cmap="Blues")
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right"); ax.set_yticks(range(len(names)), names)
    for a in range(len(names)):
        for b in range(len(names)):
            ax.text(b, a, co[a, b], ha="center", va="center", fontsize=7,
                    color="white" if co[a, b] > co.max() / 2 else "black")
    ax.set_title("Images containing both classes (diagonal: images with the class)")
    fig.colorbar(im)
    savefig(fig, out / "03_class_cooccurrence.png")
    stats["cooccurrence"] = co.tolist()

    # ---------------------------------------------------------------- 4. annotation quality
    q = Counter()
    for r in recs:
        seen = set()
        for c, p in r.objects:
            if len(p) < 3:
                q["polygon with < 3 points"] += 1
            if polygon_area(p * IMG_SIZE) < 4:
                q["degenerate polygon (< 4 px^2)"] += 1
            if ((p < -1e-3) | (p > 1 + 1e-3)).any():
                q["points outside the image"] += 1
            key = (c, tuple(np.round(p, 4).ravel()))
            if key in seen:
                q["duplicate polygon in the same image"] += 1
            seen.add(key)
    stats["annotation_issues"] = dict(q)
    print("\nAnnotation issues:", dict(q) or "none")

    # ---------------------------------------------------------------- 5. duplicates and leakage
    print("\nHashing images (perceptual dHash, 256 bits)...")
    bits, thumbs = fingerprints(recs)
    pairs = near_pairs(bits, max(LEAK_THRESHOLDS))
    split = np.array([r.split for r in recs])
    dup = exact_duplicates(pairs, thumbs)
    conflict = [(int(i), int(j)) for i, j, _ in dup if not same_labels(recs[i].objects, recs[j].objects)]
    copies = Counter()
    for i, j, _ in dup:
        copies[(recs[i].split, recs[j].split)] += 1
    stats["exact_duplicate_pairs"] = int(len(dup))
    stats["exact_duplicate_pairs_with_different_labels"] = len(conflict)
    stats["exact_duplicate_pairs_by_split"] = {f"{a}-{b}": v for (a, b), v in copies.items()}
    print(f"  exact duplicate pairs: {len(dup)} ({len(conflict)} with different annotations)")

    leak = {}
    for t in LEAK_THRESHOLDS:
        p = pairs[pairs[:, 2] <= t]
        has = defaultdict(set)
        for i, j, _ in p:
            has[i].add(split[j]); has[j].add(split[i])
        leak[t] = {s: round(100 * float(np.mean([("train" in has[k]) for k in np.nonzero(split == s)[0]])), 1)
                   for s in ("valid", "test")}
    stats["official_split_leakage_pct_with_near_duplicate_in_train"] = leak
    print("  % of official valid/test images with a near-duplicate in train:", leak)

    fig, ax = plt.subplots(figsize=(7.5, 4))
    xs = np.arange(len(LEAK_THRESHOLDS))
    ax.bar(xs - 0.2, [leak[t]["valid"] for t in LEAK_THRESHOLDS], 0.4, label="valid")
    ax.bar(xs + 0.2, [leak[t]["test"] for t in LEAK_THRESHOLDS], 0.4, label="test")
    ax.set_xticks(xs, [f"<= {t}/256 bits" for t in LEAK_THRESHOLDS])
    ax.set_ylabel("% of images"); ax.set_ylim(0, 100); ax.legend()
    ax.set_title("Official split: images with a near-identical image in TRAIN")
    savefig(fig, out / "04_official_split_leakage.png")

    groups = leakage_groups(recs, pairs, max_dist=10)
    gsize = np.bincount(np.unique(groups, return_inverse=True)[1])
    stats["leakage_groups_dist10"] = {"groups": int(len(gsize)), "largest": int(gsize.max()),
                                      "singletons": int((gsize == 1).sum())}
    print("  leakage-safe groups (dist <= 10 + same DJI photo):", stats["leakage_groups_dist10"])

    # ---------------------------------------------------------------- 6. galleries (visual mask check)
    print("\nGalleries...")
    for c, nm in enumerate(names):
        cand = [r for r in recs if c in r.classes()]
        items = []
        for r in rng.sample(cand, min(8, len(cand))):
            img = cv2.imread(str(r.image))
            items.append((draw_masks(img, r.objects, names), f"{r.split} | {r.source[:38]}"))
        gallery(items, names, out / f"05_masks_{c}_{nm}.jpg", title=f"Mask check - images containing {nm}")

    items = []
    for i, j in rng.sample(conflict, min(4, len(conflict))):
        for k in (i, j):
            r = recs[k]
            img = cv2.imread(str(r.image))
            items.append((draw_masks(img, r.objects, names), f"{r.split} | {len(r.objects)} obj | {r.stem[-12:]}"))
    gallery(items, names, out / "06_duplicate_images_with_different_labels.jpg", cols=4,
            title="Same picture exported twice with conflicting classes (pairs side by side)")

    small = obj.nsmallest(8, "area_px")
    items = []
    for _, row in small.iterrows():
        r = next(x for x in recs if x.stem == row["image"])
        img = cv2.imread(str(r.image))
        items.append((draw_masks(img, r.objects, names), f"{row['cls']} {row['area_px']:.0f} px^2"))
    gallery(items, names, out / "07_smallest_objects.jpg", title="Smallest annotated objects")

    (out / "stats.json").write_text(json.dumps(stats, indent=2, default=str))
    per_split.to_csv(out / "class_distribution_official.csv")
    print("\nDone. Statistics:", out / "stats.json")


if __name__ == "__main__":
    main()
