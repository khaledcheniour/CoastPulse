"""P1 - Preprocessing of TUN-MED-MAR-UAV-LITTER: clean, de-duplicate, leakage-free split, balance.

    python -m src.computer_vision.prepare_litter \
        --data "data/raw/Tunisian-Mediterranean-Coastal-Marine-Litter-Trash-Dataset-Drone-Based-Real-World-Images.v1i.yolov11" \
        --out data/processed/tunmed_litter_balanced \
        --report reports/p1_preprocessing

Why each step (see the exploration report for the measurements):

1. Clean labels      clip points to the image, drop polygons with < 3 points or < 4 px^2,
                     drop repeated polygons.
2. Remove copies     the export holds ~3 augmented copies of most tiles (small rotation with
                     black corners, salt-and-pepper noise, exposure), spread over train/valid/test.
                     Per source tile we keep ONE copy, the cleanest (fewest black-border and
                     noise pixels). Copies with different objects are kept as separate images.
                     Exact pixel duplicates under other names are removed as well.
3. Leakage groups    copies of a tile, tiles of the same DJI photo, patches of video frames in
                     the same block of ``--frame-block`` frames, and any near-identical images
                     (perceptual-hash distance <= ``--hash-dist``) form one group. A group goes
                     entirely to one split -> the test set is made of never-seen scenes.
4. Stratified split  groups are assigned to train/valid/test (default 70/15/15) so that every
                     class keeps the same proportions in every split.
5. Balance (train)   mandatory balancing by targeted oversampling: repeatedly add a copy of the
                     train image with the highest share of the currently rarest class (so the
                     dominant Plastic class, present in most images, is copied as little as
                     possible) until max/min class count <= ``--target-ratio``. Each copy gets a
                     distinct flip / 90-degree rotation + mild colour jitter (valid for nadir drone
                     views), at most ``--max-copies`` per image. valid and test are never augmented.
6. Export            YOLO-seg dataset + data.yaml, COCO ground truth of the test set (for mask
                     mAP / mIoU), manifest.csv (one row per original image: decision and split),
                     statistics before/after and figures.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from tqdm.auto import tqdm

from src.computer_vision.litter_data import (
    GEOMETRIC, IMG_SIZE, UnionFind, class_names, color_jitter, draw_masks, exact_duplicates,
    fingerprints, label_text, load_records, near_pairs, polygon_area,
)

SPLITS = ("train", "valid", "test")


# ------------------------------------------------------------------ 1. cleaning
def clean_objects(objects: list, stats: Counter) -> list:
    out, seen = [], set()
    for c, p in objects:
        if ((p < 0) | (p > 1)).any():
            stats["points clipped to the image"] += 1
            p = np.clip(p, 0, 1)
        if len(p) < 3:
            stats["polygon < 3 points removed"] += 1
            continue
        if polygon_area(p * IMG_SIZE) < 4:
            stats["degenerate polygon (< 4 px^2) removed"] += 1
            continue
        key = (c, tuple(np.round(p, 4).ravel()))
        if key in seen:
            stats["repeated polygon removed"] += 1
            continue
        seen.add(key)
        out.append((c, p))
    return out


# ------------------------------------------------------------------ 2. copies
def artefact_score(path: Path) -> float:
    """Share of rotation-border (near-black) pixels + salt-and-pepper pixels: lower = cleaner."""
    img = cv2.imread(str(path))
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    border = float((img.max(2) < 10).mean())
    noise = float((cv2.absdiff(g, cv2.medianBlur(g, 3)) > 60).mean())
    return border + 5 * noise


def choose_copies(recs, dup_pairs, workers_scores):
    """Return (kept index list, reason per dropped index)."""
    reason = {}
    by_name = defaultdict(list)
    for k, r in enumerate(recs):
        if r.objects:
            by_name[r.source].append(k)
        else:
            reason[k] = "no object left after cleaning"
    for name, idx in by_name.items():
        # Copies of one tile carry the same objects; same name with different objects = different picture.
        by_content = defaultdict(list)
        for k in idx:
            by_content[tuple(sorted(Counter(recs[k].classes()).items()))].append(k)
        for members in by_content.values():
            best = min(members, key=lambda k: (workers_scores[k], -len(recs[k].objects), k))
            for k in members:
                if k != best:
                    reason[k] = "augmented copy of a kept tile"
    # exact pixel duplicates under different names
    uf = UnionFind(len(recs))
    for i, j, _ in dup_pairs:
        uf.union(int(i), int(j))
    clusters = defaultdict(list)
    for k in range(len(recs)):
        if k not in reason:
            clusters[uf.find(k)].append(k)
    for members in clusters.values():
        if len(members) > 1:
            best = min(members, key=lambda k: (workers_scores[k], -len(recs[k].objects), k))
            for k in members:
                if k != best:
                    reason[k] = "exact duplicate of a kept image"
    kept = [k for k in range(len(recs)) if k not in reason]
    return kept, reason


# ------------------------------------------------------------------ 3. groups
def build_groups(recs, pairs, hash_dist: int, frame_block: int) -> np.ndarray:
    uf = UnionFind(len(recs))
    first = {}
    for k, r in enumerate(recs):
        keys = [("name", r.source)]
        if r.photo:
            keys.append(("photo", r.photo))
        m = re.match(r"frame_(\d+)_patch_", r.source)
        if m:
            keys.append(("frames", int(m[1]) // frame_block))
        for key in keys:
            uf.union(k, first.setdefault(key, k))
    for i, j, d in pairs:
        if d <= hash_dist:
            uf.union(int(i), int(j))
    return uf.labels()


# ------------------------------------------------------------------ 4. stratified group split
def stratified_group_split(vectors: dict, ratios: dict, seed: int) -> dict:
    """vectors: group -> [n_images, n_obj_class0, ...]. Greedy start + local search that
    minimises the squared gap between each split's share and its target ratio, per dimension."""
    keys = sorted(vectors, key=lambda g: (-vectors[g].sum(), g))
    rng = np.random.default_rng(seed)
    total = sum(vectors.values())
    total = np.where(total == 0, 1, total)
    target = {s: ratios[s] * total for s in SPLITS}
    cur = {s: np.zeros_like(total, dtype=float) for s in SPLITS}
    assign = {}
    for g in keys:  # biggest groups first, into the split that needs them most
        s = max(SPLITS, key=lambda s: (((target[s] - cur[s]) / total) * (vectors[g] / total)).sum() + rng.uniform(0, 1e-9))
        assign[g] = s
        cur[s] += vectors[g]

    def cost(s, m):
        return float((((m / total) - ratios[s]) ** 2).sum())

    for _ in range(200):
        moved = 0
        for g in rng.permutation(keys):
            a = assign[g]
            for s in SPLITS:
                if s == a:
                    continue
                gain = cost(a, cur[a]) + cost(s, cur[s]) - cost(a, cur[a] - vectors[g]) - cost(s, cur[s] + vectors[g])
                if gain > 1e-12:
                    cur[a] -= vectors[g]
                    cur[s] += vectors[g]
                    assign[g] = a = s
                    moved += 1
        if not moved:
            break
    return assign


# ------------------------------------------------------------------ 5. balancing
def balance_plan(class_lists: dict, K: int, target_ratio: float, max_copies: int,
                 rng: np.random.Generator) -> tuple[dict, np.ndarray]:
    """Greedy oversampling. class_lists: image -> list of class ids of its objects.
    Returns (extra copies per image, final object count per class)."""
    vec = {k: np.bincount(v, minlength=K) for k, v in class_lists.items()}
    counts = sum(vec.values()).astype(float)
    copies = dict.fromkeys(vec, 0)
    order = list(vec)
    rng.shuffle(order)  # random tie-breaking, reproducible with the seed
    exhausted = set()
    while counts.max() / counts.min() > target_ratio:
        # only classes still below max / target_ratio are lifted (never the dominant one)
        open_classes = [c for c in np.argsort(counts)
                        if c not in exhausted and counts[c] * target_ratio < counts.max()]
        if not open_classes:
            break
        c = open_classes[0]
        best, best_share = None, 0.0
        for k in order:
            if copies[k] < max_copies and vec[k][c]:
                share = vec[k][c] / vec[k].sum()
                if share > best_share:
                    best, best_share = k, share
        if best is None:
            exhausted.add(c)
            continue
        copies[best] += 1
        counts += vec[best]
    return copies, counts


# ------------------------------------------------------------------ export helpers
def link_or_copy(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)  # hard link: no extra disk space
    except OSError:
        shutil.copy2(src, dst)


def coco_ground_truth(items, names) -> dict:
    """items: list of (file_name, objects). Polygons in absolute pixels, category ids 1..K."""
    images, anns = [], []
    for img_id, (fname, objects) in enumerate(items, 1):
        images.append({"id": img_id, "file_name": fname, "width": IMG_SIZE, "height": IMG_SIZE})
        for c, p in objects:
            q = p * IMG_SIZE
            x0, y0 = q.min(0)
            x1, y1 = q.max(0)
            anns.append({"id": len(anns) + 1, "image_id": img_id, "category_id": c + 1,
                         "segmentation": [np.round(q.ravel(), 2).tolist()],
                         "area": round(polygon_area(q), 2),
                         "bbox": [round(float(x0), 2), round(float(y0), 2),
                                  round(float(x1 - x0), 2), round(float(y1 - y0), 2)],
                         "iscrowd": 0})
    return {"images": images, "annotations": anns,
            "categories": [{"id": i + 1, "name": n, "supercategory": "litter"} for i, n in enumerate(names)]}


def class_table(rows: dict, names: list[str]) -> pd.DataFrame:
    return pd.DataFrame({k: [int(v[i]) for i in range(len(names))] for k, v in rows.items()}, index=names)


# ------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="Roboflow export folder (contains data.yaml)")
    ap.add_argument("--out", default="data/processed/tunmed_litter_balanced")
    ap.add_argument("--report", default="reports/p1_preprocessing")
    ap.add_argument("--ratios", type=float, nargs=3, default=(0.70, 0.15, 0.15), metavar=("TRAIN", "VALID", "TEST"))
    ap.add_argument("--hash-dist", type=int, default=10, help="near-duplicate threshold (dHash bits out of 256)")
    ap.add_argument("--frame-block", type=int, default=50, help="video frames grouped in blocks of N frames")
    ap.add_argument("--target-ratio", type=float, default=3.0,
                    help="balancing stops when max/min class object count <= this value")
    ap.add_argument("--max-copies", type=int, default=5, choices=range(0, 7),
                    help="max augmented copies per train image (6 distinct geometric transforms exist)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    root, out, rep = Path(args.data), Path(args.out), Path(args.report)
    ratios = dict(zip(SPLITS, args.ratios))
    assert abs(sum(ratios.values()) - 1) < 1e-6, "ratios must sum to 1"
    names = class_names(root)
    K = len(names)
    rng = np.random.default_rng(args.seed)
    rep.mkdir(parents=True, exist_ok=True)
    stats: dict = {"args": {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(args).items()}}

    # --- load + clean
    print("1/6 loading and cleaning labels")
    recs = load_records(root)
    raw_counts = np.bincount([c for r in recs for c in r.classes()], minlength=K)
    qc = Counter()
    for r in recs:
        r.objects = clean_objects(r.objects, qc)
    stats["cleaning"] = dict(qc)
    print("   ", dict(qc) or "nothing to clean")

    # --- copies / duplicates
    print("2/6 fingerprints, copies and duplicates")
    bits, thumbs = fingerprints(recs)
    pairs = near_pairs(bits, args.hash_dist)
    dup = exact_duplicates(pairs, thumbs)
    scores = [artefact_score(r.image) for r in tqdm(recs, desc="    artefact score", leave=False)]
    kept, reason = choose_copies(recs, dup, scores)
    stats["removed"] = dict(Counter(reason.values()))
    print(f"    kept {len(kept)} / {len(recs)} images; removed: {stats['removed']}")

    # --- groups + split
    print("3/6 leakage-safe groups")
    group = build_groups(recs, pairs, args.hash_dist, args.frame_block)
    vec = defaultdict(lambda: np.zeros(K + 1))
    for k in kept:
        vec[group[k]] += np.concatenate([[1], np.bincount(recs[k].classes(), minlength=K)])
    sizes = np.array([v[0] for v in vec.values()])
    stats["groups"] = {"n": len(vec), "largest_images": int(sizes.max()),
                       "largest_share_pct": round(float(100 * sizes.max() / len(kept)), 2)}
    print("   ", stats["groups"])

    print("4/6 stratified group split", ratios)
    assign = stratified_group_split(dict(vec), ratios, args.seed)
    split_of = {k: assign[group[k]] for k in kept}

    # leakage audit on the kept images
    kept_set = set(kept)
    audit = Counter({f"hash<= {args.hash_dist} across splits": 0})
    for i, j, d in pairs:
        if i in kept_set and j in kept_set and split_of[i] != split_of[j]:
            audit[f"hash<= {args.hash_dist} across splits"] += 1
    src_splits = defaultdict(set)
    for k in kept:
        src_splits[recs[k].source].add(split_of[k])
    audit["tile names in several splits"] = sum(len(v) > 1 for v in src_splits.values())
    stats["leakage_audit"] = dict(audit)
    print("    leakage audit (must be 0):", dict(audit))
    assert all(v == 0 for v in audit.values()), "leakage between splits"

    # --- balancing plan (train only)
    print("5/6 balancing the train split")
    train = [k for k in kept if split_of[k] == "train"]
    plan, _ = balance_plan({k: recs[k].classes() for k in train}, K, args.target_ratio, args.max_copies, rng)
    stats["balancing"] = {"method": "greedy oversampling of the rarest class + distinct geometric "
                                    "transform and colour jitter per copy",
                          "target_ratio": args.target_ratio, "max_copies_per_image": args.max_copies,
                          "images_copied": int(sum(v > 0 for v in plan.values())),
                          "copies_added": int(sum(plan.values()))}
    print("   ", stats["balancing"])

    # --- export
    print("6/6 writing", out)
    if out.exists():
        shutil.rmtree(out)
    for s in SPLITS:
        (out / s / "images").mkdir(parents=True)
        (out / s / "labels").mkdir(parents=True)
    counts = {s: np.zeros(K, int) for s in SPLITS}
    images = Counter()
    coco_items, aug_examples, manifest = [], [], []
    geo_names = list(GEOMETRIC)
    for k in tqdm(kept, desc="    export"):
        r, s = recs[k], split_of[k]
        name = f"{r.split}_{r.stem}"
        link_or_copy(r.image, out / s / "images" / f"{name}.jpg")
        (out / s / "labels" / f"{name}.txt").write_text(label_text(r.objects))
        counts[s] += np.bincount(r.classes(), minlength=K)
        images[s] += 1
        if s == "test":
            coco_items.append((f"{name}.jpg", r.objects))
        if s == "train" and plan[k]:
            img = cv2.imread(str(r.image))
            for j, g in enumerate(rng.choice(geo_names, size=plan[k], replace=False)):
                f_img, f_pts = GEOMETRIC[g]
                aug = color_jitter(np.ascontiguousarray(f_img(img)), rng)
                objs = [(c, np.clip(f_pts(p), 0, 1)) for c, p in r.objects]
                a_name = f"bal{j}_{g}_{name}"
                cv2.imwrite(str(out / "train" / "images" / f"{a_name}.jpg"), aug, [cv2.IMWRITE_JPEG_QUALITY, 95])
                (out / "train" / "labels" / f"{a_name}.txt").write_text(label_text(objs))
                counts["train"] += np.bincount(r.classes(), minlength=K)
                images["train"] += 1
                if len(aug_examples) < 8 and j == 0:
                    aug_examples.append((draw_masks(img, r.objects, names), f"original {r.stem[:28]}"))
                    aug_examples.append((draw_masks(aug, objs, names), f"balancing copy: {g} + colour"))
    for k in range(len(recs)):
        r = recs[k]
        manifest.append({"official_split": r.split, "file": r.image.name, "source_tile": r.source,
                         "group": int(group[k]), "artefact_score": round(scores[k], 4),
                         "n_objects": len(r.objects), "decision": reason.get(k, "kept"),
                         "new_split": split_of.get(k, ""), "balancing_copies": plan.get(k, 0)})
    pd.DataFrame(manifest).to_csv(out / "manifest.csv", index=False)

    cfg = {"path": str(out.resolve()), "train": "train/images", "val": "valid/images", "test": "test/images",
           "nc": K, "names": names}
    (out / "data.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (out / "test_coco_gt.json").write_text(json.dumps(coco_ground_truth(coco_items, names)))

    # --- statistics and figures
    kept_counts = {s: np.bincount([c for k in kept if split_of[k] == s for c in recs[k].classes()], minlength=K)
                   for s in SPLITS}
    tab = class_table({"raw export (all splits)": raw_counts,
                       "after cleaning + de-dup": sum(kept_counts.values()),
                       "train before balancing": kept_counts["train"],
                       "train after balancing": counts["train"],
                       "valid": counts["valid"], "test": counts["test"]}, names)
    ratio = lambda v: round(float(v.max() / max(v.min(), 1)), 2)
    stats["class_counts"] = tab.to_dict()
    stats["imbalance_ratio"] = {c: ratio(tab[c].values) for c in tab.columns}
    stats["images"] = {"raw": len(recs), "kept": len(kept), **{f"{s}_final": images[s] for s in SPLITS},
                       "train_before_balancing": len(train)}
    stats["class_share_per_split_pct"] = {s: np.round(100 * counts[s] / counts[s].sum(), 1).tolist() for s in SPLITS}
    (rep / "preprocessing_stats.json").write_text(json.dumps(stats, indent=2, default=str))
    tab.to_csv(rep / "class_counts_before_after.csv")
    print("\n", tab, "\n\nimbalance (max/min):", stats["imbalance_ratio"])
    print("images:", stats["images"])

    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    tab[["train before balancing", "train after balancing"]].plot.bar(ax=axes[0], color=["#8C8C8C", "#4C72B0"])
    axes[0].set_title("Train objects per class: before / after balancing\n"
                      f"imbalance max/min {stats['imbalance_ratio']['train before balancing']} -> "
                      f"{stats['imbalance_ratio']['train after balancing']}")
    share = pd.DataFrame({s: 100 * kept_counts[s] / kept_counts[s].sum() for s in SPLITS}, index=names)
    share.plot.bar(ax=axes[1], color=["#4C72B0", "#DD8452", "#55A868"])
    axes[1].set_title("Class share per split before balancing (%): stratified split")
    for ax in axes:
        ax.tick_params(axis="x", rotation=0)
    fig.tight_layout(); fig.savefig(rep / "01_balancing_before_after.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    pd.Series(stats["removed"] | {"kept": len(kept)}).plot.barh(ax=ax, color="#4C72B0")
    ax.set_title(f"Images of the raw export ({len(recs)}): decisions"); ax.set_xlabel("images")
    fig.tight_layout(); fig.savefig(rep / "02_deduplication.png", dpi=130); plt.close(fig)

    if aug_examples:
        cols = 4
        fig, axs = plt.subplots(2, cols, figsize=(16, 8.4))
        for ax, (img, cap) in zip(axs.ravel(), aug_examples):
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); ax.set_title(cap, fontsize=8)
        for ax in axs.ravel():
            ax.axis("off")
        fig.suptitle("Visual check: balancing copies keep the masks aligned")
        fig.tight_layout(); fig.savefig(rep / "03_balancing_examples.jpg", dpi=110); plt.close(fig)

    print("\nDataset ready:", out / "data.yaml")
    print("Test ground truth (COCO):", out / "test_coco_gt.json")


if __name__ == "__main__":
    main()
