"""Check the Roboflow-trained RF-DETR segmentation model (ronoflow_RF-DETR.pt).

The checkpoint holds only weights + training args (no metrics), so metrics are recomputed here.

    # 1) metrics on images the model has NEVER seen (+ the same metrics on the leaked part, for contrast)
    python models/roboflow/test_rfdetr.py eval
    # 2) run it on your own pictures (big pictures are cut into 640 px tiles and re-assembled)
    python models/roboflow/test_rfdetr.py predict models/pretrained/test2.jpg models/trained/22.png

Why a special "unseen" subset?  Roboflow trained this model on the OFFICIAL train/valid split of
TUN-MED-MAR-UAV-LITTER, but most official test images have a copy in train (same picture re-exported,
rotated/flipped augmented copies, other tiles of the same DJI photo). Scoring on those measures memory,
not generalisation. ``eval`` keeps only test images with
  * no train/valid image within ``--max-dist`` bits of dHash, under any of the 8 rotations/flips,
  * no train/valid image matching its centre crop after a small rotation (+-25 deg, ``--rot-dist``):
    Roboflow's rotation augmentation produced tilted copies with black corners, and
  * not a tile of a DJI photo that has tiles in train/valid.
Result: 1440 official test images -> ~95 truly new ones.
Names are NOT used: "0.jpg", "110.jpg"... are reused by unrelated pictures.

Model facts (read from the checkpoint): RFDETRSegSmall, DINOv2-S backbone, 384 px input, 100 queries,
predicted class_id = dataset class + 1 (id 0 is Roboflow's super-category).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from src.computer_vision.litter_data import (HASH_SIZE, class_names, draw_masks, fingerprints,  # noqa: E402
                                             load_records)

RAW = ROOT / "data/raw/Tunisian-Mediterranean-Coastal-Marine-Litter-Trash-Dataset-Drone-Based-Real-World-Images.v1i.yolov11"
WEIGHTS = HERE / "ronoflow_RF-DETR.pt"
REPORT = ROOT / "reports/p2_rfdetr_eval"
RUNS = HERE / "runs"
DIHEDRAL = [lambda g: g, lambda g: g[:, ::-1], lambda g: g[::-1], lambda g: np.rot90(g, 1),
            lambda g: np.rot90(g, 2), lambda g: np.rot90(g, 3), lambda g: g.T, lambda g: np.rot90(g.T, 2)]


def imread(path) -> np.ndarray | None:
    """cv2.imread that also works with accents / unicode in Windows paths."""
    data = np.fromfile(str(path), np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def imwrite(path, img) -> None:
    cv2.imencode(Path(path).suffix or ".jpg", img)[1].tofile(str(path))


def load_model(weights: Path):
    from rfdetr import RFDETRSegSmall
    return RFDETRSegSmall(pretrain_weights=str(weights.resolve()))


def predict(model, rgb: np.ndarray, threshold: float):
    """sv.Detections with class_id mapped back to dataset classes (0..6); super-category dropped."""
    from PIL import Image
    det = model.predict(Image.fromarray(rgb), threshold=threshold)
    det = det[det.class_id > 0]
    det.class_id = det.class_id - 1
    return det


# ------------------------------------------------------------------ unseen subset
def dhash(gray: np.ndarray) -> np.ndarray:
    d = cv2.resize(np.ascontiguousarray(gray), (HASH_SIZE + 1, HASH_SIZE), interpolation=cv2.INTER_AREA).astype(np.int16)
    return (d[:, 1:] > d[:, :-1]).ravel()


def crop_hash(gray: np.ndarray) -> np.ndarray:
    """dHash of the central half of the picture: unaffected by the black corners of a rotated copy."""
    h, w = gray.shape
    return dhash(gray[h // 4:3 * h // 4, w // 4:3 * w // 4])


def rotated_variants(gray: np.ndarray, max_angle: int = 25) -> np.ndarray:
    """Centre-crop hashes of the picture under every flip / 90-degree turn x every angle in +-max_angle."""
    h, w = gray.shape
    out = []
    for op in DIHEDRAL:
        g = np.ascontiguousarray(op(gray))
        for a in range(-max_angle, max_angle + 1):
            out.append(crop_hash(cv2.warpAffine(g, cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0), (w, h))))
    return np.array(out, np.float32) * 2 - 1


def split_unseen(recs, max_dist: int, rot_dist: int):
    """Official-test records never seen in train/valid, and the leaked rest.

    A test image counts as SEEN if any train/valid image
      1. is within ``max_dist`` dHash bits of it under a flip / 90-degree rotation, or
      2. matches its centre crop within ``rot_dist`` bits after a small rotation (Roboflow's
         +-15 degree rotation augmentation: 386 of the images passing rule 1 were such copies), or
      3. is a tile of the same DJI photo."""
    from concurrent.futures import ThreadPoolExecutor
    bits, _ = fingerprints(recs)
    seen = np.array([r.split != "test" for r in recs])
    ref = bits[seen].astype(np.float32) * 2 - 1
    photos = {r.photo for r, s in zip(recs, seen) if s and r.photo}
    test = np.where(~seen)[0]
    gray = lambda i: cv2.imread(str(recs[i].image), cv2.IMREAD_GRAYSCALE)
    cand = []
    for i in test:
        q = np.array([dhash(op(gray(i))) for op in DIHEDRAL], np.float32) * 2 - 1
        if ((bits.shape[1] - q @ ref.T) / 2).min() > max_dist and recs[i].photo not in photos:
            cand.append(i)
    print(f"  rule 1+3 (flips / 90 deg / DJI photo): {len(cand)} test images left, checking small rotations ...")
    with ThreadPoolExecutor(12) as ex:
        crop_ref = np.array(list(ex.map(lambda i: crop_hash(gray(i)), np.where(seen)[0])), np.float32) * 2 - 1
    n_bits = crop_ref.shape[1]
    unseen = [i for i in cand if ((n_bits - rotated_variants(gray(i)) @ crop_ref.T) / 2).min() >= rot_dist]
    leaked = [i for i in test if i not in set(unseen)]
    return unseen, leaked


# ------------------------------------------------------------------ COCO helpers
def coco_gt(recs, idx, names):
    from pycocotools import mask as mu
    images, anns = [], []
    for img_id, i in enumerate(idx):
        r = recs[i]
        h, w = cv2.imread(str(r.image)).shape[:2]
        images.append({"id": img_id, "file_name": r.image.name, "width": w, "height": h})
        for c, p in r.objects:
            poly = (p * [w, h]).ravel().tolist()
            if len(poly) < 6:
                continue
            rle = mu.merge(mu.frPyObjects([poly], h, w))
            anns.append({"id": len(anns) + 1, "image_id": img_id, "category_id": int(c), "iscrowd": 0,
                         "segmentation": [poly], "area": float(mu.area(rle)), "bbox": mu.toBbox(rle).tolist()})
    return {"images": images, "annotations": anns,
            "categories": [{"id": k, "name": n} for k, n in enumerate(names)]}


def to_coco_dets(det, img_id):
    from pycocotools import mask as mu
    out = []
    for k in range(len(det)):
        rle = mu.encode(np.asfortranarray(det.mask[k].astype(np.uint8)))
        rle["counts"] = rle["counts"].decode()
        x1, y1, x2, y2 = det.xyxy[k].tolist()
        out.append({"image_id": img_id, "category_id": int(det.class_id[k]), "score": float(det.confidence[k]),
                    "segmentation": rle, "bbox": [x1, y1, x2 - x1, y2 - y1]})
    return out


def coco_scores(gt: dict, dets: list, names, iou_type="segm"):
    """mAP50-95, mAP50, and per-class AP50-95 / AP50 (pycocotools)."""
    import contextlib
    import copy
    import io
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    if not dets:
        return {"mAP50-95": 0.0, "mAP50": 0.0, "per_class": {}}
    with contextlib.redirect_stdout(io.StringIO()):
        G = COCO()
        G.dataset = copy.deepcopy(gt)  # COCOeval rewrites polygons to RLE in place
        G.createIndex()
        D = G.loadRes(copy.deepcopy(dets))
        E = COCOeval(G, D, iou_type)
        E.params.maxDets = [1, 10, 100]  # the model has 100 queries; COCO summary needs 100
        E.evaluate()
        E.accumulate()
        E.summarize()
    prec = E.eval["precision"]  # [T iou, R recall, K class, A area, M maxdets]
    per = {}
    for k, n in enumerate(names):
        p = prec[:, :, k, 0, -1]
        p50 = prec[0, :, k, 0, -1]
        per[n] = {"AP50-95": float(p[p > -1].mean()) if (p > -1).any() else float("nan"),
                  "AP50": float(p50[p50 > -1].mean()) if (p50 > -1).any() else float("nan"),
                  "n_gt": sum(a["category_id"] == k for a in gt["annotations"])}
    return {"mAP50-95": float(E.stats[0]), "mAP50": float(E.stats[1]), "per_class": per}


def prf_at(gt: dict, dets: list, thr: float, iou: float = 0.5):
    """Precision / recall / F1 / mean IoU of matched masks, keeping detections with score >= thr
    (greedy matching by score, same class, mask IoU >= iou)."""
    from pycocotools import mask as mu
    tp = fp = 0
    ious = []
    n_gt = len(gt["annotations"])
    by_img = {}
    for a in gt["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    hw = {im["id"]: (im["height"], im["width"]) for im in gt["images"]}
    for img_id in hw:
        g = by_img.get(img_id, [])
        g_rle = [mu.merge(mu.frPyObjects(a["segmentation"], *hw[img_id])) for a in g]
        d = sorted([x for x in dets if x["image_id"] == img_id and x["score"] >= thr], key=lambda x: -x["score"])
        used = set()
        for x in d:
            best, bj = iou, -1
            for j, a in enumerate(g):
                if j in used or a["category_id"] != x["category_id"]:
                    continue
                v = mu.iou([x["segmentation"]], [g_rle[j]], [0])[0][0]
                if v >= best:
                    best, bj = v, j
            if bj >= 0:
                used.add(bj)
                tp += 1
                ious.append(best)
            else:
                fp += 1
    p = tp / max(tp + fp, 1)
    r = tp / max(n_gt, 1)
    return {"threshold": thr, "precision": p, "recall": r, "F1": 2 * p * r / max(p + r, 1e-9),
            "mask_IoU_of_matches": float(np.mean(ious)) if ious else 0.0, "TP": tp, "FP": fp, "FN": n_gt - tp}


# ------------------------------------------------------------------ eval
def cmd_eval(a):
    names = class_names(RAW)
    REPORT.mkdir(parents=True, exist_ok=True)
    print("loading dataset + finding test images the model never saw ...")
    recs = load_records(RAW)
    unseen, leaked = split_unseen(recs, a.max_dist, a.rot_dist)
    print(f"official test: {len(unseen) + len(leaked)} images -> unseen {len(unseen)} | leaked {len(leaked)}")
    if a.limit:
        rng = np.random.default_rng(0)
        leaked = sorted(rng.choice(leaked, min(a.limit, len(leaked)), replace=False).tolist())

    model = load_model(Path(a.weights))
    subsets = {"unseen": unseen, "leaked": leaked}
    results, all_dets = {}, {}
    for name, idx in subsets.items():
        gt = coco_gt(recs, idx, names)
        dets, t = [], time.time()
        for img_id, i in enumerate(idx):
            rgb = cv2.cvtColor(cv2.imread(str(recs[i].image)), cv2.COLOR_BGR2RGB)
            dets += to_coco_dets(predict(model, rgb, a.min_score), img_id)
            if (img_id + 1) % 50 == 0 or img_id + 1 == len(idx):
                print(f"  {name}: {img_id + 1}/{len(idx)} images  ({(time.time() - t) / (img_id + 1):.2f} s/img)")
        all_dets[name] = (gt, dets)
        results[name] = {"images": len(idx), "objects": len(gt["annotations"]),
                         "mask": coco_scores(gt, dets, names, "segm"),
                         "box": coco_scores(gt, dets, names, "bbox"),
                         "at_threshold": prf_at(gt, dets, a.threshold)}
        json.dump(gt, open(REPORT / f"{name}_coco_gt.json", "w"))
        json.dump(dets, open(REPORT / f"{name}_predictions.json", "w"))

    # ---- print + save
    print(f"\n{'subset':8s} {'imgs':>5s} {'objs':>5s} | {'mask mAP50-95':>13s} {'mask mAP50':>10s} | "
          f"{'box mAP50-95':>12s} | P@{a.threshold:g}  R@{a.threshold:g}  F1")
    for n, r in results.items():
        t = r["at_threshold"]
        print(f"{n:8s} {r['images']:5d} {r['objects']:5d} | {r['mask']['mAP50-95']:13.3f} {r['mask']['mAP50']:10.3f} | "
              f"{r['box']['mAP50-95']:12.3f} | {t['precision']:.3f}  {t['recall']:.3f}  {t['F1']:.3f}")
    print("\nper class on UNSEEN images (mask AP):")
    print(f"  {'class':10s} {'n_gt':>5s} {'AP50-95':>8s} {'AP50':>6s}")
    rows = []
    for c, v in results["unseen"]["mask"]["per_class"].items():
        print(f"  {c:10s} {v['n_gt']:5d} {v['AP50-95']:8.3f} {v['AP50']:6.3f}")
        rows.append({"class": c, **v})
    with open(REPORT / "unseen_per_class.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    results["settings"] = {"weights": str(a.weights), "max_dist": a.max_dist, "threshold": a.threshold,
                           "min_score": a.min_score, "rot_dist": a.rot_dist, "leaked_limit": a.limit,
                           "unseen_files": [recs[i].image.name for i in unseen]}
    json.dump(results, open(REPORT / "metrics.json", "w"), indent=2)

    # ---- visual check: ground truth | prediction on unseen images
    gt, dets = all_dets["unseen"]
    tiles = []
    for img_id, i in enumerate(unseen[: a.gallery]):
        img = cv2.imread(str(recs[i].image))
        h, w = img.shape[:2]
        pred_objs = []
        from pycocotools import mask as mu
        canvas = img.copy()
        for x in dets:
            if x["image_id"] == img_id and x["score"] >= a.threshold:
                m = mu.decode(x["segmentation"]).astype(bool)
                cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for cn in cnts:
                    if len(cn) >= 3:
                        pred_objs.append((x["category_id"], cn[:, 0, :] / [w, h]))
        left = draw_masks(img, recs[i].objects, names)
        right = draw_masks(canvas, pred_objs, names)
        cv2.putText(left, "ground truth", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(right, f"RF-DETR >= {a.threshold:g}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        tiles.append(cv2.resize(np.hstack([left, right]), (1280, 640)))
    if tiles:
        rows_img = [np.hstack(tiles[k:k + 2]) if k + 1 < len(tiles) else np.hstack([tiles[k], np.zeros_like(tiles[k])])
                    for k in range(0, len(tiles), 2)]
        cv2.imwrite(str(REPORT / "unseen_gt_vs_pred.jpg"), np.vstack(rows_img), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"\nsaved -> {REPORT}")


# ------------------------------------------------------------------ predict on any picture
def join_split_paths(args: list[str]) -> list[str]:
    """A path with spaces typed without quotes arrives in pieces ("Capture", "d'écran", "2026...png"):
    glue consecutive pieces back together until they name an existing file."""
    out, buf = [], ""
    for piece in args:
        buf = f"{buf} {piece}" if buf else piece
        if Path(buf.strip('"').strip("'")).exists():
            out.append(buf)
            buf = ""
    if buf:
        out.append(buf)  # reported as "file not found" by the caller
    return out


def cmd_predict(a):
    import supervision as sv
    names = class_names(RAW)
    model = load_model(Path(a.weights))
    RUNS.mkdir(exist_ok=True)
    files = []
    for p in join_split_paths(a.images):
        p = Path(p.strip().strip('"').strip("'"))
        if not p.exists():
            print(f"file not found: {p}")
            continue
        files += sorted(f for f in p.iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png"}) if p.is_dir() else [p]
    for f in files:
        bgr = imread(f)
        if bgr is None:
            print("cannot read", f)
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        if a.tile and max(h, w) > a.tile:  # cut into tiles like the 640x640 training images, merge with NMS
            slicer = sv.InferenceSlicer(callback=lambda x: predict(model, x, a.threshold), slice_wh=a.tile,
                                        overlap_wh=int(a.tile * a.overlap), iou_threshold=0.5)
            det = slicer(rgb)
        else:
            det = predict(model, rgb, a.threshold)
        labels = [f"{names[c]} {s:.2f}" for c, s in zip(det.class_id, det.confidence)]
        out = sv.MaskAnnotator(opacity=0.45).annotate(bgr.copy(), det)
        out = sv.BoxAnnotator(thickness=2).annotate(out, det)
        out = sv.LabelAnnotator(text_scale=0.5, text_padding=3).annotate(out, det, labels=labels)
        dst = RUNS / f"{f.stem}_rfdetr.jpg"
        imwrite(dst, out)
        counts = {names[c]: int((det.class_id == c).sum()) for c in np.unique(det.class_id)}
        print(f"\n{f.name}: {len(det)} objects {counts}")
        print(f"   {'#':>2s}  {'class':9s} {'conf':>5s}  {'box x1,y1,x2,y2 (px)':24s} {'mask area':>9s}")
        order = np.argsort(-det.confidence)
        for n, k in enumerate(order, 1):
            x1, y1, x2, y2 = det.xyxy[k].astype(int)
            area = int(det.mask[k].sum()) if det.mask is not None else 0
            print(f"   {n:2d}  {names[det.class_id[k]]:9s} {det.confidence[k]:5.2f}  {f'{x1},{y1},{x2},{y2}':24s} {area:7d} px")
        print(f"   segmented image -> {dst}")
        if not a.no_show and len(files) <= 3 and hasattr(os, "startfile"):
            os.startfile(dst)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default=str(WEIGHTS))
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval", help="COCO metrics on never-seen official test images (and on the leaked ones)")
    e.add_argument("--max-dist", type=int, default=24, help="dHash bits; closer than this to any train/valid image = seen")
    e.add_argument("--rot-dist", type=int, default=30, help="centre-crop dHash bits; closer after a small rotation = seen")
    e.add_argument("--threshold", type=float, default=0.5, help="score threshold for precision/recall and the gallery")
    e.add_argument("--min-score", type=float, default=0.01, help="lowest score kept for mAP")
    e.add_argument("--limit", type=int, default=300, help="evaluate at most N leaked images (0 = all, ~11 min on CPU)")
    e.add_argument("--gallery", type=int, default=12)
    p = sub.add_parser("predict", help="run on your own images / folders")
    p.add_argument("images", nargs="+")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--tile", type=int, default=640, help="tile size for big images (0 = whole image at once)")
    p.add_argument("--overlap", type=float, default=0.2)
    p.add_argument("--no-show", action="store_true")
    argv = sys.argv[1:]
    if not argv:  # double-click / plain run: ask for the picture
        path = input("Path of the image (or folder) to segment: ").strip().strip('"').strip("'")
        argv = ["predict", path]
    elif not any(x in ("eval", "predict") for x in argv) and argv[0] not in ("-h", "--help"):
        argv = ["predict"] + argv  # "test_rfdetr.py image.jpg" == "test_rfdetr.py predict image.jpg"
    a = ap.parse_args(argv)
    {"eval": cmd_eval, "predict": cmd_predict}[a.cmd](a)


if __name__ == "__main__":
    main()
