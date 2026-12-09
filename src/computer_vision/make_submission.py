"""P4 submission: predicted masks on a test folder, in the COCO results format the jury scores.

    python src/computer_vision/make_submission.py <test_images_dir> [--gt test_annotations.coco.json] [--check]

Output: reports/submission/Rombatakaya_predictions.json - a plain list of COCO results
    {"image_id", "category_id", "segmentation" (RLE), "score", "bbox" [x, y, w, h], "file_name"}
* image_id: taken from --gt (matched by file name) when the organisers give a COCO file, otherwise the image's
  index in sorted file-name order (written to Rombatakaya_image_ids.json so the jury can map it).
* category_id: from --gt categories matched by class name when given; otherwise 0..6 in data.yaml order
  (Cardboard, Fabrics, Glass, Metal, Other, Plastic, Wood).
* All detections with score >= 0.001 (max 100 per image) are kept: mAP integrates the whole precision-recall curve,
  a 0.25 cut-off would lower it.
--check scores the file with pycocotools against --gt (to verify the format before uploading).
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "models" / "roboflow"))
import test_rfdetr as T  # noqa: E402  (unicode-safe imread, COCO helpers, class names)

MODEL = ROOT / "models/00_ALL_P3_FOUNDATION_FILES-20261206T041209Z-1-001/00_ALL_P3_FOUNDATION_FILES/best.pt"
OUT = ROOT / "reports" / "submission"
TEAM = "Rombatakaya"
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def norm(name: str) -> str:
    return name.lower()[:5]  # "Cardboar" / "Cardboard" -> "cardb"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", type=Path)
    ap.add_argument("--gt", type=Path, help="organisers' COCO annotation file (for image_id / category_id)")
    ap.add_argument("--model", type=Path, default=MODEL)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    from pycocotools import mask as mu
    from ultralytics import YOLO

    files = sorted(p for p in a.images.iterdir() if p.suffix.lower() in EXT)
    names = T.class_names(T.RAW)
    gt = json.load(open(a.gt)) if a.gt else None
    if gt:
        by_name = {Path(i["file_name"]).name: i["id"] for i in gt["images"]}
        gt_cat = {norm(c["name"]): c["id"] for c in gt["categories"]}
        cat_map = {k: gt_cat.get(norm(n), k) for k, n in enumerate(names)}
        missing = [f.name for f in files if f.name not in by_name]
        if missing:
            print(f"warning: {len(missing)} images are not in --gt and are skipped (e.g. {missing[0]})")
        files = [f for f in files if f.name in by_name]
        ids = {f.name: by_name[f.name] for f in files}
    else:
        cat_map = {k: k for k in range(len(names))}
        ids = {f.name: i for i, f in enumerate(files)}

    model = YOLO(str(a.model))
    dets = []
    for n, f in enumerate(files, 1):
        bgr = T.imread(f)
        r = model.predict(bgr, conf=0.001, imgsz=a.imgsz, retina_masks=True, max_det=100, verbose=False)[0]
        if r.masks is not None:
            masks = r.masks.data.cpu().numpy() > 0.5
            for k in range(len(r.boxes)):
                rle = mu.encode(np.asfortranarray(masks[k].astype(np.uint8))); rle["counts"] = rle["counts"].decode()
                x1, y1, x2, y2 = (float(v) for v in r.boxes.xyxy[k])
                dets.append({"image_id": ids[f.name], "category_id": cat_map[int(r.boxes.cls[k])],
                             "segmentation": rle, "score": round(float(r.boxes.conf[k]), 5),
                             "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                             "file_name": f.name})
        if n % 50 == 0:
            print(f"  {n}/{len(files)} images", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{TEAM}_predictions.json"
    json.dump(dets, open(out, "w"))
    json.dump({"model": str(a.model.relative_to(ROOT)) if a.model.is_relative_to(ROOT) else str(a.model),
               "imgsz": a.imgsz, "score_threshold": 0.001, "max_det": 100,
               "categories": {cat_map[k]: n for k, n in enumerate(names)},
               "images": [{"id": ids[f.name], "file_name": f.name} for f in files]},
              open(OUT / f"{TEAM}_image_ids.json", "w"), indent=1)
    print(f"{len(dets)} detections on {len(files)} images -> {out}")

    if a.check and gt:
        m = T.coco_scores(gt, [{k: v for k, v in d.items() if k != "file_name"} for d in dets], names, "segm")
        print(f"check vs --gt: mask mAP50-95 {m['mAP50-95']:.3f} · mAP50 {m['mAP50']:.3f}")


if __name__ == "__main__":
    main()
