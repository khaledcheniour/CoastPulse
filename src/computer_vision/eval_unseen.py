"""Score any Ultralytics YOLO-seg checkpoint on the SAME test images used for RF-DETR, so numbers compare.

    python src/computer_vision/eval_unseen.py <model.pt> [--name report_name]

Needs ``python models/roboflow/test_rfdetr.py eval`` to have been run once: it writes the ground truth of
  * unseen - official test images with no copy (even rotated / flipped) in the official train/valid split
  * leaked - 300 official test images that DO have a copy in train/valid
to reports/p2_rfdetr_eval/. A model trained on the official split never saw "unseen". A model trained on
a random re-split of the whole dataset may have: then unseen ~= leaked scores reveal it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "models" / "roboflow"))
import test_rfdetr as T  # noqa: E402  (COCO helpers, dataset paths, unicode-safe imread)


def checkpoint_info(path: Path) -> dict:
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    a, r = ck.get("train_args", {}), ck.get("train_results") or {}
    return {"finished": ck.get("epoch") == -1, "epochs_done": len(r.get("epoch", [])),
            "epochs_planned": a.get("epochs"), "model": a.get("model"), "data": a.get("data"),
            "seed": a.get("seed"), "optimizer": a.get("optimizer"), "copy_paste": a.get("copy_paste"),
            "own_val_metrics": ck.get("train_metrics")}


def yolo_dets(model, gt, imgsz):
    from pycocotools import mask as mu
    dets = []
    for im in gt["images"]:
        bgr = T.imread(T.RAW / "test" / "images" / im["file_name"])
        r = model.predict(bgr, conf=0.01, imgsz=imgsz, retina_masks=True, max_det=100, verbose=False)[0]
        if r.masks is None:
            continue
        masks = r.masks.data.cpu().numpy() > 0.5
        for k in range(len(r.boxes)):
            rle = mu.encode(np.asfortranarray(masks[k].astype(np.uint8)))
            rle["counts"] = rle["counts"].decode()
            x1, y1, x2, y2 = r.boxes.xyxy[k].tolist()
            dets.append({"image_id": im["id"], "category_id": int(r.boxes.cls[k]), "score": float(r.boxes.conf[k]),
                         "segmentation": rle, "bbox": [x1, y1, x2 - x1, y2 - y1]})
    return dets


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("weights")
    ap.add_argument("--name", help="report name (default: weights file stem)")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--imgsz", type=int, default=640)
    a = ap.parse_args()
    from ultralytics import YOLO

    weights = Path(a.weights)
    name = a.name or weights.stem
    names = T.class_names(T.RAW)
    info = checkpoint_info(weights)
    print(f"{name}: {info['model']} seed={info['seed']} {info['optimizer']} | "
          f"{info['epochs_done']}/{info['epochs_planned']} epochs | finished={info['finished']} | data={info['data']}")
    model = YOLO(str(weights))
    results = {"checkpoint": info}
    for subset in ("unseen", "leaked"):
        gt_file = T.REPORT / f"{subset}_coco_gt.json"
        if not gt_file.exists():
            sys.exit(f"{gt_file} missing: run  python models/roboflow/test_rfdetr.py eval  first")
        gt = json.load(open(gt_file))
        dets = yolo_dets(model, gt, a.imgsz)
        results[subset] = {"images": len(gt["images"]), "objects": len(gt["annotations"]),
                           "mask": T.coco_scores(gt, dets, names, "segm"),
                           "box": T.coco_scores(gt, dets, names, "bbox"),
                           "at_threshold": T.prf_at(gt, dets, a.threshold)}
    out = T.REPORT / f"{name}_metrics.json"
    json.dump(results, open(out, "w"), indent=2)

    print(f"{'subset':8s} {'imgs':>5s} | {'mask mAP50-95':>13s} {'mask mAP50':>10s} | {'box mAP50-95':>12s} | P   R   F1 @{a.threshold:g}")
    for s in ("unseen", "leaked"):
        r, t = results[s], results[s]["at_threshold"]
        print(f"{s:8s} {r['images']:5d} | {r['mask']['mAP50-95']:13.3f} {r['mask']['mAP50']:10.3f} | "
              f"{r['box']['mAP50-95']:12.3f} | {t['precision']:.3f} {t['recall']:.3f} {t['F1']:.3f}")
    print("per class on UNSEEN images (mask AP50-95 / AP50):")
    for c, v in results["unseen"]["mask"]["per_class"].items():
        print(f"  {c:10s} n={v['n_gt']:4d}  {v['AP50-95']:.3f} / {v['AP50']:.3f}")
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
