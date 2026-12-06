"""Semantic mIoU (per class: pixel IoU summed over all images, then mean over the 7 classes) on the
never-seen subset, for YOLO checkpoints and the saved RF-DETR predictions. Detections with score >= --conf.

    python src/computer_vision/miou_unseen.py --conf 0.25 name=path/to/best.pt ... [--rfdetr]
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
from pycocotools import mask as mu

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "models" / "roboflow"))
sys.path.insert(0, str(ROOT / "src" / "computer_vision"))
import test_rfdetr as T
from eval_unseen import yolo_dets


def semantic(objs, h, w, nc):
    """Class map (h, w) with -1 = background; larger score painted last wins."""
    out = np.full((h, w), -1, np.int16)
    for c, m, s in sorted(objs, key=lambda x: x[2]):
        out[m] = c
    return out


def miou(gt, dets, conf, nc=7):
    inter, union = np.zeros(nc), np.zeros(nc)
    for im in gt["images"]:
        h, w = im["height"], im["width"]
        g = [(a["category_id"], mu.decode(mu.merge(mu.frPyObjects(a["segmentation"], h, w))).astype(bool), 1.0)
             for a in gt["annotations"] if a["image_id"] == im["id"]]
        p = [(d["category_id"], mu.decode(d["segmentation"]).astype(bool), d["score"])
             for d in dets if d["image_id"] == im["id"] and d["score"] >= conf]
        G, P = semantic(g, h, w, nc), semantic(p, h, w, nc)
        for c in range(nc):
            inter[c] += np.sum((G == c) & (P == c))
            union[c] += np.sum((G == c) | (P == c))
    iou = inter / np.maximum(union, 1)
    return float(iou.mean()), iou.tolist()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", help="name=path.pt")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--rfdetr", action="store_true")
    a = ap.parse_args()
    gt = json.load(open(T.REPORT / "unseen_coco_gt.json"))
    names = T.class_names(T.RAW)
    out = {}
    todo = [(n, p) for n, p in (m.split("=", 1) for m in a.models)]
    if a.rfdetr:
        todo.append(("rfdetr_seg_small", None))
    for name, path in todo:
        if path:
            from ultralytics import YOLO
            dets = yolo_dets(YOLO(path), gt, 640)
        else:
            dets = json.load(open(T.REPORT / "unseen_predictions.json"))
        m, per = miou(gt, dets, a.conf)
        out[name] = {"mIoU": m, "per_class": dict(zip(names, per))}
        print(f"{name:24s} mIoU {m:.3f}  " + " ".join(f"{n[:5]} {v:.2f}" for n, v in zip(names, per)))
    prev = T.REPORT / "miou_unseen.json"
    allm = json.load(open(prev)) if prev.exists() else {}
    allm.update(out)
    json.dump(allm, open(prev, "w"), indent=2)
