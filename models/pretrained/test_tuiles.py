"""Inférence par tuiles (sliced inference) pour mieux détecter les petits déchets.

L'image est découpée en tuiles qui se chevauchent ; chaque tuile est agrandie
à 640 px par le modèle, ce qui rend les petits objets plus visibles.
Les détections sont ensuite replacées sur l'image complète et les doublons
(objets vus dans deux tuiles) sont supprimés par NMS.

Usage :
    python test_tuiles.py                      -> analyse test2.jpg
    python test_tuiles.py mon_image.jpg --tile 200 --conf 0.25
"""
import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.ops import batched_nms
from ultralytics import YOLO

here = Path(__file__).resolve().parent

parser = argparse.ArgumentParser()
parser.add_argument("image", nargs="?", default="test2.jpg")
parser.add_argument("--tile", type=int, default=200, help="taille des tuiles en pixels")
parser.add_argument("--overlap", type=float, default=0.25, help="chevauchement entre tuiles (0-0.5)")
parser.add_argument("--conf", type=float, default=0.25, help="seuil de confiance")
parser.add_argument("--iou", type=float, default=0.5, help="seuil IoU pour supprimer les doublons")
args = parser.parse_args()

img_path = Path(args.image)
if not img_path.is_absolute():
    img_path = here / img_path
img = cv2.imread(str(img_path))
if img is None:
    raise FileNotFoundError(f"Image introuvable : {img_path}")
H, W = img.shape[:2]

model = YOLO(here / "best.pt")
names = model.names


def starts(length, tile, step):
    """Positions de départ des tuiles, la dernière collée au bord."""
    if length <= tile:
        return [0]
    pos = list(range(0, length - tile, step))
    pos.append(length - tile)
    return pos


tile = min(args.tile, H, W)
step = max(1, int(tile * (1 - args.overlap)))

boxes, scores, classes, masks = [], [], [], []
for y0 in starts(H, tile, step):
    for x0 in starts(W, tile, step):
        crop = img[y0:y0 + tile, x0:x0 + tile]
        r = model.predict(crop, imgsz=640, conf=args.conf, retina_masks=True, verbose=False)[0]
        if r.masks is None:
            continue
        h, w = crop.shape[:2]
        for b, s, c, m in zip(r.boxes.xyxy.cpu(), r.boxes.conf.cpu(), r.boxes.cls.cpu(), r.masks.data.cpu()):
            boxes.append(b + torch.tensor([x0, y0, x0, y0]))
            scores.append(s)
            classes.append(c)
            full = np.zeros((H, W), dtype=bool)
            full[y0:y0 + h, x0:x0 + w] = m[:h, :w].numpy() > 0.5
            masks.append(full)

if boxes:
    keep = batched_nms(torch.stack(boxes), torch.stack(scores), torch.stack(classes).long(), args.iou).tolist()
else:
    keep = []

# Dessin : masques semi-transparents + boîtes + étiquettes
rng = np.random.default_rng(0)
palette = {i: tuple(int(v) for v in rng.integers(60, 255, 3)) for i in names}
overlay = img.copy()
for i in keep:
    overlay[masks[i]] = palette[int(classes[i])]
out = cv2.addWeighted(overlay, 0.45, img, 0.55, 0)
for i in keep:
    x1, y1, x2, y2 = boxes[i].int().tolist()
    color = palette[int(classes[i])]
    cv2.rectangle(out, (x1, y1), (x2, y2), color, 1)
    cv2.putText(out, f"{names[int(classes[i])]} {float(scores[i]):.2f}", (x1, max(10, y1 - 3)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA)

save_dir = here / "runs" / "tuiles"
save_dir.mkdir(parents=True, exist_ok=True)
save_path = save_dir / img_path.name
cv2.imwrite(str(save_path), out)

# Statistiques
counts = Counter(names[int(classes[i])] for i in keep)
coverage = 100 * np.any([masks[i] for i in keep], axis=0).mean() if keep else 0.0
print(f"Image : {img_path.name} ({W}x{H}), tuiles de {tile}px, chevauchement {args.overlap:.0%}")
print(f"Objets détectés : {len(keep)}")
for cls_name, n in counts.most_common():
    print(f"  {cls_name:<10} {n}")
print(f"Couverture des déchets : {coverage:.1f} % de l'image")
print(f"Terminé ! Image enregistrée dans {save_path}")
