"""Shared helpers for the TUN-MED-MAR-UAV-LITTER dataset (Roboflow YOLOv11-seg export).

Used by ``explore_litter.py`` (P1 exploration) and ``prepare_litter.py`` (P1 preprocessing).

Key facts about the raw export (measured, see the exploration report):
* 9,539 images, 640x640 (Roboflow "stretch" resize), polygon masks, 7 classes.
* File names are NOT unique identifiers: ``frame_4353_patch_...`` exists in several
  different videos, and the same picture was exported several times (sometimes with
  different annotations). Duplicates are therefore found from pixel content.
* About half of the official valid/test images have a near-identical copy in train,
  so the official split cannot serve as a "never-seen" test set.
"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml

SPLITS = ("train", "valid", "test")
IMG_SIZE = 640
HASH_SIZE = 16            # dHash on a 16x17 grey thumbnail -> 256 bits
THUMB = 64                # thumbnail used to confirm exact duplicates
COCO_SMALL, COCO_MEDIUM = 32 ** 2, 96 ** 2


# ------------------------------------------------------------------ records
@dataclass
class Record:
    split: str                      # split in the official export
    image: Path
    label: Path
    objects: list = field(default_factory=list)   # [(cls, (N,2) float array, normalised xy)]

    @property
    def stem(self) -> str:
        return self.image.stem

    @property
    def source(self) -> str:
        """Name before Roboflow's ``_jpg.rf.<hash>`` suffix (not unique!)."""
        return re.sub(r"_jpg\.rf\.[0-9a-f]+$", "", self.image.stem)

    @property
    def family(self) -> str:
        s = self.source
        if s.startswith("renamed_DJI"):
            return "DJI photo tiles"
        if s.startswith("frame_"):
            return "video frame patches"
        return "numbered images"

    @property
    def photo(self) -> str | None:
        """Parent DJI photo for tiles of the same still image (same scene -> same group)."""
        m = re.match(r"renamed_(DJI_\d+)_tile_", self.source)
        return m[1] if m else None

    def classes(self) -> list[int]:
        return [c for c, _ in self.objects]


def class_names(root: Path) -> list[str]:
    cfg = yaml.safe_load((root / "data.yaml").read_text())
    names = cfg["names"]
    return list(names.values()) if isinstance(names, dict) else list(names)


def parse_label(path: Path) -> list:
    objs = []
    for line in path.read_text().splitlines():
        v = line.split()
        if not v:
            continue
        xy = np.asarray(v[1:], dtype=float)
        if len(xy) == 4:  # a plain box: turn it into a 4-point polygon
            x, y, w, h = xy
            xy = np.array([x - w / 2, y - h / 2, x + w / 2, y - h / 2, x + w / 2, y + h / 2, x - w / 2, y + h / 2])
        objs.append((int(v[0]), xy[: len(xy) // 2 * 2].reshape(-1, 2)))
    return objs


def load_records(root: Path) -> list[Record]:
    recs = []
    for split in SPLITS:
        for img in sorted((root / split / "images").glob("*.jpg")):
            lab = root / split / "labels" / f"{img.stem}.txt"
            recs.append(Record(split, img, lab, parse_label(lab) if lab.exists() else []))
    return recs


# ------------------------------------------------------------------ geometry
def polygon_area(p: np.ndarray) -> float:
    """Shoelace area of an (N,2) polygon (same units as p)."""
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(float(x @ np.roll(y, 1) - y @ np.roll(x, 1)))


def size_category(area_px: float) -> str:
    return "small" if area_px < COCO_SMALL else "medium" if area_px < COCO_MEDIUM else "large"


# ------------------------------------------------------------------ hashing / duplicates
def _fingerprint(path: Path):
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    d = cv2.resize(g, (HASH_SIZE + 1, HASH_SIZE), interpolation=cv2.INTER_AREA).astype(np.int16)
    bits = (d[:, 1:] > d[:, :-1]).ravel()
    thumb = cv2.resize(g, (THUMB, THUMB), interpolation=cv2.INTER_AREA)
    return bits, thumb


def fingerprints(recs: list[Record], workers: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """dHash bits (N, 256) and grey thumbnails (N, 64, 64)."""
    with ThreadPoolExecutor(workers) as ex:
        out = list(ex.map(_fingerprint, [r.image for r in recs]))
    return np.array([b for b, _ in out], bool), np.array([t for _, t in out], np.uint8)


def near_pairs(bits: np.ndarray, max_dist: int, chunk: int = 1024) -> np.ndarray:
    """All pairs (i < j) whose Hamming distance is <= max_dist, as an (M, 3) array [i, j, dist]."""
    x = bits.astype(np.float32) * 2 - 1
    n_bits = bits.shape[1]
    out = []
    for s in range(0, len(x), chunk):
        d = (n_bits - x[s:s + chunk] @ x.T) / 2
        i, j = np.nonzero(d <= max_dist + 0.5)
        i = i + s
        keep = j > i
        out.append(np.column_stack([i[keep], j[keep], np.rint(d[i[keep] - s, j[keep]])]).astype(np.int32))
    return np.concatenate(out) if out else np.zeros((0, 3), np.int32)


def exact_duplicates(pairs: np.ndarray, thumbs: np.ndarray, hash_dist: int = 2, pixel_diff: float = 3.0) -> np.ndarray:
    """Subset of pairs that are the same picture: tiny hash distance AND mean |diff| of
    64x64 thumbnails below ``pixel_diff`` grey levels (re-encoded copies, not neighbours)."""
    cand = pairs[pairs[:, 2] <= hash_dist]
    if not len(cand):
        return cand
    diff = np.abs(thumbs[cand[:, 0]].astype(np.int16) - thumbs[cand[:, 1]].astype(np.int16)).mean((1, 2))
    return cand[diff < pixel_diff]


class UnionFind:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, i: int) -> int:
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)

    def labels(self) -> np.ndarray:
        return np.array([self.find(i) for i in range(len(self.p))])


def leakage_groups(recs: list[Record], pairs: np.ndarray, max_dist: int) -> np.ndarray:
    """Group id per record: near-duplicates (hash distance <= max_dist) and tiles of the
    same DJI photo always end up in the same group, hence in the same split."""
    uf = UnionFind(len(recs))
    for i, j, d in pairs:
        if d <= max_dist:
            uf.union(int(i), int(j))
    first: dict[str, int] = {}
    for k, r in enumerate(recs):
        if r.photo:
            uf.union(k, first.setdefault(r.photo, k))
    return uf.labels()


# ------------------------------------------------------------------ drawing
def palette(n: int) -> list[tuple[int, int, int]]:
    """Distinct BGR colours, one per class."""
    base = [(31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40),
            (148, 103, 189), (140, 86, 75), (227, 119, 194), (127, 127, 127)]
    return [(b, g, r) for r, g, b in (base * (n // len(base) + 1))[:n]]


def draw_masks(img: np.ndarray, objects: list, names: list[str], alpha: float = 0.45,
               label: bool = True) -> np.ndarray:
    """Overlay filled polygons + outlines + class names on a BGR image."""
    h, w = img.shape[:2]
    col = palette(len(names))
    over = img.copy()
    pts = [(c, np.round(p * [w, h]).astype(np.int32)) for c, p in objects]
    for c, p in pts:
        cv2.fillPoly(over, [p], col[c])
    out = cv2.addWeighted(over, alpha, img, 1 - alpha, 0)
    for c, p in pts:
        cv2.polylines(out, [p], True, col[c], 2, cv2.LINE_AA)
        if label:
            x, y = p[:, 0].min(), max(12, p[:, 1].min() - 4)
            cv2.putText(out, names[c], (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(out, names[c], (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col[c], 1, cv2.LINE_AA)
    return out


# ------------------------------------------------------------------ geometric transforms
# Drone images are top-down, so every flip / 90-degree rotation is a valid view.
# Each entry: (image transform, polygon transform on normalised (x, y)).
GEOMETRIC = {
    "hflip": (lambda im: im[:, ::-1], lambda p: np.column_stack([1 - p[:, 0], p[:, 1]])),
    "vflip": (lambda im: im[::-1], lambda p: np.column_stack([p[:, 0], 1 - p[:, 1]])),
    "rot90": (lambda im: cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE), lambda p: np.column_stack([1 - p[:, 1], p[:, 0]])),
    "rot180": (lambda im: im[::-1, ::-1], lambda p: 1 - p),
    "rot270": (lambda im: cv2.rotate(im, cv2.ROTATE_90_COUNTERCLOCKWISE), lambda p: np.column_stack([p[:, 1], 1 - p[:, 0]])),
    "transpose": (lambda im: cv2.transpose(im), lambda p: p[:, ::-1].copy()),
}


def color_jitter(img: np.ndarray, rng: np.random.Generator, strength: float = 0.2) -> np.ndarray:
    """Mild brightness / contrast / saturation change (sun, haze, camera exposure)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] *= rng.uniform(1 - strength, 1 + strength)
    hsv[..., 2] *= rng.uniform(1 - strength, 1 + strength)
    out = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    mean = out.mean()
    out = (out - mean) * rng.uniform(1 - strength, 1 + strength) + mean
    return np.clip(out, 0, 255).astype(np.uint8)


def label_text(objects: list) -> str:
    return "\n".join(f"{c} " + " ".join(f"{v:.6f}" for v in p.ravel()) for c, p in objects)
