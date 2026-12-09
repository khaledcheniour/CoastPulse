"""Bonus - UAV experimentation by simulation: a drone survey mission over a real beach frame, with on-board inference.

    python src/uav_sim/mission.py [--frame frame_1068] [--speed 2.0] [--fps 7]

1. Scene. A real 3840 x 1920 drone frame of the dataset is rebuilt from its 640 px patches (stride 320). Valid/test
   patches are originals (no augmentation there); for a position known only from the training split, the copy whose
   pixels agree best with the already-placed overlap is kept (the other copies are flipped / rotated augmentations).
   Ground truth = the polygons of the placed patches, de-duplicated across overlaps.
2. Drone. Lawn-mower survey at 10 m (assumed: 82 deg FOV, 4K -> GSD 0.45 cm/px), 640 x 640 nadir camera footprint
   (2.9 m), 20 % forward / side overlap, GPS noise sigma 0.25 m, yaw jitter sigma 2 deg, motion blur from speed x 1/120 s.
3. On board. Every captured frame is segmented by the submitted YOLO11s-seg (640 px); masks are projected back to the
   scene with the frame's pose; detections seen in several frames are merged (same class, mask IoU > 0.3).
4. Mission report: coverage, objects per class, estimated mass (EcoAgent table), precision / recall / F1 against the
   ground truth, inference time, required vs available FPS, maximum real-time survey speed, video of the flight.
Outputs -> reports/uav_sim/
"""
from __future__ import annotations

import argparse, json, re, sys, time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "models" / "roboflow"))
import test_rfdetr as T  # noqa: E402

OUT = ROOT / "reports" / "uav_sim"
MODEL = ROOT / "models/00_ALL_P3_FOUNDATION_FILES-20261206T041209Z-1-001/00_ALL_P3_FOUNDATION_FILES/best.pt"
COLORS = [(224, 125, 37), (48, 114, 244), (148, 184, 0), (0, 166, 242), (172, 127, 238), (23, 138, 0), (226, 76, 106)]  # BGR
ECO_KG = [0.12, 0.25, 0.32, 0.035, 0.15, 0.045, 0.65]   # mean mass per item (EcoAgent assumptions)
GSD = 0.0045      # m / px at 10 m (assumption, declared)
PATCH, STRIDE = 640, 320
SC = 4            # masks of the scene are kept at 1/4 resolution (memory)
PAT = re.compile(r"^(frame_\d+)_patch_(\d+)_(\d+)_jpg")


# ---------------------------------------------------------------- 1. scene
def rebuild(frame):
    cands = defaultdict(list)
    for split in ("valid", "test", "train"):
        for f in (T.RAW / split / "images").iterdir():
            m = PAT.match(f.name)
            if m and m.group(1) == frame:
                cands[(int(m.group(2)), int(m.group(3)))].append((split, f))
    W = max(x for x, _ in cands) + PATCH; H = max(y for _, y in cands) + PATCH
    scene = np.full((H, W, 3), 114, np.uint8); known = np.zeros((H, W), bool)
    placed = {}
    # originals first, then training positions ordered by how much of them is already known
    for (x, y), lst in sorted(cands.items(), key=lambda kv: kv[1][0][0] == "train"):
        if lst[0][0] != "train":
            split, f = lst[0]
        else:
            ov = known[y:y + PATCH, x:x + PATCH]
            best, f = 1e9, None
            for _, g in lst:
                im = T.imread(g)
                if ov.sum() > 2000:
                    d = np.abs(im.astype(int) - scene[y:y + PATCH, x:x + PATCH].astype(int))[ov].mean()
                else:  # no overlap yet: avoid rotated copies (black corners)
                    d = 100 + (im.max(axis=2) < 8).mean() * 100
                if d < best:
                    best, f = d, g
            if ov.sum() > 2000 and best > 18:
                continue  # every copy disagrees with its neighbours: leave the gap
            split = "train"
        im = T.imread(f)
        scene[y:y + PATCH, x:x + PATCH] = im; known[y:y + PATCH, x:x + PATCH] = True
        placed[(x, y)] = (split, f)
    return scene, known, placed


def ground_truth(placed, shape):
    objs = []
    for (x, y), (split, f) in placed.items():
        lab = f.parent.parent / "labels" / (f.stem + ".txt")
        if not lab.exists():
            continue
        for line in lab.read_text().splitlines():
            v = line.split()
            if len(v) < 7:
                continue
            poly = ((np.array(v[1:], float).reshape(-1, 2) * PATCH + [x, y]) / SC).astype(np.int32)
            m = np.zeros((shape[0] // SC, shape[1] // SC), np.uint8); cv2.fillPoly(m, [poly], 1)
            objs.append({"c": int(v[0]), "mask": m.astype(bool), "split": split})
    return dedup(objs, key=lambda o: o["mask"].sum())


def iou(a, b):
    i = np.logical_and(a, b).sum()
    return i / max(1, np.logical_or(a, b).sum())


def dedup(objs, key, thr=0.3):
    out = []
    for o in sorted(objs, key=key, reverse=True):
        y, x = np.nonzero(o["mask"])
        if len(y) == 0:
            continue
        o["box"] = (x.min(), y.min(), x.max(), y.max())
        dup = next((k for k in out if k["c"] == o["c"] and boxes_touch(k["box"], o["box"]) and iou(k["mask"], o["mask"]) > thr), None)
        if dup is None:
            out.append(o)
        else:
            dup["mask"] |= o["mask"]; dup["views"] = dup.get("views", 1) + 1
    return out


def boxes_touch(a, b):
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


# ---------------------------------------------------------------- 2. flight
def flight_plan(W, H, overlap=0.2, rng=None):
    step = int(PATCH * (1 - overlap))
    xs = list(range(0, W - PATCH + 1, step))
    if xs[-1] < W - PATCH: xs.append(W - PATCH)
    ys = list(range(0, H - PATCH + 1, step))
    if ys[-1] < H - PATCH: ys.append(H - PATCH)
    poses = []
    for i, y in enumerate(ys):
        for x in (xs if i % 2 == 0 else xs[::-1]):   # lawn-mower
            cx, cy = x + PATCH / 2, y + PATCH / 2
            poses.append({"cx_plan": cx, "cy_plan": cy,
                          "cx": cx + rng.normal(0, 0.25 / GSD), "cy": cy + rng.normal(0, 0.25 / GSD),
                          "yaw": rng.normal(0, 2.0)})
    return poses, step


def capture(scene, pose, blur_px):
    M = cv2.getRotationMatrix2D((pose["cx"], pose["cy"]), pose["yaw"], 1.0)
    M[:, 2] += [PATCH / 2 - pose["cx"], PATCH / 2 - pose["cy"]]
    img = cv2.warpAffine(scene, M, (PATCH, PATCH), flags=cv2.INTER_LINEAR, borderValue=(114, 114, 114))
    if blur_px >= 2:
        k = np.zeros((1, int(blur_px)), np.float32); k[:] = 1 / int(blur_px)
        img = cv2.filter2D(img, -1, k)
    return img, M


# ---------------------------------------------------------------- 3-4. mission
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frame", default="frame_1068")
    ap.add_argument("--speed", type=float, default=2.0, help="survey speed, m/s")
    ap.add_argument("--fps", type=float, default=7.0, help="on-board inference FPS of the target board (phone)")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from ultralytics import YOLO
    rng = np.random.default_rng(a.seed)
    OUT.mkdir(parents=True, exist_ok=True)

    scene, known, placed = rebuild(a.frame)
    H, W = known.shape
    gt = ground_truth(placed, known.shape)
    poses, step = flight_plan(W, H, rng=rng)
    blur_px = a.speed * (1 / 120) / GSD
    model = YOLO(str(MODEL))
    names = T.class_names(T.RAW)

    dets, telem = [], []
    vid = cv2.VideoWriter(str(OUT / "mission_flight.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 4, (1280, 640))
    t_mission = 0.0
    for k, p in enumerate(poses):
        if k:
            t_mission += np.hypot(p["cx_plan"] - poses[k - 1]["cx_plan"], p["cy_plan"] - poses[k - 1]["cy_plan"]) * GSD / a.speed
        img, M = capture(scene, p, blur_px)
        t0 = time.perf_counter()
        r = model.predict(img, conf=a.conf, imgsz=640, retina_masks=True, verbose=False)[0]
        ms = (time.perf_counter() - t0) * 1e3
        Minv = cv2.invertAffineTransform(M)
        n = 0
        if r.masks is not None:
            for m, c, s in zip(r.masks.data.cpu().numpy() > 0.5, r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                g = cv2.warpAffine(m.astype(np.uint8), Minv / SC, (W // SC, H // SC), flags=cv2.INTER_NEAREST) > 0
                dets.append({"c": int(c), "score": float(s), "mask": g, "frame": k}); n += 1
        telem.append({"frame": k, "t_s": round(t_mission, 2), "x_m": round(p["cx"] * GSD, 2), "y_m": round(p["cy"] * GSD, 2),
                      "yaw_deg": round(p["yaw"], 1), "detections": n, "inference_ms": round(ms, 1)})
        # video: camera view with masks | scene map with footprint
        view = r.plot(boxes=True, labels=True, conf=False) if r.masks is not None else img.copy()
        cv2.putText(view, f"frame {k}  t={t_mission:5.1f}s  {ms:4.0f} ms", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        mini = scene.copy()
        for q in poses[:k + 1]:
            cv2.circle(mini, (int(q["cx"]), int(q["cy"])), 18, (40, 200, 255), -1)
        cv2.polylines(mini, [cv2.boxPoints(((p["cx"], p["cy"]), (PATCH, PATCH), -p["yaw"])).astype(np.int32)], True, (40, 200, 255), 14)
        mini = cv2.resize(mini, (640, int(640 * H / W)))
        canvas = np.full((640, 1280, 3), 30, np.uint8); canvas[:, :640] = view
        canvas[(640 - mini.shape[0]) // 2:(640 - mini.shape[0]) // 2 + mini.shape[0], 640:] = mini
        vid.write(canvas)
    vid.release()

    merged = dedup(dets, key=lambda d: d["score"])
    # evaluation against ground truth (instance matching, mask IoU >= 0.5, same class)
    used, tp = set(), 0
    for d in sorted(merged, key=lambda d: -d["score"]):
        best, bi = 0, None
        for i, g in enumerate(gt):
            if i in used or g["c"] != d["c"] or not boxes_touch(g["box"], d["box"]):
                continue
            v = iou(g["mask"], d["mask"])
            if v > best:
                best, bi = v, i
        if best >= 0.5:
            used.add(bi); tp += 1
    P, R = tp / max(1, len(merged)), tp / max(1, len(gt))
    footprint = np.zeros_like(known)
    for p in poses:
        cv2.fillPoly(footprint.view(np.uint8), [cv2.boxPoints(((p["cx"], p["cy"]), (PATCH, PATCH), -p["yaw"])).astype(np.int32)], 1)
    per_class = {names[c]: sum(d["c"] == c for d in merged) for c in range(len(names))}
    inf = np.array([t["inference_ms"] for t in telem])
    frame_interval_s = step * GSD / a.speed
    rep = {
        "scene": {"frame": a.frame, "size_px": [W, H], "size_m": [round(W * GSD, 1), round(H * GSD, 1)],
                  "patches_placed": len(placed), "from_valid_test": sum(s != "train" for s, _ in placed.values()),
                  "known_area_pct": round(100 * known.mean(), 1), "gt_objects": len(gt),
                  "gt_objects_from_training_patches": sum(g["split"] == "train" for g in gt)},
        "drone": {"altitude_m_assumed": 10, "gsd_cm_px": GSD * 100, "footprint_m": round(PATCH * GSD, 2), "overlap": 0.2,
                  "speed_m_s": a.speed, "gps_sigma_m": 0.25, "yaw_sigma_deg": 2.0, "motion_blur_px": round(blur_px, 1),
                  "frames": len(poses), "mission_time_s": round(t_mission, 1), "coverage_pct": round(100 * (footprint & known).sum() / known.sum(), 1)},
        "on_board": {"inference_ms_p50_laptop_cpu": round(float(np.median(inf)), 1), "inference_ms_p95_laptop_cpu": round(float(np.percentile(inf, 95)), 1),
                     "frame_interval_s": round(frame_interval_s, 2), "required_fps": round(1 / frame_interval_s, 2),
                     "board_fps": a.fps, "real_time": a.fps >= 1 / frame_interval_s,
                     "max_real_time_speed_m_s": round(a.fps * step * GSD, 2)},
        "results": {"detections_raw": len(dets), "objects_after_merge": len(merged), "per_class": per_class,
                    "estimated_mass_kg": round(sum(ECO_KG[d["c"]] for d in merged), 2),
                    "precision_iou50": round(P, 3), "recall_iou50": round(R, 3), "f1": round(2 * P * R / max(1e-9, P + R), 3)},
        "telemetry": telem,
    }
    json.dump(rep, open(OUT / "mission_report.json", "w"), indent=2)

    # mission map
    vis = scene.copy(); vis[~known] = (vis[~known] * 0.5).astype(np.uint8)
    up = lambda m: cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
    ov = vis.copy()
    for d in merged:
        ov[up(d["mask"]) > 0] = COLORS[d["c"]]
    vis = cv2.addWeighted(ov, 0.55, vis, 0.45, 0)
    for g in gt:
        cs, _ = cv2.findContours(up(g["mask"]), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cs, -1, (255, 255, 255), 5)
    path = np.array([[p["cx"], p["cy"]] for p in poses], np.int32)
    cv2.polylines(vis, [path], False, (40, 200, 255), 8)
    for p in poses:
        cv2.circle(vis, (int(p["cx"]), int(p["cy"])), 16, (40, 200, 255), -1)
    cv2.imwrite(str(OUT / "mission_map.jpg"), cv2.resize(vis, (W // 2, H // 2)), [cv2.IMWRITE_JPEG_QUALITY, 88])
    s, d, o, rr = rep["scene"], rep["drone"], rep["on_board"], rep["results"]
    print(f"scene {s['size_m']} m, {s['patches_placed']} patches ({s['from_valid_test']} valid/test), known {s['known_area_pct']} %, GT {s['gt_objects']}")
    print(f"flight {d['frames']} frames, {d['mission_time_s']} s at {a.speed} m/s, coverage {d['coverage_pct']} %, blur {d['motion_blur_px']} px")
    print(f"on board p50 {o['inference_ms_p50_laptop_cpu']} ms; required {o['required_fps']} FPS vs board {a.fps} -> real time {o['real_time']}; max speed {o['max_real_time_speed_m_s']} m/s")
    print(f"objects {rr['objects_after_merge']} {rr['per_class']} · {rr['estimated_mass_kg']} kg · P {rr['precision_iou50']} R {rr['recall_iou50']} F1 {rr['f1']}")
    print(f"saved -> {OUT}")


if __name__ == "__main__":
    main()
