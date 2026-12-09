"""Coastal-FoundationSeg scientific agent (P6) - launches experiments, logs parameters, builds the ablation
table and the accuracy-latency(-energy) Pareto curve. Every number it writes is measured by this script.

    python src/automl_agent/agent.py            # runs the experiments not yet in the log (resumable)
    python src/automl_agent/agent.py --report   # rebuild tables and figures from the log only

Experiments (all scored on the 95 never-seen test images, pycocotools mask mAP + semantic mIoU):
  * seeds      - YOLO11s-seg checkpoints of each training run at 640 px (mean +- std)
  * resolution - P3 checkpoint at 640 / 512 / 416 / 320 px, FP32 ONNX
  * precision  - dynamic INT8 ONNX at 640 and 320 px
  * teachers   - P3 student + foundation teachers applied to its detections (P3 ablation):
                 SAM 2.1-tiny box-prompted masks, DINOv2 ViT-S/14 linear-probe class check, both
Latency: ONNX Runtime CPU, 1x3xNxN, 10 warm-up + 50 timed runs (p50 / p95). For teacher experiments the
teacher time per image is added (measured on the same images).
Energy: read from reports/automl/energy_measurements.json if present ({"exp_id": {"power_w": .., "j_per_image": ..}},
filled with the USB power meter); otherwise left empty - never estimated.
"""
from __future__ import annotations

import argparse, json, platform, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "models" / "roboflow"))
sys.path.insert(0, str(ROOT / "src" / "computer_vision"))
import test_rfdetr as T  # noqa: E402
from miou_unseen import miou  # noqa: E402

OUT = ROOT / "reports" / "automl"
ART = ROOT / "runs" / "automl"          # exported / quantised models (git-ignored)
LOG = OUT / "experiments.jsonl"
M = ROOT / "models"
CKPT = {
    "s42_baseline": M / "00_ALL_BASELINE_FILES-20261206T031835Z-1-001/00_ALL_BASELINE_FILES/best.pt",
    "s123_baseline": M / "00_SEED123_AND_ROBOFLOW-20261206T031838Z-1-001/00_SEED123_AND_ROBOFLOW/best.pt",
    "s42_p3": M / "00_ALL_P3_FOUNDATION_FILES-20261206T041209Z-1-001/00_ALL_P3_FOUNDATION_FILES/best.pt",
}
SAM_W = M / "sam2.1_t.pt"
TOPK = 30          # teachers process the 30 most confident detections per image (the rest are kept unchanged)
ALPHA = 0.5        # DINOv2 / YOLO class mix, fixed a priori (not tuned on the test set)
CONF_MIOU = 0.25


def search_space():
    E = [dict(id=f"seed_{k}", group="seeds", ckpt=k, imgsz=640, precision="fp32", teacher="none") for k in CKPT]
    E += [dict(id=f"p3_{s}_fp32", group="resolution", ckpt="s42_p3", imgsz=s, precision="fp32", teacher="none")
          for s in (512, 416, 320)]
    E += [dict(id=f"p3_{s}_int8", group="precision", ckpt="s42_p3", imgsz=s, precision="int8", teacher="none")
          for s in (640, 320)]
    E += [dict(id=f"p3_640_{t}", group="teachers", ckpt="s42_p3", imgsz=640, precision="fp32", teacher=t)
          for t in ("sam2", "dinov2", "sam2+dinov2")]
    return E


def versions():
    import onnxruntime, torch, ultralytics
    return {"python": platform.python_version(), "torch": torch.__version__, "ultralytics": ultralytics.__version__,
            "onnxruntime": onnxruntime.__version__, "cpu": platform.processor(), "os": platform.platform()}


# ---------------------------------------------------------------- model artefacts
def onnx_for(ckpt, imgsz, precision):
    from ultralytics import YOLO
    ART.mkdir(parents=True, exist_ok=True)
    fp32 = ART / f"{ckpt}_{imgsz}.onnx"
    if not fp32.exists():
        # export from a private copy: Ultralytics writes <name>.onnx next to the .pt, which would overwrite
        # (and then move away) the team's original best.onnx
        import shutil
        tmp = ART / f"_{ckpt}_{imgsz}"; tmp.mkdir(exist_ok=True)
        pt = shutil.copy2(CKPT[ckpt], tmp / "w.pt")
        p = Path(YOLO(str(pt)).export(format="onnx", imgsz=imgsz, opset=18, simplify=True, verbose=False))
        p.replace(fp32); shutil.rmtree(tmp, ignore_errors=True)
    if precision == "fp32":
        return fp32
    q = ART / f"{ckpt}_{imgsz}_int8.onnx"
    if not q.exists():
        from onnxruntime.quantization import QuantType, quantize_dynamic
        quantize_dynamic(str(fp32), str(q), weight_type=QuantType.QUInt8)
    return q


def latency(onnx_path, imgsz, runs=50):
    import onnxruntime as ort
    s = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    x = np.random.rand(1, 3, imgsz, imgsz).astype(np.float32)
    n = s.get_inputs()[0].name
    for _ in range(10):
        s.run(None, {n: x})
    t = []
    for _ in range(runs):
        t0 = time.perf_counter(); s.run(None, {n: x}); t.append((time.perf_counter() - t0) * 1e3)
    return float(np.percentile(t, 50)), float(np.percentile(t, 95))


# ---------------------------------------------------------------- predictions
def predict(model_path, gt, imgsz):
    """Detections (COCO results with RLE) + per-image raw results for the teachers."""
    from pycocotools import mask as mu
    from ultralytics import YOLO
    model = YOLO(str(model_path), task="segment")
    dets, raw = [], {}
    for im in gt["images"]:
        bgr = T.imread(T.RAW / "test" / "images" / im["file_name"])
        r = model.predict(bgr, conf=0.01, imgsz=imgsz, retina_masks=True, max_det=100, verbose=False)[0]
        if r.masks is None:
            continue
        masks = r.masks.data.cpu().numpy() > 0.5
        boxes, cls, conf = r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int), r.boxes.conf.cpu().numpy()
        raw[im["id"]] = (bgr, boxes, cls, conf, masks)
        for k in range(len(boxes)):
            dets.append(to_det(im["id"], cls[k], conf[k], masks[k], boxes[k], mu))
    return dets, raw


def to_det(image_id, c, score, mask, box, mu):
    rle = mu.encode(np.asfortranarray(mask.astype(np.uint8))); rle["counts"] = rle["counts"].decode()
    x1, y1, x2, y2 = [float(v) for v in box]
    return {"image_id": image_id, "category_id": int(c), "score": float(score), "segmentation": rle,
            "bbox": [x1, y1, x2 - x1, y2 - y1]}


# ---------------------------------------------------------------- foundation teachers
_SAM = _DINO = _PROBE = None


def sam2_masks(bgr, boxes):
    global _SAM
    from ultralytics import SAM
    if _SAM is None:
        _SAM = SAM(str(SAM_W))
    r = _SAM(bgr, bboxes=boxes.tolist(), verbose=False)[0]
    return r.masks.data.cpu().numpy() > 0.5


def dino_embed(crops):
    import torch
    global _DINO
    if _DINO is None:
        _DINO = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", trust_repo=True).eval()
    mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
    out = []
    import cv2
    for i in range(0, len(crops), 32):
        b = [((cv2.resize(c[:, :, ::-1], (224, 224)) / 255.0 - mean) / std).transpose(2, 0, 1) for c in crops[i:i + 32]]
        with torch.no_grad():
            out.append(_DINO(torch.tensor(np.stack(b), dtype=torch.float32)).numpy())
    f = np.concatenate(out)
    return f / np.linalg.norm(f, axis=1, keepdims=True)


def crop(bgr, box, pad=0.1):
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = box; dx, dy = (x2 - x1) * pad, (y2 - y1) * pad
    x1, y1 = int(max(0, x1 - dx)), int(max(0, y1 - dy)); x2, y2 = int(min(w, x2 + dx)), int(min(h, y2 + dy))
    return bgr[y1:max(y2, y1 + 2), x1:max(x2, x1 + 2)]


def dino_probe(per_class=150, seed=0):
    """Linear probe on DINOv2 features of ground-truth crops from the OFFICIAL TRAIN split (balanced per class).
    The never-seen test images have no copy in that split, so nothing leaks."""
    global _PROBE
    if _PROBE is not None:
        return _PROBE
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(seed)
    items = {c: [] for c in range(7)}
    for lab in sorted((T.RAW / "train" / "labels").glob("*.txt")):
        for line in lab.read_text().splitlines():
            v = line.split()
            if len(v) >= 7:
                items[int(v[0])].append((lab.stem, np.array(v[1:], float).reshape(-1, 2)))
    crops, ys = [], []
    for c, lst in items.items():
        for j in rng.choice(len(lst), min(per_class, len(lst)), replace=False):
            stem, poly = lst[j]
            img = next((p for p in (T.RAW / "train" / "images").glob(stem + ".*")), None)
            bgr = T.imread(img) if img else None
            if bgr is None:
                continue
            h, w = bgr.shape[:2]
            box = [poly[:, 0].min() * w, poly[:, 1].min() * h, poly[:, 0].max() * w, poly[:, 1].max() * h]
            crops.append(crop(bgr, box)); ys.append(c)
    X = dino_embed(crops)
    _PROBE = LogisticRegression(max_iter=2000, C=2.0, class_weight="balanced").fit(X, ys)
    return _PROBE


def apply_teachers(raw, teacher, gt):
    from pycocotools import mask as mu
    use_sam, use_dino = "sam2" in teacher, "dinov2" in teacher
    probe = dino_probe() if use_dino else None
    dets, t_img = [], []
    for im in gt["images"]:
        if im["id"] not in raw:
            continue
        bgr, boxes, cls, conf, masks = raw[im["id"]]
        masks, cls, conf = masks.copy(), cls.copy(), conf.copy()
        k = min(TOPK, len(boxes)); t0 = time.perf_counter()
        if use_sam and k:
            sm = sam2_masks(bgr, boxes[:k])
            for i in range(k):
                if sm[i].sum() > 0:
                    masks[i] = sm[i]
        if use_dino and k:
            p = probe.predict_proba(dino_embed([crop(bgr, b) for b in boxes[:k]]))
            for i in range(k):
                mix = ALPHA * p[i]; mix[cls[i]] += 1 - ALPHA
                cls[i] = int(mix.argmax()); conf[i] = float(conf[i] * mix.max())
        t_img.append((time.perf_counter() - t0) * 1e3)
        for i in range(len(boxes)):
            dets.append(to_det(im["id"], cls[i], conf[i], masks[i], boxes[i], mu))
    return dets, float(np.median(t_img))


# ---------------------------------------------------------------- run
def run_experiment(e, gt, names, cache):
    t0 = time.time()
    onnx = onnx_for(e["ckpt"], e["imgsz"], e["precision"])
    p50, p95 = latency(onnx, e["imgsz"])
    src = CKPT[e["ckpt"]] if e["precision"] == "fp32" else onnx   # FP32 ONNX export is lossless (checked in P5)
    key = (e["ckpt"], e["imgsz"], e["precision"])
    if key not in cache:
        cache[key] = predict(src, gt, e["imgsz"])
    dets, raw = cache[key]
    teacher_ms = 0.0
    if e["teacher"] != "none":
        dets, teacher_ms = apply_teachers(raw, e["teacher"], gt)
    m = T.coco_scores(gt, dets, names, "segm")
    mi, _ = miou(gt, dets, CONF_MIOU)
    ck = json.loads(json.dumps(__import__("eval_unseen").checkpoint_info(CKPT[e["ckpt"]]), default=str))
    return {**e, "seed": ck.get("seed"), "train_epochs": ck.get("epochs_done"), "copy_paste": ck.get("copy_paste"),
            "mask_map50_95": m["mAP50-95"], "mask_map50": m["mAP50"], "miou": mi,
            "per_class_ap": {c: v["AP50-95"] for c, v in m["per_class"].items()},
            "latency_p50_ms": p50 + teacher_ms, "latency_p95_ms": p95 + teacher_ms, "teacher_ms": teacher_ms,
            "model_mb": round(onnx.stat().st_size / 2 ** 20, 1), "onnx": onnx.name,
            "test_images": len(gt["images"]), "duration_s": round(time.time() - t0, 1),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "versions": versions()}


def load_log():
    return [json.loads(l) for l in LOG.read_text(encoding="utf-8").splitlines()] if LOG.exists() else []


# ---------------------------------------------------------------- reporting
def pareto(rows, energy):
    keys = [("mask_map50_95", 1), ("latency_p50_ms", -1)] + ([("j_per_image", -1)] if energy else [])
    def dom(a, b):
        ge = all(sgn * (a[k] - b[k]) >= 0 for k, sgn in keys)
        return ge and any(sgn * (a[k] - b[k]) > 0 for k, sgn in keys)
    return [r for r in rows if not any(dom(o, r) for o in rows if o is not r)]


def report():
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = load_log()
    en_file = OUT / "energy_measurements.json"
    energy = json.loads(en_file.read_text()) if en_file.exists() else {}
    for r in rows:
        r["j_per_image"] = energy.get(r["id"], {}).get("j_per_image")
    has_energy = bool(rows) and all(r["j_per_image"] is not None for r in rows)
    front = {r["id"] for r in pareto(rows, has_energy)}
    for r in rows:
        r["pareto"] = r["id"] in front

    seeds = [r for r in rows if r["group"] == "seeds" and "baseline" in r["ckpt"]]
    allseeds = [r for r in rows if r["group"] == "seeds"]
    stats = {}
    for name, grp in (("baseline", seeds), ("all_640_runs", allseeds)):
        for k in ("mask_map50_95", "mask_map50", "miou"):
            v = np.array([r[k] for r in grp])
            stats[f"{name}_{k}"] = {"n": len(v), "mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else None,
                                    "runs": v.round(4).tolist()}
    # step 6 - decision: most accurate Pareto model whose p95 meets the board budget (challenge scale,
    # smartphone / single-board category: p95 < 150 ms = 4 pts, 150-500 ms = 2 pts). Laptop-CPU latency is a proxy
    # until the phone measurement replaces it.
    decision = {}
    for budget in (150, 500):
        ok = [r for r in rows if r["pareto"] and r["latency_p95_ms"] < budget]
        best = max(ok, key=lambda r: r["mask_map50_95"]) if ok else None
        decision[f"p95_below_{budget}ms"] = best and {"id": best["id"], "mask_map50_95": best["mask_map50_95"],
                                                      "latency_p95_ms": best["latency_p95_ms"]}
    json.dump({"experiments": rows, "pareto_front": sorted(front), "seed_stats": stats, "decision": decision},
              open(OUT / "summary.json", "w"), indent=2)

    # ablation table (markdown + csv)
    base = next(r for r in rows if r["id"] == "seed_s42_p3")
    order = ["seed_s42_baseline", "seed_s123_baseline", "seed_s42_p3", "p3_640_sam2", "p3_640_dinov2", "p3_640_sam2+dinov2",
             "p3_640_int8", "p3_512_fp32", "p3_416_fp32", "p3_320_fp32", "p3_320_int8"]
    lines = ["| Experiment | Size | Precision | Teacher | Mask mAP50-95 | Δ vs P3 student | mAP50 | mIoU | p50 ms (CPU) | p95 ms | MB | Pareto |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    csv = ["id,imgsz,precision,teacher,mask_map50_95,delta_pts,mask_map50,miou,p50_ms,p95_ms,model_mb,pareto"]
    for i in order:
        r = next((x for x in rows if x["id"] == i), None)
        if not r:
            continue
        d = 100 * (r["mask_map50_95"] - base["mask_map50_95"])
        lines.append(f"| {i} | {r['imgsz']} | {r['precision']} | {r['teacher']} | {r['mask_map50_95']:.3f} | {d:+.1f} | "
                     f"{r['mask_map50']:.3f} | {r['miou']:.3f} | {r['latency_p50_ms']:.0f} | {r['latency_p95_ms']:.0f} | {r['model_mb']} | {'★' if r['pareto'] else ''} |")
        csv.append(f"{i},{r['imgsz']},{r['precision']},{r['teacher']},{r['mask_map50_95']:.4f},{d:+.2f},{r['mask_map50']:.4f},"
                   f"{r['miou']:.4f},{r['latency_p50_ms']:.1f},{r['latency_p95_ms']:.1f},{r['model_mb']},{int(r['pareto'])}")
    s = stats["baseline_mask_map50_95"]
    lines.append(f"\nBaseline seeds: {s['runs']} → mean {s['mean']:.3f} ± {s['std']:.3f} (n = {s['n']}). "
                 f"All 640 px runs: mean {stats['all_640_runs_mask_map50_95']['mean']:.3f} ± {stats['all_640_runs_mask_map50_95']['std']:.3f} (n = 3).")
    (OUT / "ablation.md").write_text("\n".join(lines), encoding="utf-8")
    (OUT / "ablation.csv").write_text("\n".join(csv), encoding="utf-8")

    # Pareto figure: accuracy vs latency (log x); colour = energy if measured
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=200)
    grpcol = {"seeds": "#257de0", "resolution": "#f47230", "precision": "#00b894", "teachers": "#6a4ce2"}
    for g, c in grpcol.items():
        pts = [r for r in rows if r["group"] == g]
        ax.scatter([r["latency_p50_ms"] for r in pts], [r["mask_map50_95"] for r in pts], s=60, color=c,
                   edgecolor="white", linewidth=1.5, zorder=3, label=g)
    fr = sorted([r for r in rows if r["pareto"]], key=lambda r: r["latency_p50_ms"])
    ax.plot([r["latency_p50_ms"] for r in fr], [r["mask_map50_95"] for r in fr], "--", color="#3E5560", lw=1.2, zorder=2,
            label="Pareto front")
    for r in rows:
        dy = -9 if r["id"] == "seed_s42_p3" else 3
        ax.annotate(r["id"].replace("seed_", "").replace("p3_", "P3 "), (r["latency_p50_ms"], r["mask_map50_95"]),
                    xytext=(5, dy), textcoords="offset points", fontsize=6.5, color="#333")
    ax.set_xscale("log"); ax.set_xlabel("Latency p50 per image, laptop CPU (ms, log scale)")
    ax.set_ylabel("Mask mAP50-95, 95 never-seen images")
    ax.grid(alpha=0.25, lw=0.6); ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Accuracy–latency Pareto front (energy: " + ("measured" if has_energy else "pending USB-meter measurement") + ")",
                 fontsize=9, loc="left")
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout(); fig.savefig(OUT / "pareto.png"); plt.close(fig)
    workflow_png()
    print("\n".join(lines)); print(f"\nPareto front: {sorted(front)}\nDecision: {json.dumps(decision)}\nsaved -> {OUT}")


def workflow_png():
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    steps = [("1 · Search space", "checkpoints (seeds) × input size × precision × foundation teacher"),
             ("2 · Launch experiment", "export ONNX · quantise INT8 · predict 95 never-seen images · apply SAM 2 / DINOv2"),
             ("3 · Measure", "pycocotools mask mAP, mIoU · ONNX Runtime p50/p95 · model size · energy (USB meter file)"),
             ("4 · Log", "experiments.jsonl: parameters, seed, versions, timestamps (resumable)"),
             ("5 · Analyse", "seed mean ± std · ablation table · non-dominated (Pareto) set"),
             ("6 · Decide", "pick the deployment model on the front for the board's FPS / p95 budget")]
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=200); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, len(steps) * 1.3)
    for i, (t, d) in enumerate(steps):
        y = (len(steps) - 1 - i) * 1.3 + 0.15
        ax.add_patch(FancyBboxPatch((0.2, y), 9.6, 0.95, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    facecolor="#0B3D4F" if i % 2 == 0 else "#137A5A", edgecolor="none"))
        ax.text(0.45, y + 0.62, t, color="white", fontsize=9, fontweight="bold", va="center")
        ax.text(0.45, y + 0.28, d, color="#E8F1EE", fontsize=7.2, va="center")
        if i < len(steps) - 1:
            ax.annotate("", xy=(5, y - 0.33), xytext=(5, y + 0.02), arrowprops=dict(arrowstyle="-|>", color="#3E5560", lw=1.2))
    ax.text(9.8, 0.02, "src/automl_agent/agent.py", fontsize=6.5, color="#3E5560", ha="right")
    fig.tight_layout(); fig.savefig(OUT / "workflow.png"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", action="store_true", help="only rebuild tables/figures from the log")
    ap.add_argument("--only", nargs="*", help="experiment ids to run")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not a.report:
        gt = json.load(open(T.REPORT / "unseen_coco_gt.json")); names = T.class_names(T.RAW)
        done = {r["id"] for r in load_log()}
        cache = {}
        for e in search_space():
            if e["id"] in done or (a.only and e["id"] not in a.only):
                continue
            print(f"[agent] launching {e['id']} …", flush=True)
            r = run_experiment(e, gt, names, cache)
            with open(LOG, "a", encoding="utf-8") as f:
                f.write(json.dumps(r) + "\n")
            print(f"[agent] {e['id']}: mask mAP50-95 {r['mask_map50_95']:.3f} · mIoU {r['miou']:.3f} · "
                  f"p50 {r['latency_p50_ms']:.0f} ms · {r['duration_s']} s", flush=True)
    report()


if __name__ == "__main__":
    main()
