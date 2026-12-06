"""Measured CPU benchmark of an exported YOLO-seg ONNX model (FP32 and dynamic INT8):
latency p50/p95 over N runs at 640x640, process RAM, model size, and mask mAP on the never-seen set.

    python src/computer_vision/benchmark_cpu.py path/to/best.onnx --runs 200
Power and temperature are NOT measured here (needs a USB power meter / board sensors).
"""
import argparse, json, os, platform, sys, time
from pathlib import Path
import numpy as np, psutil, onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "models" / "roboflow")); sys.path.insert(0, str(ROOT / "src" / "computer_vision"))
import test_rfdetr as T
from eval_unseen import yolo_dets


def bench(path, runs, threads):
    so = ort.SessionOptions(); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = threads
    rss0 = psutil.Process().memory_info().rss
    s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    x = np.random.rand(1, 3, 640, 640).astype(np.float32); name = s.get_inputs()[0].name
    for _ in range(10): s.run(None, {name: x})
    lat = []
    for _ in range(runs):
        t = time.perf_counter(); s.run(None, {name: x}); lat.append((time.perf_counter() - t) * 1000)
    lat = np.array(lat)
    return {"p50_ms": round(float(np.percentile(lat, 50)), 1), "p95_ms": round(float(np.percentile(lat, 95)), 1),
            "mean_ms": round(float(lat.mean()), 1), "fps": round(1000 / float(lat.mean()), 2),
            "ram_session_mb": round((psutil.Process().memory_info().rss - rss0) / 2**20, 1),
            "ram_process_mb": round(psutil.Process().memory_info().rss / 2**20, 1),
            "size_mb": round(os.path.getsize(path) / 2**20, 1)}


def accuracy(path):
    from ultralytics import YOLO
    gt = json.load(open(T.REPORT / "unseen_coco_gt.json"))
    dets = yolo_dets(YOLO(str(path), task="segment"), gt, 640)
    m = T.coco_scores(gt, dets, T.class_names(T.RAW), "segm")
    return {"never_seen_mask_mAP50_95": round(m["mAP50-95"], 4), "never_seen_mask_mAP50": round(m["mAP50"], 4)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("onnx"); ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--threads", type=int, default=0, help="0 = ONNX Runtime default (all cores)")
    a = ap.parse_args()
    src = Path(a.onnx); out_dir = ROOT / "reports" / "final_report"
    int8 = out_dir / "best_int8_dynamic.onnx"
    if not int8.exists():
        from onnxruntime.quantization import quantize_dynamic, QuantType
        from onnxruntime.quantization.shape_inference import quant_pre_process
        pre = out_dir / "best_pre.onnx"
        quant_pre_process(str(src), str(pre))
        quantize_dynamic(str(pre), str(int8), weight_type=QuantType.QUInt8)
        pre.unlink()
    res = {"hardware": f"{platform.processor()} ({os.cpu_count()} threads), Windows 10, laptop CPU (development machine, not the board)",
           "runtime": f"ONNX Runtime {ort.__version__} CPUExecutionProvider, batch 1, 1x3x640x640, model only (no pre/post-processing)",
           "runs": a.runs}
    for tag, p in [("fp32", src), ("int8_dynamic", int8)]:
        r = bench(p, a.runs, a.threads); r.update(accuracy(p)); res[tag] = r; print(tag, r)
    json.dump(res, open(out_dir / "p5_cpu_benchmark.json", "w"), indent=2)
