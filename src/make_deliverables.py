"""Build the single compressed deliverables folder required by the challenge (section 7):
model (.pt + .onnx), code, parameters and versions file, PDF report, AI-agent workflow diagram,
results of the training runs (seeds) on the never-seen test set, accuracy-latency(-energy) curve, predictions.

    python src/make_deliverables.py   ->  reports/Rombatakaya_deliverables.zip
"""
from __future__ import annotations

import json, platform, zipfile
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
M = ROOT / "models"
P3 = M / "00_ALL_P3_FOUNDATION_FILES-20261206T041209Z-1-001/00_ALL_P3_FOUNDATION_FILES"
CKPT = {"s42_baseline": M / "00_ALL_BASELINE_FILES-20261206T031835Z-1-001/00_ALL_BASELINE_FILES/best.pt",
        "s123_baseline": M / "00_SEED123_AND_ROBOFLOW-20261206T031838Z-1-001/00_SEED123_AND_ROBOFLOW/best.pt",
        "s42_p3_submitted": P3 / "best.pt"}

FILES = {  # archive path -> source
    "model/rombatakaya_yolo11s_seg.pt": P3 / "best.pt",
    "model/rombatakaya_yolo11s_seg.onnx": P3 / "best.onnx",
    "predictions/Rombatakaya_predictions.json": ROOT / "reports/submission/Rombatakaya_predictions.json",
    "predictions/Rombatakaya_image_ids.json": ROOT / "reports/submission/Rombatakaya_image_ids.json",
    "report/Rombatakaya_report.pdf": ROOT / "reports/final_report/report.pdf",
    "agent/workflow_diagram.png": ROOT / "reports/automl/workflow.png",
    "agent/pareto_accuracy_latency_energy.png": ROOT / "reports/automl/pareto.png",
    "agent/ablation.csv": ROOT / "reports/automl/ablation.csv",
    "agent/ablation.md": ROOT / "reports/automl/ablation.md",
    "agent/experiments.jsonl": ROOT / "reports/automl/experiments.jsonl",
    "agent/summary.json": ROOT / "reports/automl/summary.json",
    "results/Rombatakaya_2_seeds_test_results.csv": ROOT / "reports/submission/Rombatakaya_2_seeds_test_results.csv",
    "results/seed_runs_never_seen.csv": ROOT / "reports/final_report/results_never_seen.csv",
    "results/seed_runs_never_seen.json": ROOT / "reports/final_report/results_never_seen.json",
    "results/p5_cpu_benchmark.json": ROOT / "reports/final_report/p5_cpu_benchmark.json",
    "results/never_seen_coco_gt.json": ROOT / "reports/p2_rfdetr_eval/unseen_coco_gt.json",
    "uav_simulation/mission_map.jpg": ROOT / "reports/uav_sim/mission_map.jpg",
    "uav_simulation/mission_flight.mp4": ROOT / "reports/uav_sim/mission_flight.mp4",
    "uav_simulation/mission_report.json": ROOT / "reports/uav_sim/mission_report.json",
    "pitch/pitch_script.md": ROOT / "reports/final_report/pitch_script_and_claude_prompt.md",
}
CODE_DIRS = ["src/computer_vision", "src/automl_agent", "src/uav_sim", "models/roboflow/test_rfdetr.py", "notebooks",
             "deploy/smartphone/index.html", "deploy/smartphone/app.js", "deploy/smartphone/style.css",
             "deploy/smartphone/serve.py", "deploy/smartphone/README.md", "src/make_deliverables.py"]
TEAM_SCRIPTS = ["run_p4_test_submission.py", "benchmark_p5_embedded.py", "run_p6_eco_agent.py", "evaluate_metrics.py", "test_p3.py"]
PKGS = ["ultralytics", "torch", "onnx", "onnxruntime", "pycocotools", "opencv-python", "numpy", "scikit-learn",
        "rfdetr", "supervision", "matplotlib", "fastapi"]


def train_params():
    import torch
    out = {}
    for k, p in CKPT.items():
        ck = torch.load(p, map_location="cpu", weights_only=False)
        a = ck.get("train_args", {})
        keep = ["model", "data", "epochs", "patience", "batch", "imgsz", "optimizer", "lr0", "lrf", "momentum", "weight_decay",
                "cos_lr", "warmup_epochs", "seed", "deterministic", "copy_paste", "mixup", "mosaic", "fliplr", "flipud",
                "hsv_h", "hsv_s", "hsv_v", "degrees", "scale", "translate", "close_mosaic", "amp"]
        out[k] = {"train_args": {x: a.get(x) for x in keep if x in a},
                  "epochs_done": len((ck.get("train_results") or {}).get("epoch", [])),
                  "ultralytics_version_at_training": ck.get("version")}
    return out


def versions():
    v = {"python": platform.python_version(), "os": platform.platform()}
    for p in PKGS:
        try:
            v[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    return v


def main():
    dst = ROOT / "reports" / "Rombatakaya_deliverables.zip"
    params = {"team": "Rombatakaya", "members": ["Yasmine Zghal", "Khaled Cheniour", "Mohamed Amar"],
              "challenge": "GREENATHON 1.0 - Coastal-FoundationSeg",
              "final_model": "YOLO11s-seg, P3 run (seed 42), 640x640, ONNX opset 18 FP32",
              "inference": {"imgsz": 640, "score_threshold_submission": 0.001, "max_det": 100, "nms_iou": 0.7,
                            "mask": "retina masks, sigmoid > 0.5, RLE"},
              "training_runs": train_params(),
              "teachers_measured": {"SAM 2": "sam2.1_t.pt (Ultralytics), box prompts, top-30 detections per image",
                                    "DINOv2": "dinov2_vits14 (torch hub), logistic-regression probe on 1,050 train crops, alpha 0.5"},
              "evaluation": "95 never-seen official test images (310 objects), pycocotools segm, maxDets 100",
              "versions_evaluation_machine": versions()}
    missing = [str(s) for s in FILES.values() if not s.exists()]
    if missing:
        print("missing (skipped):", *missing, sep="\n  ")
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("parameters_and_versions.json", json.dumps(params, indent=2, default=str))
        for arc, src in FILES.items():
            if src.exists():
                z.write(src, arc)
        for c in CODE_DIRS:
            p = ROOT / c
            for f in ([p] if p.is_file() else sorted(p.rglob("*"))):
                if f.is_file() and "__pycache__" not in f.parts and f.suffix not in {".pt", ".onnx", ".zip"}:
                    z.write(f, "code/" + f.relative_to(ROOT).as_posix())
        for s in TEAM_SCRIPTS:
            if (P3 / s).exists():
                z.write(P3 / s, f"code/team_scripts/{s}")
        z.writestr("README.txt", README)
    print(f"{dst}  ({dst.stat().st_size / 2**20:.1f} MB)")


README = """Team Rombatakaya - GREENATHON 1.0, Coastal-FoundationSeg
Yasmine Zghal, Khaled Cheniour, Mohamed Amar

model/        final model: YOLO11s-seg P3 run (.pt and .onnx, 640x640, FP32)
predictions/  Rombatakaya_predictions.json - COCO results with RLE masks (score >= 0.001, max 100 / image)
              Rombatakaya_image_ids.json   - image_id <-> file name and category_id <-> class name
report/       PDF report (10 pages)
agent/        P6 AutoML scientific agent: workflow diagram, Pareto curve, ablation table, experiment log
results/      Rombatakaya_2_seeds_test_results.csv = the 2 seeds (42, 123) on the test set, mean and std;
              all training runs on the 95 never-seen test images, CPU benchmark, ground truth used
uav_simulation/ bonus: simulated drone mission (map, flight video, telemetry and results)
code/         all code (evaluation, agent, smartphone app, notebooks, team scripts)
parameters_and_versions.json  training hyper-parameters of every run, inference settings, package versions

Regenerate the predictions for another test folder (image_id taken from the organisers' COCO file):
    python code/src/computer_vision/make_submission.py <test_images_dir> --gt <annotations.coco.json>
"""

if __name__ == "__main__":
    main()
