"""Collect every model's metrics on the never-seen subset into one table + the comparison figure.
    python src/computer_vision/build_results.py
"""
import csv, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path("reports/p2_rfdetr_eval"); OUT = Path("reports/final_report"); (OUT / "fig").mkdir(parents=True, exist_ok=True)
miou = json.load(open(R / "miou_unseen.json"))
rf = json.load(open(R / "metrics.json"))
rows = []
def add(key, label, family, params, seed, note, m, mi):
    u, l = m["unseen"], m["leaked"]
    rows.append({"key": key, "model": label, "family": family, "params_M": params, "seed": seed,
                 "unseen_mask_mAP50_95": u["mask"]["mAP50-95"], "unseen_mask_mAP50": u["mask"]["mAP50"],
                 "unseen_box_mAP50_95": u["box"]["mAP50-95"], "unseen_mIoU@0.25": mi,
                 "unseen_P@0.5": u["at_threshold"]["precision"], "unseen_R@0.5": u["at_threshold"]["recall"],
                 "leaked_mask_mAP50_95": l["mask"]["mAP50-95"], "note": note,
                 "per_class_AP50_95": {c: v["AP50-95"] for c, v in u["mask"]["per_class"].items()}})
for key, label, seed, note in [("yolo11s_s42_baseline", "YOLO11s-seg baseline", 42, "P2, balanced data"),
                               ("yolo11s_s123_baseline", "YOLO11s-seg baseline", 123, "P2, balanced data"),
                               ("yolo11s_s42_p3", "YOLO11s-seg P3 (copy-paste, +5 ep)", 42, "P3 run, SAM 2 refined 0 images")]:
    add(key, label, "1 - YOLO11", 10.08, seed, note, json.load(open(R / f"{key}_metrics.json")), miou[key]["mIoU"])
add("rfdetr_seg_small", "RF-DETR-Seg Small (Roboflow)", "8 - RF-DETR (DINOv2)", 33.41, 42,
    "official split, no balancing, 384 px", rf, miou["rfdetr_seg_small"]["mIoU"])
if (R / "model_yasm_metrics.json").exists():
    add("yolo11n_s3", "YOLO11n-seg (AdamW, stopped 68/100 ep)", "1 - YOLO11", 2.86, 3, "own split", json.load(open(R / "model_yasm_metrics.json")), float("nan"))

json.dump(rows, open(OUT / "results_never_seen.json", "w"), indent=2)
with open(OUT / "results_never_seen.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=[k for k in rows[0] if k != "per_class_AP50_95"], extrasaction="ignore")
    w.writeheader(); w.writerows(rows)

b = [r["unseen_mask_mAP50_95"] for r in rows if "baseline" in r["key"]]
print("baseline seeds:", b, "mean %.4f std %.4f" % (np.mean(b), np.std(b, ddof=1)))
bm = [r["unseen_mIoU@0.25"] for r in rows if "baseline" in r["key"]]
print("baseline mIoU mean %.4f std %.4f" % (np.mean(bm), np.std(bm, ddof=1)))
for r in rows: print(f"{r['model']:42s} s{r['seed']:<4} unseen {r['unseen_mask_mAP50_95']:.3f} mAP50 {r['unseen_mask_mAP50']:.3f} mIoU {r['unseen_mIoU@0.25']:.3f} P {r['unseen_P@0.5']:.3f} R {r['unseen_R@0.5']:.3f} | leaked {r['leaked_mask_mAP50_95']:.3f}")

# ---- dumbbell: never-seen vs leaked per model (palette slots 1 & 2)
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
fig, ax = plt.subplots(figsize=(8, 3.6), dpi=200)
order = sorted(rows, key=lambda r: r["unseen_mask_mAP50_95"])
for y, r in enumerate(order):
    u, l = r["unseen_mask_mAP50_95"], r["leaked_mask_mAP50_95"]
    ax.plot([u, l], [y, y], color="#c8c8c8", lw=2, zorder=1, solid_capstyle="round")
    ax.scatter([l], [y], s=70, color=ORANGE, zorder=3, edgecolor="white", linewidth=2)
    ax.scatter([u], [y], s=70, color=BLUE, zorder=3, edgecolor="white", linewidth=2)
    ax.text(u - 0.006, y, f"{u:.3f}", ha="right", va="center", color=INK, fontsize=9)
ax.set_yticks(range(len(order)), [f"{r['model']}  (seed {r['seed']})" for r in order], color=INK)
ax.set_xlim(0.5, 0.9); ax.set_xlabel("Mask mAP50-95", color=INK2)
ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color("#bdbdbd"); ax.tick_params(colors=INK2, length=0)
ax.scatter([], [], s=70, color=BLUE, label="never-seen (95 images)")
ax.scatter([], [], s=70, color=ORANGE, label="copy in official train (300 images)")
fig.legend(loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=9)
fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(OUT / "fig" / "model_comparison.png"); print("figure saved")
