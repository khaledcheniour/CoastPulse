# Team Rombatakaya: Claude prompt (PowerPoint) and 5-minute pitch script

---

## Part 1. Prompt to paste into Claude to generate the .pptx

Copy everything between the lines. Attach these 2 images to the message if you can:
`reports/final_report/fig/model_comparison.png` (results chart) and a phone screenshot of the app.

---

Create a 10-slide PowerPoint presentation (.pptx, 16:9) for a 5-minute hackathon pitch to a jury, with speaker notes on every slide.

**Context.** GREENATHON 1.0, challenge “Coastal-FoundationSeg” (ENSIT, Tunis, 6 December 2026). Team Rombatakaya: Yasmine Zghal, Khaled Cheniour, Mohamed Amar. Task: segment 7 classes of coastal litter (Cardboard, Fabrics, Glass, Metal, Other, Plastic, Wood) in 640 × 640 drone images of the Tunisian coast (TUN-MED-MAR-UAV-LITTER dataset, 9,539 images), with a model light enough for an embedded device. We deployed on a smartphone.

**Design.** Coastal palette: deep sea #0B3D4F (dark slides), sand #F6F2EA (light slides), second light tone #ECE5D6, green accent #137A5A, gold #F4D58D for small labels on dark slides. Headings in Space Grotesk (fallback Arial), body in Inter (fallback Arial). One idea per slide, big numbers instead of bullet lists, generous margins, minimum text size 18 pt. Small uppercase label above each title (accent colour). No stock photos, no clip art.

**Slides (use these exact numbers; do not invent any other figure):**

1. **Cover** (dark). Label: “GREENATHON 1.0 · Coastal-FoundationSeg”. Title: “Seeing litter on our coast”. Subtitle: “Drone-image segmentation of 7 litter classes, honest evaluation, running on a smartphone.” Bottom: team name, 3 names, “ENSIT, Tunis · 6 December 2026”.
2. **The problem** (light). Title: “A drone films a beach in minutes. Finding every piece of litter in those images takes people hours.” Three cards: Segment (outline each object and name its material) · Stay light (runs on the device in the field) · Act (turn masks into a cleaning plan).
3. **P1 · Data** (second light tone). Title: “93 % of the official test images were already in training”. Three big numbers: “1,345 of 1,440 test images have a copy in train (re-exports, flips, ±15° rotations)” · “95 truly never-seen images (310 objects) = our honest test set” · “9.6 → 2.2 class imbalance after oversampling rare classes (mandatory balancing)”. Footer: “Perceptual hashing (dHash 256 bits) under 8 flips/rotations and ±25° tilts.”
4. **P2 · Pipeline** (light). Title: “One light model, from drone tile to phone”. Four boxes joined by arrows: Drone tile (640 × 640, nadir view) → YOLO11s-seg (10.1 M parameters, 33.2 GFLOPs, balanced data) → 95 never-seen images (COCO mask mAP, mIoU) → ONNX → phone (on-device, WebGPU or CPU). Line under it: “Why YOLO11s: native mask head, ONNX export, fast enough for a phone. YOLO11n lost 6.5 mAP points; RF-DETR was 3.3× heavier and less accurate.”
5. **P4 · Results** (light). Title: “0.723 mask mAP50-95, and we know it is real”. Left: big “0.723” (“± 0.005, mean of 2 seeds”) and “0.779” (“mIoU · mask mAP50 0.875”). Right: the attached chart model_comparison.png. Footer: “95 never-seen images, 310 objects · pycocotools · blue = never-seen, orange = copies of training images (≈ 10 points higher)”.
6. **P3 · Foundation models** (second light tone). Title: “A DINOv2 detector did not beat our balanced YOLO, yet”. Table (columns: Configuration | Params | Mask mAP50-95 | vs. baseline): YOLO11s-seg balanced, 2 seeds | 10.1 M | 0.723 ± 0.005 | baseline (highlight this row) · + copy-paste, 30 epochs | 10.1 M | 0.725 | +0.2 pt, within noise · RF-DETR-Seg Small, DINOv2 backbone | 33.4 M | 0.598 | −12.5 pt · YOLO11n-seg | 2.9 M | 0.658 | −6.5 pt. Note: “RF-DETR was trained on the unbalanced official split at 384 px, so the comparison is not controlled. Our SAM 2 refinement step changed 0 images; making it work and distilling DINOv2 into YOLO is the next step.”
7. **P5 · Smartphone** (dark). Left: phone frame with the app screenshot. Title: “The model runs on the phone, not on a server”. Text: “ONNX Runtime Web in Chrome: phone GPU (WebGPU) or all CPU cores. A self-test falls back to the CPU if the GPU computes wrong values.” Two numbers: “[__] FPS on the phone at 640 × 640, p95 [__] ms” (leave the brackets) and “10.2 MB INT8 model, −1.8 mAP points vs. FP32”. Note: “Laptop CPU reference: 142 ms p50, 162 ms p95.”
8. **From masks to action** (light). Title: “Coastal-EcoAgent turns detections into a cleaning plan”. Three cards: Perceive (count and measure masks per class and frame) · Reason (estimate mass, marine toxicity, recyclability) · Decide (alert level, crew, vehicle, 5 most hazardous frames). Three numbers: “412 objects in 179 test frames, 50 % plastic” · “≈ 56 kg estimated, 77 % recyclable” · “< 24 h critical alert: 10 agents, beach screener”. Footer: “Mass and toxicity per item are expert assumptions, not measurements · frames not yet geo-referenced.”
9. **Live demo** (green #137A5A background, light text). Title: “On the phone, in airplane mode”. Three cards: 1 · Analyse (drone tile: masks, classes, EcoAgent alert) · 2 · Live camera (litter seen from above, segmented frame by frame) · 3 · Benchmark (100 runs at 640 × 640: p50, p95, FPS).
10. **Limits and next steps** (dark). Title: “What we would do with one more week”. Two columns. Limits: only 95 never-seen images (Metal has 9 objects) · 2 seeds (challenge asks 3 to 5) · drone views only. Next: SAM 2 mask refinement then retrain · distil DINOv2 features into YOLO11s · geo-tag frames for the CoastPulse map. Bottom: “Thank you · Team Rombatakaya”, the 3 names, “Questions?”.

Put the spoken text of Part 2 of this file into the speaker notes of each slide.

---

## Part 2. Pitch script (5 minutes ≈ 650 words)

Speakers are a suggestion: change the split as you like. Times are cumulative.

**Slide 1 · Cover (0:00, Khaled, 20 s)**
“Good afternoon. We are team Rombatakaya: Yasmine, Mohamed and Khaled. Our project segments litter on the Tunisian coast from drone images, and it runs on this phone, which I'll show you live in a few minutes.”

**Slide 2 · Problem (0:20, Khaled, 25 s)**
“A drone can film a beach in minutes. But someone then has to find every bottle, every bag, every piece of wood in thousands of images. We wanted a model that outlines each object, names its material among seven classes, is light enough for the field, and turns its output into a cleaning decision.”

**Slide 3 · Data (0:45, Yasmine, 45 s)**
“Our first finding came from the data, not the model. The Roboflow export is already augmented about three times. By comparing image fingerprints, even after flips and small rotations, we found that 93 % of the official test images, 1,345 of 1,440, have a copy in the training set. Any score measured on them is inflated by about ten points. So we kept only the 95 images that have no copy anywhere: 310 objects. That's our honest test set. And because balancing is mandatory, we oversampled rare classes: the imbalance went from 9.6 to 2.2.”

**Slide 4 · Pipeline (1:30, Mohamed, 30 s)**
“Our pipeline uses one model end to end. YOLO11s-seg: 10 million parameters, a native mask head, an easy export to ONNX. We tested a smaller YOLO11n, which lost 6.5 points, and RF-DETR, which is more than three times heavier. The same file goes from training to evaluation to the phone.”

**Slide 5 · Results (2:00, Mohamed, 35 s)**
“On never-seen images, we reach 0.723 mask mAP50-95, plus or minus 0.005 over two seeds, and an mIoU of 0.78. The blue dots are never-seen images; the orange dots are what a leaking test set would have told us: around 0.82. We prefer to show you the blue number. Glass and Plastic are above 0.83; ‘Other’, the catch-all class, is the hardest.”

**Slide 6 · Foundation models (2:35, Yasmine, 30 s)**
“For the foundation-model part, we fine-tuned RF-DETR with a DINOv2 backbone. It scored 0.598, but under different conditions: the unbalanced split and 384 pixels, so it's not a fair duel. Our SAM 2 refinement step ran but didn't change any label. We're telling you this plainly: no significant foundation-model gain yet, and we know exactly what to fix next.”

**Slide 7 · Smartphone (3:05, Khaled, 25 s)**
“For the embedded part we chose a smartphone. The model runs inside the phone's browser, on its GPU or on all its CPU cores, with no server. Measured this morning: [__] frames per second at 640 by 640, p95 [__] milliseconds. An INT8 version is 10 megabytes for only 1.8 points less.”

**Slide 8 · EcoAgent (3:30, Mohamed, 25 s)**
“Detection alone doesn't clean a beach. Our EcoAgent reads the masks, estimates mass, toxicity and recyclability, and proposes a plan. On 179 test frames: 412 objects, about 56 kilograms, a critical alert, with a crew of ten and a beach screener. The weights are assumptions we would calibrate with the municipality.”

**Slide 9 · Live demo (3:55, Khaled on the phone, 50 s)**
“The phone is in airplane mode.”
1. Analyse tab → tap the first drone thumbnail → “7 objects: plastic, wood, fabrics, with the EcoAgent alert.”
2. Live camera → point down at the litter on the table → “segmented frame by frame, here's the FPS.”
3. Benchmark tab → show the results already run → “p50, p95, FPS, all measured on the phone.”

*Plan B if anything fails: show slide 7's screenshot and say “here's the same screen from our test run.”*

**Slide 10 · Limits and next steps (4:45, Yasmine, 15 s)**
“Our limits: a small clean test set and two seeds. Next: SAM 2 mask refinement, distilling DINOv2 into YOLO, and geo-tagging frames for our CoastPulse map. Thank you, we're happy to take your questions.”

### Likely jury questions (short answers)
- **Why not the official test split?** 93 % of it has copies in training; scores on it are ≈ 10 points too high.
- **Why is RF-DETR lower if DINOv2 generalises better?** Different training conditions (unbalanced split, 384 px, leaking validation for early stopping); not a controlled comparison.
- **Where is the foundation-model gain?** Not significant yet (+0.2 pt within the 0.5 pt seed noise). SAM 2 refinement is the next step.
- **Is it really on-device?** Yes: ONNX Runtime Web runs in the phone's browser; airplane mode during the demo proves it.
- **Energy?** Measured with the USB power meter at the board session: [__] W, [__] J/image.

---

## Part 3. Prepared answers for the jury (ablation, seeds, epochs, test results)

All numbers: mask mAP50-95 on the 95 never-seen test images (310 objects), pycocotools.

### 1. "Explain your ablation table. Why is the baseline your best model?"
**Short answer (20 s):** "Our agent ran 11 experiments. Nothing beat the plain balanced YOLO11s by more than the noise between
two training runs, which is 0.9 point. So we kept the simplest model: fewer moving parts, same accuracy, same speed."

**Numbers to quote if asked:**
| Change vs. baseline (0.723 ± 0.005) | Score | Effect | Verdict |
|---|---|---|---|
| + copy-paste, mixup, 30 epochs (P3) | 0.725 | +0.2 pt, below noise | tie, so this is the model in the app |
| + SAM 2 re-draws the masks | 0.604 | −12.1 pt, 13× slower | rejected |
| + DINOv2 re-scores the classes | 0.713 | −1.2 pt, 1.7× slower | rejected |
| RF-DETR-Seg (DINOv2 backbone, 33 M params) | 0.598 | −12.5 pt, 3.3× heavier | rejected |
| YOLO11n (smaller model) | 0.658 | −6.5 pt | rejected |
| 416 px input | 0.679 | −4.6 pt, 2.4× faster | plan B for slow phones |
| INT8 | 0.707 | −1.8 pt, 3.8× smaller file | for boards with INT8 accelerators |

**Why SAM 2 hurts (likely follow-up):** "SAM 2 finds the same objects (mAP50 stays 0.873) but draws finer outlines than the
annotators' polygons. The metric compares with the polygons, so at strict IoU it loses. It is a label-style mismatch, not bad
segmentation. The right use is to clean the training labels, then retrain."

**Why "baseline" and "P3" both appear:** "Seed 42 baseline scores 0.727, P3 0.725: a 0.2-point gap, four times smaller than the
noise. Statistically they are the same model; we ship P3."

### 2. "Why only 2 seeds? The challenge asks for 3 to 5."
**Short answer (20 s):** "Compute budget. One training run takes about 4.4 hours on a Kaggle GPU. In 36 hours we chose to spend
the GPU time on two seeds plus three different experiments (P3, RF-DETR, YOLO11n) rather than on five copies of the same run.
If we count P3, we have three runs of the same architecture: 0.727, 0.720, 0.725, a spread of 0.7 point."

**Why it is still enough for our conclusions:** "Two seeds give us the size of the noise: σ = 0.5 point. Every effect we claim
is much larger: SAM 2 −12, 416 px −4.6, INT8 −1.8. The only effect smaller than the noise is P3 vs. baseline, and we call it a
tie, we do not claim a gain. With more time, 3 more seeds is the first thing we'd add."

### 3. "Why 25 epochs?"
**Short answer (20 s):** "We start from COCO-pretrained weights, so the model converges fast: validation mAP50 reached 0.948
by epoch 25. We used AdamW at a low learning rate (0.001) for stable fine-tuning, early-stopping patience 8, and mosaic off for
the last 10 epochs so the model finishes on realistic, non-mosaic images. 25 epochs fits one run in about 4.4 GPU hours."

**Evidence that more epochs would not change much:** "The P3 run trained 30 epochs with a cosine schedule: +0.2 point on
never-seen images, within noise."

**Be honest if they look at Fig. 4:** "The curves still rise slightly at epoch 25, so a longer run might gain a little. But
our validation set shares near-duplicates with training, so it overestimates. We judged by the never-seen test, where 30
epochs gave no significant gain."

### 4. "What are your results on the test set?"
**Short answer (25 s):** "On 95 test images that have no copy in training: mask mAP50-95 = 0.723 ± 0.005 over two seeds,
mask mAP50 = 0.875, mIoU = 0.779. Best classes: Glass 0.856 and Plastic 0.840. Hardest: 'Other' at 0.560, because it is a
catch-all class with very different objects."

**Why not the full official test split:** "93 % of the official test images (1,345 of 1,440) have a copy in training:
flipped or rotated. On those, the same model scores about 0.82: 10 points of 'free' accuracy from memorisation. We report the
honest number. The jury's predictions file is produced with the same model by `make_submission.py`."

| Seed | mask mAP50-95 | mask mAP50 | mIoU |
|---|---|---|---|
| 42 | 0.727 | 0.879 | 0.768 |
| 123 | 0.720 | 0.872 | 0.789 |
| **mean ± std** | **0.723 ± 0.005** | **0.875 ± 0.004** | **0.779 ± 0.015** |

File: `reports/submission/Rombatakaya_2_seeds_test_results.csv`.
