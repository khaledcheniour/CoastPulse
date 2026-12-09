# Prompt to update the presentation (paste into Claude)

Attach the current presentation (.pptx) to the message. If Claude cannot read files on this computer, also attach the
images listed in the table at the end (all paths are on this laptop).

---

Update the attached PowerPoint presentation (16:9, 5-minute hackathon pitch, speaker notes on every slide) with the new
work below. Keep the existing design: deep sea #0B3D4F (dark slides), sand #F6F2EA (light slides), second light tone
#ECE5D6, green accent #137A5A, gold #F4D58D for small labels on dark slides, Space Grotesk headings, Inter body
(fallback Arial), one idea per slide, big numbers instead of bullet lists, minimum text size 18 pt, small uppercase
label above each title. Use only the numbers written here; do not invent any figure. Insert images from the paths
below when a slide asks for one (fit them inside the slide margins, keep their aspect ratio, no cropping of numbers).

Image folder: `C:\Users\User\Desktop\greenathon\CoastPulse\reports\final_report\fig\`

**Context.** GREENATHON 1.0, challenge "Coastal-FoundationSeg" (ENSIT, Tunis, 6 December 2026). Team Rombatakaya:
Yasmine Zghal, Khaled Cheniour, Mohamed Amar. YOLO11s-seg segments 7 classes of coastal litter in drone images and runs
on a smartphone. All scores are mask mAP50-95 on the 95 never-seen test images (310 objects).

## Final slide order (12 slides)

1. Cover: unchanged.
2. The problem: unchanged.
3. P1 · Data: unchanged. Optional image: `p1_leakage.png`.
4. P2 · Pipeline: unchanged.
5. P4 · Results: unchanged (image `model_comparison.png`).
6. **P3 · Foundation models (REPLACE the content).**
   Label "P3 · FOUNDATION MODELS". Title: "We measured SAM 2 and DINOv2 as teachers: they did not help".
   Table (columns: Configuration | Mask mAP50-95 | vs. P3 model | Speed on laptop CPU), highlight the first row:
   - P3 model (YOLO11s-seg, copy-paste + mixup) | 0.725 | reference | 138 ms
   - + SAM 2 re-draws the masks (box prompts) | 0.604 | −12.1 pt | 13× slower
   - + DINOv2 re-scores the classes (linear probe, 1,050 train crops) | 0.713 | −1.2 pt | 1.7× slower
   - + SAM 2 + DINOv2 | 0.591 | −13.4 pt | 13× slower
   - RF-DETR-Seg Small (DINOv2 backbone, 33.4 M params) | 0.598 | −12.7 pt | 3.3× heavier
   One-line takeaway under the table: "SAM 2 finds the same objects (mAP50 0.873) but draws finer outlines than the
   dataset's polygons, so the strict score drops. DINOv2's class scores are no better than the student's own."
   Footer: "Every number measured by our AutoML agent on the 95 never-seen images."
7. **P6 · AutoML agent (NEW slide, light).**
   Label "P6 · AUTOML SCIENTIFIC AGENT". Title: "An agent ran 11 experiments and chose the model".
   Left: three big numbers: "11 experiments, launched, measured and logged" · "±0.5 pt seed noise (σ): gaps under
   0.9 pt (2σ) are noise" · "5 models on the Pareto front (best accuracy-speed trade-offs)".
   Right: image `pareto.png` (accuracy vs latency, Pareto front).
   Bottom strip: the 6 steps as small boxes joined by arrows: Plan → Launch → Measure → Log → Analyse → Decide
   (or insert `workflow.png` instead of drawing them).
   Decision line: "Decision: P3 model, tied with the best run (0.727, gap 0.2 pt < noise) and under the 150 ms
   budget. Plan B for slow phones: 416 px (0.679, 2.4× faster). INT8: −1.8 pt, 3.8× smaller file, but not faster on a
   laptop CPU."
   Alternative if the slide looks crowded: use the dashboard captures `slides\automl_decision.png` (top) and
   `slides\automl_findings.png` (bottom) instead of the numbers and the chart.
8. P5 · Smartphone: keep, and add one line: "Live camera uses a 320 px version (33 ms per image on laptop CPU,
   0.586 mAP); photos can also come from the gallery or a Google image link." Keep the [__] brackets for the phone
   FPS / p95 that we measure at the jury slot.
9. **Bonus · Simulated drone mission (NEW slide, dark).**
   Label "BONUS · UAV SIMULATION". Title: "A 32-second drone flight over a rebuilt beach".
   Left: image `uav_mission.jpg` (flight path and detected objects on the map).
   Right, big numbers: "99 % of the beach covered in 31.7 s (32 frames, lawn-mower path, 2 m/s, 10 m altitude)" ·
   "104 objects found, ≈ 15.8 kg estimated" · "F1 0.71 against the ground truth (precision 0.66, recall 0.76)" ·
   "0.9 FPS needed to keep up: the model is fast enough".
   Footer: "Scene rebuilt from 20 dataset tiles (frame_1068); GPS noise 0.25 m, yaw noise 2°, motion blur added.
   Simulation, not a real flight."
   Optional: video `C:\Users\User\Desktop\greenathon\CoastPulse\reports\uav_sim\mission_flight.mp4`.
10. From masks to action: keep the EcoAgent content and add the dashboard: insert
    `slides\dashboard_coastal_risk.png` (CoastPulse map: litter-accumulation risk on 1,994 km of Tunisian coast, live
    Copernicus currents, 110 hotspot zones) next to the three EcoAgent cards. Reduce the card text if needed.
11. Live demo: add a 4th card: "4 · Dashboard: the AutoML agent page, run one experiment live"
    (image `slides\dashboard_automl.png` if a picture is needed).
12. **Limits and next steps (UPDATE).** Limits: only 95 never-seen images (Metal has 9 objects) · 2 seeds plus the
    P3 run (the challenge asks 3 to 5) · teachers measured at inference only · drone mission is simulated · energy
    not yet measured. Next: use SAM 2 to clean the training labels, then retrain · distil DINOv2 features into
    YOLO11s during training · measure energy with the USB meter on the phone · geo-tag real drone frames on the
    CoastPulse map. Bottom: "Thank you · Team Rombatakaya", the 3 names, "Questions?".

## Speaker notes for the new or changed slides (keep the total at 5 minutes: shorten slides 2 to 5 by a few seconds)

- **Slide 6 (Yasmine, 30 s):** "For the foundation models, we did not just try them, we measured them. SAM 2 re-drawing
  our masks cost 12 points: it finds the same objects, but its outlines are finer than the dataset's labels, so the
  strict score drops. DINOv2 re-scoring the classes cost 1.2 points. So the student alone is the best, and our next
  step is to use them during training, not at inference."
- **Slide 7 (Mohamed, 30 s):** "Our AutoML agent launches each experiment, measures accuracy and speed, logs everything,
  and builds this Pareto curve. It ran 11 experiments. The noise between seeds is half a point, so it treats smaller
  gaps as ties. Its decision: our P3 model, under the 150 ms budget, and 416 pixels as a plan B for slower phones."
- **Slide 9 (Khaled, 25 s):** "As a bonus, we simulated a full drone mission: 32 photos in 32 seconds, 99 % of the beach
  covered, 104 objects and about 16 kilograms found, F1 0.71. The model needs less than one frame per second to keep
  up with the drone."
- **Slide 10 (Mohamed, 20 s):** add "Everything ends up on our CoastPulse dashboard: the risk map of the Tunisian coast
  with live sea currents."
- **Likely jury question:** "Why ship P3 if the agent's best run is the seed-42 baseline?" → "The gap is 0.2 points, less
  than the 0.9-point noise between seeds: they are statistically tied, same architecture, same speed."

## Images available (all under `C:\Users\User\Desktop\greenathon\CoastPulse\reports\`)

| Use | Path |
|---|---|
| Results chart (slide 5) | `final_report\fig\model_comparison.png` |
| Data leakage (slide 3, optional) | `final_report\fig\p1_leakage.png` |
| Class balancing (slide 3, optional) | `final_report\fig\p1_balance.png` |
| Example masks (slides 2 or 4, optional) | `final_report\fig\p1_masks.jpg` |
| Training curves (optional) | `final_report\fig\p2_curves.png` |
| Confusion matrix (optional) | `final_report\fig\p3_confusion.png` |
| Agent Pareto curve (slide 7) | `final_report\fig\pareto.png` |
| Agent workflow diagram (slide 7) | `final_report\fig\workflow.png` |
| Agent decision header (dashboard capture) | `final_report\fig\slides\automl_decision.png` |
| Agent findings: 5 verdict cards | `final_report\fig\slides\automl_findings.png` |
| Agent chart + leaderboard | `final_report\fig\slides\automl_chart_leaderboard.png` |
| Agent pipeline (6 steps) | `final_report\fig\slides\automl_pipeline.png` |
| Full AutoML dashboard page | `final_report\fig\slides\dashboard_automl.png` |
| CoastPulse risk map dashboard (slide 10) | `final_report\fig\slides\dashboard_coastal_risk.png` |
| Drone mission map (slide 9) | `final_report\fig\uav_mission.jpg` |
| Drone mission video (optional) | `uav_sim\mission_flight.mp4` |
| Phone app screenshot (slide 8) | take it on the phone and attach it |

Return the updated .pptx.
