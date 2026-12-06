import os
import json
import glob
import tkinter as tk
from tkinter import filedialog
from ultralytics import YOLO

# 1. تحميل موديل P3 النهائي
MODEL_PATH = "best.pt"
model = YOLO(MODEL_PATH)

# 2. اختيار مجلد صور الـ Test (images jamais vues)
root = tk.Tk()
root.withdraw()
test_folder = filedialog.askdirectory(title="اختار مجلد صور الـ Test (P4)")

if not test_folder:
    print("❌ ما اخترت حتى مجلد.")
    exit()

# جلب كل الصور من المجلد
extensions = ("*.jpg", "*.jpeg", "*.png", "*.webp", "*.bmp")
image_paths = []
for ext in extensions:
    image_paths.extend(glob.glob(os.path.join(test_folder, ext)))
    image_paths.extend(glob.glob(os.path.join(test_folder, ext.upper())))

image_paths = sorted(list(set(image_paths)))

if not image_paths:
    print("❌ المجلد فارغ من الصور!")
    exit()

print(f"🚀 جاري معالجة {len(image_paths)} صورة لتوليد ملفات P4...")

# 3. مجلد حفظ نتائج P4
output_dir = "P4_Submission_Outputs"
os.makedirs(output_dir, exist_ok=True)

# 4. تشغيل التنبؤ وحفظ الصور المرسومة بالـ Masks
results = model.predict(
    source=image_paths,
    conf=0.25,
    iou=0.45,
    imgsz=640,
    save=True,
    project=output_dir,
    name="visual_masks",
    exist_ok=True
)

# 5. بناء ملف predictions_p4.json بصيغة COCO القياسية
coco_predictions = []
images_info = []

for img_idx, (img_path, r) in enumerate(zip(image_paths, results), start=1):
    file_name = os.path.basename(img_path)
    h, w = r.orig_shape
    images_info.append({
        "id": img_idx,
        "file_name": file_name,
        "width": w,
        "height": h
    })

    if r.boxes is not None and r.masks is not None:
        boxes = r.boxes.xywh.cpu().numpy()       # [x_center, y_center, width, height]
        scores = r.boxes.conf.cpu().numpy()
        classes = r.boxes.cls.cpu().numpy()
        polygons = r.masks.xy                    # إحداثيات الـ Polygon لكل Mask

        for box, score, cls_id, poly in zip(boxes, scores, classes, polygons):
            cls_id_int = int(cls_id)
            x_c, y_c, bw, bh = box
            x_min = float(x_c - bw / 2.0)
            y_min = float(y_c - bh / 2.0)

            # تحويل نقاط الـ Polygon إلى قائمة مسطحة [x1, y1, x2, y2, ...]
            flat_poly = [round(float(coord), 2) for point in poly for coord in point]
            if len(flat_poly) < 6:
                continue

            coco_predictions.append({
                "image_id": img_idx,
                "file_name": file_name,
                "category_id": cls_id_int,
                "category_name": model.names[cls_id_int],
                "bbox": [round(x_min, 2), round(y_min, 2), round(float(bw), 2), round(float(bh), 2)],
                "segmentation": [flat_poly],
                "score": round(float(score), 4)
            })

# حفظ الملف النهائي P4
json_output_path = os.path.join(output_dir, "predictions_p4.json")
final_payload = {
    "model": "P3_SAM2_DINOv2_YOLO11s_seg",
    "conf_threshold": 0.25,
    "total_images": len(images_info),
    "total_masks_predicted": len(coco_predictions),
    "images": images_info,
    "annotations": coco_predictions
}

with open(json_output_path, "w", encoding="utf-8") as f:
    json.dump(final_payload, f, indent=2, ensure_ascii=False)

print("\n" + "="*55)
print("✅ اكتمل توليد تسليم P4 بنجاح!")
print(f"📄 ملف الـ JSON الرسمي : {json_output_path}")
print(f"🖼️  مجلد صور الـ Masks  : {os.path.join(output_dir, 'visual_masks')}")
print(f"📊 إجمالي الـ Masks    : {len(coco_predictions)} قناع على {len(images_info)} صورة")
print("="*55)