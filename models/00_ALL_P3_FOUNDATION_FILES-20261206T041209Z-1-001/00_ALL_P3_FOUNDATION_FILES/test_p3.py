import tkinter as tk
from tkinter import filedialog
from ultralytics import YOLO
import cv2

model = YOLO("best.pt")

root = tk.Tk()
root.withdraw()
file_path = filedialog.askopenfilename(
    title="Choisir une image de dechets",
    filetypes=[("Images", "*.jpg *.jpeg *.png *.webp")]
)

if not file_path:
    exit()

results = model.predict(
    source=file_path,
    conf=0.25,
    iou=0.5,
    imgsz=640,
    save=True
)

for r in results:
    annotated_img = r.plot()
    h, w = annotated_img.shape[:2]
    if w > 1200:
        scale = 1200 / w
        annotated_img = cv2.resize(annotated_img, (int(w * scale), int(h * scale)))

    cv2.imshow("GREENATHON - Resultat P3", annotated_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()