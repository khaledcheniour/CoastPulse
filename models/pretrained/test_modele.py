from pathlib import Path

from ultralytics import YOLO

# Dossier de ce script : les chemins marchent quel que soit le dossier d'exécution
here = Path(__file__).resolve().parent

model = YOLO(here / "best.pt")
results = model.predict(
    source=here / "test2.jpg",
    conf=0.35,
    save=True,
    project=here / "runs" / "segment",
    name="predict",
    exist_ok=True,
)
print(f"Terminé ! Image enregistrée dans {results[0].save_dir}")
