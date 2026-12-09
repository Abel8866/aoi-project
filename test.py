from pathlib import Path
from ultralytics import YOLO

DATASET = Path(r"C:\Users\Admin\Documents\aoi-project\PCB Defect.v2i.yolov8")
model = YOLO("models/best.pt")
print("MODEL CLASSES:", model.names)

images = sorted((DATASET / "test" / "images").glob("*.jpg"))[:20]
total = 0

for img in images:
    label = DATASET / "test" / "labels" / (img.stem + ".txt")
    truth = 0
    if label.exists():
        truth = len([l for l in label.read_text().splitlines() if l.strip()])

    res = model.predict(str(img), conf=0.10, verbose=False)[0]
    names = [model.names[int(b.cls[0])] for b in res.boxes]
    total += len(names)
    print(f"{img.name[:35]:35} truth={truth}  predicted={len(names)}  {names}")

print("TOTAL raw detections:", total)