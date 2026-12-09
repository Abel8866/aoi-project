from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "PCB Defect.v2i.yolov8"

# 1. Find best.pt
found = list(ROOT.rglob("best.pt"))
print("best.pt files found:")
for f in found:
    print("  ", f, f"({f.stat().st_size / 1e6:.1f} MB)")
if not found:
    print("NO best.pt FOUND. Stop here and tell me.")
    raise SystemExit

preferred = ROOT / "models" / "best.pt"
model_path = preferred if preferred.exists() else found[0]
print("Using:", model_path)

model = YOLO(str(model_path))
print("\nMODEL CLASSES:", model.names)

# 2. Show the dataset's own class list
yaml_file = DATASET / "data.yaml"
print("\n--- data.yaml ---")
print(yaml_file.read_text() if yaml_file.exists() else "data.yaml NOT FOUND")

# 3. Compare ground truth with predictions on 20 test images
images = sorted((DATASET / "test" / "images").glob("*.jpg"))
print(f"\nTest images found: {len(images)}")

total = 0
for img in images[:20]:
    label = DATASET / "test" / "labels" / (img.stem + ".txt")
    truth = 0
    if label.exists():
        truth = len([l for l in label.read_text().splitlines() if l.strip()])
    res = model.predict(str(img), conf=0.10, verbose=False)[0]
    names = [model.names[int(b.cls[0])] for b in res.boxes]
    total += len(names)
    print(f"{img.name[:30]:30} truth={truth}  predicted={len(names)}  {names}")

print("\nTOTAL raw detections:", total)