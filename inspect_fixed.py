import csv
from datetime import datetime
from pathlib import Path

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "best.pt"
DATASET = ROOT / "PCB Defect.v2i.yolov8"
IMAGES = DATASET / "test" / "images"
LABELS = DATASET / "test" / "labels"
OUT = ROOT / "results_fixed"
LOG = OUT / "inspection_log.csv"

CONF = 0.25          # minimum confidence to count a detection
MAX_IMAGES = 119      # how many test images to inspect


def truth_count(img_path):
    """Number of real defects in the dataset's own label file."""
    label = LABELS / (img_path.stem + ".txt")
    if not label.exists():
        return 0
    return len([l for l in label.read_text().splitlines() if l.strip()])


def main():
    OUT.mkdir(exist_ok=True)
    model = YOLO(str(MODEL_PATH))
    print("Model classes:", model.names)

    images = sorted(IMAGES.glob("*.jpg"))[:MAX_IMAGES]
    model.predict(str(images[0]), verbose=False)   # warm-up

    correct = 0
    with open(LOG, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["timestamp", "board_id", "image", "verdict",
                    "predicted_defects", "real_defects", "detected_classes",
                    "max_confidence", "inference_ms", "verdict_correct"])

        for i, img in enumerate(images, start=1):
            board_id = f"PCB-{i:03d}"
            res = model.predict(str(img), conf=CONF, verbose=False)[0]

            classes = [model.names[int(b.cls[0])] for b in res.boxes]
            confs = [float(b.conf[0]) for b in res.boxes]
            verdict = "FAIL" if classes else "PASS"
            real = truth_count(img)
            ok = (verdict == "FAIL") == (real > 0)
            correct += ok

            annotated = res.plot()
            colour = (0, 0, 255) if verdict == "FAIL" else (0, 170, 0)
            cv2.putText(annotated, f"{board_id}: {verdict}", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.3, colour, 3)
            cv2.imwrite(str(OUT / f"{board_id}_{verdict}.jpg"), annotated)

            w.writerow([datetime.now().isoformat(timespec="seconds"),
                        board_id, img.name, verdict, len(classes), real,
                        "; ".join(classes), f"{max(confs, default=0):.3f}",
                        f"{res.speed['inference']:.1f}", ok])
            print(f"{board_id} {verdict}  predicted={len(classes)} "
                  f"real={real}  {img.name[:30]}")

    print(f"\nVerdict matched the ground truth on {correct} of {len(images)} images")
    print("Annotated images and log saved in:", OUT)


if __name__ == "__main__":
    main()