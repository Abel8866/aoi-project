from pathlib import Path
from ultralytics import YOLO

# Project paths
ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "best.pt"
DATA_PATH = ROOT / "PCB Defect.v2i.yolov8" / "data.yaml"

def main():
    # Check required files
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {DATA_PATH}")

    print("Loading YOLOv8 model...")
    model = YOLO(str(MODEL_PATH))

    print("\nStarting validation evaluation...")

    metrics = model.val(
        data=str(DATA_PATH),
        split="val",
        imgsz=640,
        batch=8,
        conf=0.001,
        iou=0.6,
        plots=True,
        device="cpu",
        project=str(ROOT / "evaluation_results"),
        name="validation_baseline",
        exist_ok=True
    )

    print("\n========== VALIDATION RESULTS ==========")
    print(f"Precision:   {metrics.box.mp:.4f}")
    print(f"Recall:      {metrics.box.mr:.4f}")
    print(f"mAP@0.5:     {metrics.box.map50:.4f}")
    print(f"mAP@0.5:0.95:{metrics.box.map:.4f}")

    print("\n========== PER-CLASS mAP ==========")
    for class_id, class_name in model.names.items():
        print(
            f"{class_id}: {class_name} = "
            f"{metrics.box.maps[class_id]:.4f}"
        )

    print("\nEvaluation completed.")
    print("Results saved in:")
    print(ROOT / "evaluation_results" / "validation_baseline")

if __name__ == "__main__":
    main()