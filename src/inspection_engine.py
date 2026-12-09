import csv
import time
from datetime import datetime
from pathlib import Path

import cv2
from ultralytics import YOLO


MODEL_PATH = Path("models/best.pt")
TEST_DIRECTORY = Path("test_images")
RESULT_DIRECTORY = Path("results")
LOG_PATH = RESULT_DIRECTORY / "inspection_log.csv"

CONFIDENCE_THRESHOLD = 0.40

# Replace these with the exact defect names printed by check_model.py.
# The spelling and capitalisation must match model.names.
DEFECT_CLASSES = {
    "missing_component",
    "misalignment",
    "polarity_inversion",
    "solder_bridge",
}


def initialise_log():
    """Create the CSV inspection log if it does not exist."""

    RESULT_DIRECTORY.mkdir(parents=True, exist_ok=True)

    if not LOG_PATH.exists():
        with LOG_PATH.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow([
                "timestamp",
                "board_id",
                "image",
                "verdict",
                "number_of_defects",
                "detected_classes",
                "maximum_confidence",
                "inference_ms",
            ])


def write_log(
    board_id,
    image_name,
    verdict,
    detections,
    inference_ms,
):
    """Save one inspection result."""

    detected_classes = [item["class_name"] for item in detections]

    maximum_confidence = max(
        [item["confidence"] for item in detections],
        default=0.0,
    )

    with LOG_PATH.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            datetime.now().isoformat(timespec="seconds"),
            board_id,
            image_name,
            verdict,
            len(detections),
            "; ".join(detected_classes),
            f"{maximum_confidence:.3f}",
            f"{inference_ms:.2f}",
        ])


def inspect_image(model, image_path, board_id):
    """Run inference and determine PASS or FAIL."""

    frame = cv2.imread(str(image_path))

    if frame is None:
        raise ValueError(f"Could not read image: {image_path}")

    print(f"\nInspecting {board_id}: {image_path.name}")
    print("[CONTROLLER] Starting simulated lighting")

    time.sleep(0.5)

    print("[CONTROLLER] LIGHT_READY")
    print("[CAMERA] Image captured")

    start_time = time.perf_counter()

    result = model.predict(
        source=frame,
        conf=CONFIDENCE_THRESHOLD,
        verbose=False,
    )[0]

    inference_ms = (time.perf_counter() - start_time) * 1000

    detections = []

    for box in result.boxes:
        class_id = int(box.cls[0].item())
        class_name = model.names[class_id]
        confidence = float(box.conf[0].item())

        if class_name not in DEFECT_CLASSES:
            continue

        x1, y1, x2, y2 = map(
            int,
            box.xyxy[0].tolist(),
        )

        detections.append({
            "class_id": class_id,
            "class_name": class_name,
            "confidence": confidence,
            "box": [x1, y1, x2, y2],
        })

    verdict = "FAIL" if detections else "PASS"

    annotated_image = result.plot()

    if verdict == "PASS":
        colour = (0, 180, 0)
    else:
        colour = (0, 0, 255)

    cv2.rectangle(
        annotated_image,
        (10, 10),
        (390, 75),
        (255, 255, 255),
        -1,
    )

    cv2.putText(
        annotated_image,
        f"{board_id}: {verdict}",
        (20, 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        colour,
        3,
    )

    output_path = RESULT_DIRECTORY / f"{board_id}_{verdict}.jpg"

    cv2.imwrite(
        str(output_path),
        annotated_image,
    )

    write_log(
        board_id=board_id,
        image_name=image_path.name,
        verdict=verdict,
        detections=detections,
        inference_ms=inference_ms,
    )

    print(f"[AI] Detected defects: {len(detections)}")

    for detection in detections:
        print(
            f"  - {detection['class_name']}: "
            f"{detection['confidence']:.2%}"
        )

    print(f"[RESULT] {verdict}")
    print(f"[TIMING] {inference_ms:.2f} ms")
    print("[CONTROLLER] Inspection complete; lights off")

    return annotated_image


def main():
    initialise_log()

    if not MODEL_PATH.exists():
        print(f"Model not found: {MODEL_PATH}")
        return

    model = YOLO(str(MODEL_PATH))

    image_extensions = {".jpg", ".jpeg", ".png", ".bmp"}

    image_paths = sorted([
        path for path in TEST_DIRECTORY.iterdir()
        if path.suffix.lower() in image_extensions
    ])

    if not image_paths:
        print("No images found in test_images/")
        return

    # Warm up the model before measuring inference.
    first_frame = cv2.imread(str(image_paths[0]))
    model.predict(first_frame, verbose=False)

    for index, image_path in enumerate(image_paths, start=1):
        board_id = f"PCB-{index:03d}"

        try:
            annotated_image = inspect_image(
                model=model,
                image_path=image_path,
                board_id=board_id,
            )
        except Exception as error:
            print(f"Inspection error: {error}")
            continue

        cv2.imshow("PCB AOI Simulation", annotated_image)

        print("Press any key for the next board or Q to stop.")

        key = cv2.waitKey(0) & 0xFF

        if key == ord("q"):
            break

    cv2.destroyAllWindows()

    print(f"\nResults saved in: {RESULT_DIRECTORY}")
    print(f"Inspection log: {LOG_PATH}")


if __name__ == "__main__":
    main()