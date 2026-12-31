import cv2
from pathlib import Path

INPUT_DIR = Path("runs/false_negative")
OUTPUT_DIR = Path("runs/false_negative_debug")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

image_extensions = {".jpg", ".jpeg", ".png", ".bmp"}

images = [
    p for p in INPUT_DIR.iterdir()
    if p.suffix.lower() in image_extensions
]

print("\n========== FALSE POSITIVE INSPECTION ==========")

for image_path in images:

    image = cv2.imread(str(image_path))

    if image is None:
        print(f"Could not read: {image_path.name}")
        continue

    height, width = image.shape[:2]

    # Resize while preserving aspect ratio
    scale = min(1200 / width, 1200 / height, 1)

    resized = cv2.resize(
        image,
        (int(width * scale), int(height * scale))
    )

    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    edges = cv2.Canny(blurred, 50, 150)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (11, 11)
    )

    closed = cv2.morphologyEx(
        edges,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=2
    )

    contours, _ = cv2.findContours(
        closed,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    debug_image = resized.copy()

    if contours:

        largest = max(contours, key=cv2.contourArea)

        area = cv2.contourArea(largest)

        img_area = (
            resized.shape[0] * resized.shape[1]
        )

        area_ratio = area / img_area

        x, y, w, h = cv2.boundingRect(largest)

        rectangularity = (
            area / (w * h) if w * h > 0 else 0
        )

        cv2.drawContours(
            debug_image,
            [largest],
            -1,
            (0, 255, 0),
            3
        )

        cv2.rectangle(
            debug_image,
            (x, y),
            (x + w, y + h),
            (255, 0, 0),
            2
        )

        print(f"\nImage: {image_path.name}")
        print(f"Area ratio: {area_ratio:.4f}")
        print(f"Rectangularity: {rectangularity:.4f}")
        print(f"Bounding box: x={x}, y={y}, w={w}, h={h}")

        cv2.putText(
            debug_image,
            f"Area: {area_ratio:.3f}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

        cv2.putText(
            debug_image,
            f"Rectangularity: {rectangularity:.3f}",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

    else:
        print(f"\nImage: {image_path.name}")
        print("No contours detected.")

    # Save debugging outputs
    cv2.imwrite(
        str(OUTPUT_DIR / image_path.name),
        debug_image
    )

    cv2.imwrite(
        str(OUTPUT_DIR / f"{image_path.stem}_edges.png"),
        closed
    )

print("\n==============================================")
print(f"Debug images saved in: {OUTPUT_DIR}")