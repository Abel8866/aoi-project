import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

IMAGE_PATHS = [
    PROJECT_ROOT / "test_images" /
    "CanoScan_5600F_main_PCB_top_view.jpg",

    PROJECT_ROOT / "test_images" /
    "EPIA-P720-top_view_(3919198440).jpg",

    PROJECT_ROOT / "test_images" /
    "Pin_side_of_Gateway_Intel_586_133_MHz_PCI_MB_-Part_-MBDSAC010ADWW-_(15828469933).jpg",

    PROJECT_ROOT / "test_images" /
    "Simple_ATmega325_Development_Board_(8414307586).jpg"
]

OUTPUT_DIR = PROJECT_ROOT / "morphology_output"
OUTPUT_DIR.mkdir(exist_ok=True)


for image_path in IMAGE_PATHS:

    print("\n" + "=" * 60)
    print("Testing:", image_path.name)
    print("=" * 60)

    image = cv2.imread(str(image_path))

    if image is None:
        print("Could not load image.")
        continue

    # Resize for more efficient processing
    height, width = image.shape[:2]

    scale = min(1200 / width, 1200 / height, 1.0)

    if scale < 1.0:
        image = cv2.resize(
            image,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_AREA
        )

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    blurred = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    edges = cv2.Canny(
        blurred,
        50,
        150
    )

    # Morphological closing
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (11, 11)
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

    image_area = image.shape[0] * image.shape[1]

    candidates = []

    for contour in contours:

        area = cv2.contourArea(contour)

        if area == 0:
            continue

        x, y, w, h = cv2.boundingRect(contour)

        bounding_area = w * h

        if bounding_area == 0:
            continue

        area_ratio = area / image_area

        rectangularity = area / bounding_area

        candidates.append({
            "area_ratio": area_ratio,
            "rectangularity": rectangularity,
            "box": (x, y, w, h)
        })

    candidates.sort(
        key=lambda item: item["area_ratio"],
        reverse=True
    )

    print("Total contours:", len(contours))

    print("\nLargest candidates:")

    debug_image = image.copy()

    for candidate in candidates[:10]:

        print(
            f"Area ratio: {candidate['area_ratio']:.4f} | "
            f"Rectangularity: {candidate['rectangularity']:.4f}"
        )

        x, y, w, h = candidate["box"]

        cv2.rectangle(
            debug_image,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

    name = image_path.stem

    cv2.imwrite(
        str(OUTPUT_DIR / f"{name}_closed.jpg"),
        closed
    )

    cv2.imwrite(
        str(OUTPUT_DIR / f"{name}_morphology.jpg"),
        debug_image
    )

    print("\nDebug images saved.")