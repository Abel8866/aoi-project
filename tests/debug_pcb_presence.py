import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


image_paths = [
    PROJECT_ROOT / "test_images" / "CanoScan_5600F_main_PCB_top_view.jpg",
    PROJECT_ROOT / "test_images" / "EPIA-P720-top_view_(3919198440).jpg",
    PROJECT_ROOT / "test_images" / "Pin_side_of_Gateway_Intel_586_133_MHz_PCI_MB_-Part_-MBDSAC010ADWW-_(15828469933).jpg",
    PROJECT_ROOT / "test_images" / "PS2-SCPH39001-PSU.jpg",
    PROJECT_ROOT / "test_images" / "Simple_ATmega325_Development_Board_(8414307586).jpg"
]

OUTPUT_DIR = PROJECT_ROOT / "debug_output"
OUTPUT_DIR.mkdir(exist_ok=True)

MIN_AREA_RATIO = 0.15
MAX_AREA_RATIO = 0.95
MIN_RECTANGULARITY = 0.65


for image_path in image_paths:

    print("\n" + "=" * 60)
    print("IMAGE:", image_path.name)
    print("=" * 60)

    image = cv2.imread(str(image_path))

    if image is None:
        print("Could not load image.")
        continue

    height, width = image.shape[:2]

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

    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    image_area = width * height

    print("Image dimensions:", width, "x", height)
    print("Total contours:", len(contours))

    candidates = []

    for contour in contours:

        area = cv2.contourArea(contour)

        area_ratio = area / image_area

        x, y, w, h = cv2.boundingRect(contour)

        bounding_area = w * h

        if bounding_area == 0:
            continue

        rectangularity = area / bounding_area

        candidates.append({
            "area": area,
            "area_ratio": area_ratio,
            "rectangularity": rectangularity,
            "box": (x, y, w, h)
        })

    candidates.sort(
        key=lambda item: item["area"],
        reverse=True
    )

    print("\nTOP 10 CONTOURS:")

    for candidate in candidates[:10]:

        print(
            f"Area ratio: {candidate['area_ratio']:.4f} | "
            f"Rectangularity: {candidate['rectangularity']:.4f}"
        )

    # Save edge image for visual investigation
    output_name = image_path.stem

    cv2.imwrite(
        str(OUTPUT_DIR / f"{output_name}_edges.jpg"),
        edges
    )

    # Draw largest contours
    debug_image = image.copy()

    for candidate in candidates[:10]:

        x, y, w, h = candidate["box"]

        cv2.rectangle(
            debug_image,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            3
        )

    cv2.imwrite(
        str(OUTPUT_DIR / f"{output_name}_contours.jpg"),
        debug_image
    )

    print("\nDebug images saved successfully.")