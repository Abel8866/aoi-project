import csv
import sys
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.validation.pcb_presence_validator import PCBPresenceValidator


INPUT_DIR = (
    PROJECT_ROOT
    / "runs"
    / "evaluation_v2_20261230_204736"
    / "false_positive"
)
OUTPUT_DIR = PROJECT_ROOT / "runs" / "false_positive_v3_analysis"
DIAGNOSTICS_DIR = OUTPUT_DIR / "diagnostics"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
EXPECTED_CATEGORIES = ("partial_pcb", "non_pcb")
TILE_WIDTH = 640
TILE_HEIGHT = 480

CSV_FIELDS = [
    "relative_path",
    "category",
    "status",
    "error",
    "image_width",
    "image_height",
    "processed_width",
    "processed_height",
    "external_contour_count",
    "largest_contour_area",
    "largest_contour_area_ratio",
    "largest_contour_x",
    "largest_contour_y",
    "largest_contour_width",
    "largest_contour_height",
    "largest_contour_rectangularity",
    "largest_contour_touches_boundary",
    "largest_contour_distance_left",
    "largest_contour_distance_top",
    "largest_contour_distance_right",
    "largest_contour_distance_bottom",
    "largest_contour_bbox_coverage_percent",
    "v2_candidate_found",
    "v2_candidate_area",
    "v2_candidate_area_ratio",
    "v2_candidate_x",
    "v2_candidate_y",
    "v2_candidate_width",
    "v2_candidate_height",
    "v2_candidate_rectangularity",
    "v2_candidate_touches_boundary",
    "v2_candidate_distance_left",
    "v2_candidate_distance_top",
    "v2_candidate_distance_right",
    "v2_candidate_distance_bottom",
    "v2_candidate_bbox_coverage_percent",
]


def resize_for_validator(image):
    """Apply the same maximum-size resize used by PCBPresenceValidator."""
    height, width = image.shape[:2]
    scale = min(1200 / width, 1200 / height, 1.0)

    if scale < 1.0:
        return cv2.resize(
            image,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_AREA,
        )

    return image.copy()


def measure_contour(contour, image_width, image_height):
    contour_area = float(cv2.contourArea(contour))
    x, y, width, height = cv2.boundingRect(contour)
    bounding_area = width * height
    image_area = image_width * image_height

    distance_left = x
    distance_top = y
    distance_right = image_width - (x + width)
    distance_bottom = image_height - (y + height)

    return {
        "contour": contour,
        "area": contour_area,
        "area_ratio": contour_area / image_area if image_area else 0.0,
        "x": int(x),
        "y": int(y),
        "width": int(width),
        "height": int(height),
        "rectangularity": (
            contour_area / bounding_area if bounding_area else 0.0
        ),
        "touches_boundary": (
            x <= 0
            or y <= 0
            or x + width >= image_width
            or y + height >= image_height
        ),
        "distance_left": int(max(0, distance_left)),
        "distance_top": int(max(0, distance_top)),
        "distance_right": int(max(0, distance_right)),
        "distance_bottom": int(max(0, distance_bottom)),
        "bbox_coverage_percent": (
            bounding_area / image_area * 100 if image_area else 0.0
        ),
    }


def analyze_pipeline(processed_image, validator):
    gray = cv2.cvtColor(processed_image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
    closed = cv2.morphologyEx(
        edges,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=2,
    )

    contours, _ = cv2.findContours(
        closed,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    image_height, image_width = processed_image.shape[:2]
    measurements = [
        measure_contour(contour, image_width, image_height)
        for contour in contours
    ]
    positive_area_measurements = [
        item for item in measurements if item["area"] > 0
    ]

    largest_contour = (
        max(positive_area_measurements, key=lambda item: item["area"])
        if positive_area_measurements
        else None
    )

    eligible_candidates = [
        item
        for item in positive_area_measurements
        if validator.min_area_ratio <= item["area_ratio"] <= validator.max_area_ratio
        and item["rectangularity"] >= validator.min_rectangularity
    ]
    v2_candidate = (
        max(eligible_candidates, key=lambda item: item["area"])
        if eligible_candidates
        else None
    )

    return edges, closed, len(contours), largest_contour, v2_candidate


def make_tile(image, title):
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    height, width = image.shape[:2]
    scale = min(TILE_WIDTH / width, TILE_HEIGHT / height)
    resized = cv2.resize(
        image,
        (max(1, int(width * scale)), max(1, int(height * scale))),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
    )

    tile = np.zeros((TILE_HEIGHT, TILE_WIDTH, 3), dtype=np.uint8)
    offset_x = (TILE_WIDTH - resized.shape[1]) // 2
    offset_y = (TILE_HEIGHT - resized.shape[0]) // 2
    tile[
        offset_y : offset_y + resized.shape[0],
        offset_x : offset_x + resized.shape[1],
    ] = resized

    cv2.rectangle(tile, (0, 0), (TILE_WIDTH - 1, 34), (35, 35, 35), -1)
    cv2.putText(
        tile,
        title,
        (12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return tile


def make_measurements_tile(
    image_width,
    image_height,
    processed_width,
    processed_height,
    contour_count,
    largest_contour,
    v2_candidate,
):
    tile = np.full((TILE_HEIGHT, TILE_WIDTH, 3), 245, dtype=np.uint8)
    lines = [
        f"Source dimensions: {image_width} x {image_height}",
        f"Processed dimensions: {processed_width} x {processed_height}",
        f"External contours: {contour_count}",
    ]

    if largest_contour is None:
        lines.append("Largest external contour: none with positive area")
    else:
        lines.extend(
            [
                f"Largest area: {largest_contour['area']:.1f}",
                f"Largest area ratio: {largest_contour['area_ratio']:.4f}",
                (
                    "Largest bbox (x,y,w,h): "
                    f"{largest_contour['x']},{largest_contour['y']},"
                    f"{largest_contour['width']},{largest_contour['height']}"
                ),
                f"Largest rectangularity: {largest_contour['rectangularity']:.4f}",
                f"Largest bbox coverage: {largest_contour['bbox_coverage_percent']:.2f}%",
            ]
        )

    if v2_candidate is None:
        lines.append("V2 candidate: not found")
    else:
        lines.extend(
            [
                (
                    "V2 candidate bbox (x,y,w,h): "
                    f"{v2_candidate['x']},{v2_candidate['y']},"
                    f"{v2_candidate['width']},{v2_candidate['height']}"
                ),
                f"V2 area ratio: {v2_candidate['area_ratio']:.4f}",
                f"V2 rectangularity: {v2_candidate['rectangularity']:.4f}",
                f"V2 bbox coverage: {v2_candidate['bbox_coverage_percent']:.2f}%",
                f"Touches boundary: {v2_candidate['touches_boundary']}",
                (
                    "Boundary distances L/T/R/B: "
                    f"{v2_candidate['distance_left']}/"
                    f"{v2_candidate['distance_top']}/"
                    f"{v2_candidate['distance_right']}/"
                    f"{v2_candidate['distance_bottom']} px"
                ),
            ]
        )

    y = 42
    for line in lines:
        cv2.putText(
            tile,
            line,
            (14, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (20, 20, 20),
            1,
            cv2.LINE_AA,
        )
        y += 30

    return make_tile(tile, "Candidate measurements")


def create_diagnostic_image(
    original,
    processed,
    edges,
    closed,
    largest_contour,
    v2_candidate,
    measurements_tile,
):
    largest_overlay = np.zeros_like(processed)
    candidate_overlay = processed.copy()

    if largest_contour is not None:
        cv2.drawContours(
            largest_overlay,
            [largest_contour["contour"]],
            -1,
            (0, 255, 0),
            2,
        )
        cv2.rectangle(
            largest_overlay,
            (largest_contour["x"], largest_contour["y"]),
            (
                largest_contour["x"] + largest_contour["width"],
                largest_contour["y"] + largest_contour["height"],
            ),
            (255, 0, 0),
            2,
        )
        cv2.drawContours(
            candidate_overlay,
            [largest_contour["contour"]],
            -1,
            (0, 255, 0),
            2,
        )

    if v2_candidate is not None:
        cv2.rectangle(
            candidate_overlay,
            (v2_candidate["x"], v2_candidate["y"]),
            (
                v2_candidate["x"] + v2_candidate["width"],
                v2_candidate["y"] + v2_candidate["height"],
            ),
            (0, 0, 255),
            3,
        )

    tiles = [
        make_tile(original, "Original image (display scaled)"),
        make_tile(edges, "Canny edges"),
        make_tile(closed, "Morphologically closed edges"),
        make_tile(largest_overlay, "Largest external contour + bbox"),
        make_tile(candidate_overlay, "Largest contour (green), V2 bbox (red)"),
        measurements_tile,
    ]

    top_row = np.hstack(tiles[:3])
    bottom_row = np.hstack(tiles[3:])
    return np.vstack((top_row, bottom_row))


def set_measurement_fields(row, prefix, measurement):
    if measurement is None:
        return

    row.update(
        {
            f"{prefix}_area": round(measurement["area"], 2),
            f"{prefix}_area_ratio": round(measurement["area_ratio"], 6),
            f"{prefix}_x": measurement["x"],
            f"{prefix}_y": measurement["y"],
            f"{prefix}_width": measurement["width"],
            f"{prefix}_height": measurement["height"],
            f"{prefix}_rectangularity": round(
                measurement["rectangularity"], 6
            ),
            f"{prefix}_touches_boundary": measurement["touches_boundary"],
            f"{prefix}_distance_left": measurement["distance_left"],
            f"{prefix}_distance_top": measurement["distance_top"],
            f"{prefix}_distance_right": measurement["distance_right"],
            f"{prefix}_distance_bottom": measurement["distance_bottom"],
            f"{prefix}_bbox_coverage_percent": round(
                measurement["bbox_coverage_percent"], 4
            ),
        }
    )


def summarize_results(rows, missing_categories):
    readable_rows = [row for row in rows if row["status"] == "analyzed"]
    candidate_rows = [
        row
        for row in readable_rows
        if row["v2_candidate_found"] is True
    ]
    unreadable_rows = [row for row in rows if row["status"] == "unreadable"]
    lines = [
        "V2 FALSE-POSITIVE GEOMETRIC ANALYSIS",
        "",
        f"Input directory: {INPUT_DIR}",
        f"Readable images analyzed: {len(readable_rows)}",
        f"Images with a V2-eligible candidate: {len(candidate_rows)}",
        f"Unreadable images: {len(unreadable_rows)}",
        f"Missing category folders: {len(missing_categories)}",
        "",
        "Images by source category:",
    ]

    for category in EXPECTED_CATEGORIES:
        count = sum(row["category"] == category for row in readable_rows)
        lines.append(f"  {category}: {count}")

    lines.extend(
        [
            "",
            "Likely geometric failure patterns (overlapping indicators):",
            "  Boundary-touching candidate: candidate bbox reaches any image edge.",
            "  Near-boundary candidate: nearest bbox-to-edge distance is 1-5 px.",
            "  Broad bbox coverage: candidate bounding box covers at least 70% of the image.",
            "  Large contour: candidate contour area ratio is at least 50%.",
            "  Low rectangularity: candidate rectangularity is below 0.35.",
            "  Many competing contours: at least 10 external contours were found.",
        ]
    )

    pattern_predicates = [
        (
            "Boundary-touching candidate",
            lambda row: row["v2_candidate_touches_boundary"] is True,
        ),
        (
            "Near-boundary candidate (1-5 px)",
            lambda row: row["v2_candidate_touches_boundary"] is False
            and min(
                int(row[f"v2_candidate_distance_{side}"])
                for side in ("left", "top", "right", "bottom")
            )
            <= 5,
        ),
        (
            "Broad bbox coverage (>=70%)",
            lambda row: float(row["v2_candidate_bbox_coverage_percent"]) >= 70,
        ),
        (
            "Large contour area ratio (>=50%)",
            lambda row: float(row["v2_candidate_area_ratio"]) >= 0.50,
        ),
        (
            "Low rectangularity (<0.35)",
            lambda row: float(row["v2_candidate_rectangularity"]) < 0.35,
        ),
        (
            "Many external contours (>=10)",
            lambda row: int(row["external_contour_count"]) >= 10,
        ),
    ]

    for label, predicate in pattern_predicates:
        matched = [row for row in candidate_rows if predicate(row)]
        lines.append(f"\n{label}: {len(matched)}")
        if matched:
            for row in matched:
                lines.append(f"  [{row['category']}] {row['relative_path']}")
        else:
            lines.append("  None")

    lines.extend(
        [
            "",
            "These pattern labels are measurement-based investigation clues, not causal diagnoses.",
            "Pattern counts can overlap; distances are measured on the validator's processed image.",
        ]
    )

    if unreadable_rows:
        lines.extend(["", "Unreadable images:"])
        for row in unreadable_rows:
            lines.append(f"  {row['relative_path']}: {row['error']}")

    if missing_categories:
        lines.extend(["", "Missing input folders:"])
        lines.extend(f"  {folder}" for folder in missing_categories)

    return "\n".join(lines) + "\n"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    missing_categories = []
    validator = PCBPresenceValidator()
    image_paths = []

    if not INPUT_DIR.is_dir():
        print(f"WARNING: False-positive directory not found: {INPUT_DIR}")
        missing_categories.extend(
            str(INPUT_DIR / category) for category in EXPECTED_CATEGORIES
        )
    else:
        for category in EXPECTED_CATEGORIES:
            category_dir = INPUT_DIR / category
            if not category_dir.is_dir():
                missing_categories.append(str(category_dir))
                print(f"WARNING: Category folder not found: {category_dir}")
                continue

            image_paths.extend(
                sorted(
                    path
                    for path in category_dir.rglob("*")
                    if path.is_file()
                    and path.suffix.lower() in IMAGE_EXTENSIONS
                )
            )

    for image_path in sorted(image_paths):
        relative_path = image_path.relative_to(INPUT_DIR).as_posix()
        category = image_path.relative_to(INPUT_DIR).parts[0]
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)

        row = {
            field: ""
            for field in CSV_FIELDS
        }
        row.update(
            {
                "relative_path": relative_path,
                "category": category,
                "status": "unreadable",
                "error": "",
            }
        )

        if image is None:
            row["error"] = "cv2.imread returned None"
            rows.append(row)
            print(f"WARNING: Could not read image: {image_path}")
            continue

        image_height, image_width = image.shape[:2]
        processed = resize_for_validator(image)
        processed_height, processed_width = processed.shape[:2]
        edges, closed, contour_count, largest_contour, v2_candidate = (
            analyze_pipeline(processed, validator)
        )

        row.update(
            {
                "status": "analyzed",
                "image_width": image_width,
                "image_height": image_height,
                "processed_width": processed_width,
                "processed_height": processed_height,
                "external_contour_count": contour_count,
                "v2_candidate_found": v2_candidate is not None,
            }
        )
        set_measurement_fields(row, "largest_contour", largest_contour)
        set_measurement_fields(row, "v2_candidate", v2_candidate)
        rows.append(row)

        category_output_dir = DIAGNOSTICS_DIR / category
        category_output_dir.mkdir(parents=True, exist_ok=True)
        relative_stem = image_path.relative_to(INPUT_DIR / category).with_suffix("")
        output_name = "__".join(relative_stem.parts) + "_diagnostic.png"
        output_path = category_output_dir / output_name

        measurements_tile = make_measurements_tile(
            image_width,
            image_height,
            processed_width,
            processed_height,
            contour_count,
            largest_contour,
            v2_candidate,
        )
        diagnostic = create_diagnostic_image(
            image,
            processed,
            edges,
            closed,
            largest_contour,
            v2_candidate,
            measurements_tile,
        )
        if not cv2.imwrite(str(output_path), diagnostic):
            raise OSError(f"Could not write diagnostic image: {output_path}")

        print(
            f"Analyzed: {relative_path} | "
            f"external contours={contour_count} | "
            f"V2 candidate={v2_candidate is not None}"
        )

    csv_path = OUTPUT_DIR / "false_positive_measurements.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    summary_path = OUTPUT_DIR / "geometric_failure_summary.txt"
    summary_path.write_text(
        summarize_results(rows, missing_categories),
        encoding="utf-8",
    )

    print(f"\nCSV report saved: {csv_path}")
    print(f"Pattern summary saved: {summary_path}")
    print(f"Diagnostic images saved in: {DIAGNOSTICS_DIR}")


if __name__ == "__main__":
    main()
