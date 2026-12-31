import csv
import sys
from pathlib import Path

import cv2


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.validation.pcb_presence_validator import PCBPresenceValidator


DATASET_DIR = PROJECT_ROOT / "test_images"
OUTPUT_DIR = PROJECT_ROOT / "runs" / "pcb_geometry_comparison"

CATEGORIES = {
    "complete_pcb": True,
    "partial_pcb": False,
    "non_pcb": False,
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

ALL_IMAGES_FIELDS = [
    "relative_path",
    "category",
    "expected_candidate",
    "image_status",
    "validator_status",
    "validator_message",
    "prediction_group",
    "is_correct",
    "image_width",
    "image_height",
    "processed_width",
    "processed_height",
    "external_contour_count",
    "largest_contour_area_ratio",
    "largest_contour_rectangularity",
    "v2_predicted_candidate",
    "candidate_area_ratio",
    "candidate_rectangularity",
    "candidate_bbox_x",
    "candidate_bbox_y",
    "candidate_bbox_width",
    "candidate_bbox_height",
    "candidate_touches_left",
    "candidate_touches_top",
    "candidate_touches_right",
    "candidate_touches_bottom",
    "candidate_touches_any_boundary",
    "candidate_distance_left_px",
    "candidate_distance_top_px",
    "candidate_distance_right_px",
    "candidate_distance_bottom_px",
    "candidate_bbox_coverage_percent",
    "candidate_bbox_coordinate_space",
    "error",
]

STATISTICS_FIELDS = [
    "group",
    "category",
    "expected_candidate",
    "total_images",
    "readable_images",
    "unreadable_images",
    "correct_predictions",
    "incorrect_predictions",
    "candidate_detections",
    "candidate_detection_rate_percent",
    "average_largest_contour_area_ratio",
    "average_largest_contour_rectangularity",
    "average_candidate_area_ratio",
    "average_candidate_rectangularity",
    "average_candidate_bbox_coverage_percent",
    "candidate_touches_any_boundary_percent",
    "candidate_touches_left_boundary_percent",
    "candidate_touches_top_boundary_percent",
    "candidate_touches_right_boundary_percent",
    "candidate_touches_bottom_boundary_percent",
]

PREDICTION_GROUPS = (
    "complete_pcb_correctly_detected",
    "complete_pcb_false_negative",
    "partial_pcb_false_positive",
    "partial_pcb_correctly_rejected",
    "non_pcb_false_positive",
    "non_pcb_correctly_rejected",
)


def resize_for_validator(image):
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
    area = float(cv2.contourArea(contour))
    x, y, width, height = cv2.boundingRect(contour)
    bounding_area = width * height
    image_area = image_width * image_height

    return {
        "area_ratio": area / image_area if image_area else 0.0,
        "rectangularity": area / bounding_area if bounding_area else 0.0,
        "x": int(x),
        "y": int(y),
        "width": int(width),
        "height": int(height),
        "touches_left": x <= 0,
        "touches_top": y <= 0,
        "touches_right": x + width >= image_width,
        "touches_bottom": y + height >= image_height,
        "distance_left": int(max(0, x)),
        "distance_top": int(max(0, y)),
        "distance_right": int(max(0, image_width - (x + width))),
        "distance_bottom": int(max(0, image_height - (y + height))),
        "bbox_coverage_percent": (
            bounding_area / image_area * 100 if image_area else 0.0
        ),
    }


def extract_geometry(processed_image, validator):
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
    largest_contour = None
    if contours:
        largest_contour = measure_contour(
            max(contours, key=cv2.contourArea),
            image_width,
            image_height,
        )

    eligible_candidates = []
    image_area = image_width * image_height
    for contour in contours:
        contour_area = float(cv2.contourArea(contour))
        if contour_area <= 0:
            continue

        area_ratio = contour_area / image_area
        if not (
            validator.min_area_ratio
            <= area_ratio
            <= validator.max_area_ratio
        ):
            continue

        x, y, width, height = cv2.boundingRect(contour)
        bounding_area = width * height
        if bounding_area == 0:
            continue

        rectangularity = contour_area / bounding_area
        if rectangularity < validator.min_rectangularity:
            continue

        eligible_candidates.append(
            (
                contour_area,
                measure_contour(contour, image_width, image_height),
            )
        )

    candidate = (
        max(eligible_candidates, key=lambda item: item[0])[1]
        if eligible_candidates
        else None
    )

    return len(contours), largest_contour, candidate


def group_name(category, predicted):
    if category == "complete_pcb":
        return (
            "complete_pcb_correctly_detected"
            if predicted
            else "complete_pcb_false_negative"
        )

    if predicted:
        return f"{category}_false_positive"
    return f"{category}_correctly_rejected"


def validate_pipeline_match(validator_result, candidate):
    """Fail explicitly if the measured candidate diverges from V2."""
    validator_candidate = validator_result.get("candidate")
    if (validator_candidate is not None) != (candidate is not None):
        raise RuntimeError(
            "Reproduced candidate selection does not match "
            "PCBPresenceValidator.validate()."
        )

    if candidate is None:
        return

    expected_values = {
        "x": candidate["x"],
        "y": candidate["y"],
        "width": candidate["width"],
        "height": candidate["height"],
        "area_ratio": round(candidate["area_ratio"], 4),
        "rectangularity": round(candidate["rectangularity"], 4),
    }
    if any(
        validator_candidate[key] != value
        for key, value in expected_values.items()
    ):
        raise RuntimeError(
            "Reproduced candidate measurements do not match "
            "PCBPresenceValidator.validate()."
        )


def make_image_row(image_path, category, expected, validator):
    relative_path = image_path.relative_to(DATASET_DIR).as_posix()
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    row = {field: "" for field in ALL_IMAGES_FIELDS}
    row.update(
        {
            "relative_path": relative_path,
            "category": category,
            "expected_candidate": expected,
            "image_status": "unreadable",
            "prediction_group": "",
            "is_correct": "",
            "external_contour_count": "",
            "v2_predicted_candidate": "",
            "candidate_bbox_coordinate_space": "processed_image_pixels",
            "error": "",
        }
    )

    if image is None:
        row["error"] = "cv2.imread returned None"
        return row

    height, width = image.shape[:2]
    validator_result = validator.validate(image)
    predicted = validator_result["candidate_found"]

    row.update(
        {
            "image_status": "analyzed",
            "validator_status": validator_result["status"],
            "validator_message": validator_result["message"],
            "image_width": width,
            "image_height": height,
            "v2_predicted_candidate": predicted,
            "is_correct": predicted == expected,
        }
    )

    if width < 100 or height < 100:
        row.update(
            {
                "processed_width": width,
                "processed_height": height,
                "external_contour_count": 0,
                "prediction_group": group_name(category, predicted),
            }
        )
        return row

    processed = resize_for_validator(image)
    processed_height, processed_width = processed.shape[:2]
    contour_count, largest_contour, candidate = extract_geometry(
        processed,
        validator,
    )
    validate_pipeline_match(validator_result, candidate)

    row.update(
        {
            "processed_width": processed_width,
            "processed_height": processed_height,
            "external_contour_count": contour_count,
            "prediction_group": group_name(category, predicted),
        }
    )

    if largest_contour is not None:
        row["largest_contour_area_ratio"] = largest_contour["area_ratio"]
        row["largest_contour_rectangularity"] = largest_contour[
            "rectangularity"
        ]

    if candidate is not None:
        row.update(
            {
                "candidate_area_ratio": candidate["area_ratio"],
                "candidate_rectangularity": candidate["rectangularity"],
                "candidate_bbox_x": candidate["x"],
                "candidate_bbox_y": candidate["y"],
                "candidate_bbox_width": candidate["width"],
                "candidate_bbox_height": candidate["height"],
                "candidate_touches_left": candidate["touches_left"],
                "candidate_touches_top": candidate["touches_top"],
                "candidate_touches_right": candidate["touches_right"],
                "candidate_touches_bottom": candidate["touches_bottom"],
                "candidate_touches_any_boundary": any(
                    candidate[key]
                    for key in (
                        "touches_left",
                        "touches_top",
                        "touches_right",
                        "touches_bottom",
                    )
                ),
                "candidate_distance_left_px": candidate["distance_left"],
                "candidate_distance_top_px": candidate["distance_top"],
                "candidate_distance_right_px": candidate["distance_right"],
                "candidate_distance_bottom_px": candidate["distance_bottom"],
                "candidate_bbox_coverage_percent": candidate[
                    "bbox_coverage_percent"
                ],
            }
        )

    return row


def mean_value(rows, field):
    values = [
        float(row[field])
        for row in rows
        if row.get(field) not in ("", None)
    ]
    return sum(values) / len(values) if values else ""


def percentage(numerator, denominator):
    return numerator / denominator * 100 if denominator else ""


def build_statistics_row(
    name,
    category,
    expected,
    rows,
    total_images,
    unreadable_images,
):
    readable_rows = [row for row in rows if row["image_status"] == "analyzed"]
    candidates = [
        row for row in readable_rows if row["v2_predicted_candidate"] is True
    ]

    stat = {
        "group": name,
        "category": category,
        "expected_candidate": expected if expected is not None else "",
        "total_images": total_images,
        "readable_images": len(readable_rows),
        "unreadable_images": unreadable_images,
        "correct_predictions": sum(
            row["is_correct"] is True for row in readable_rows
        ),
        "incorrect_predictions": sum(
            row["is_correct"] is False for row in readable_rows
        ),
        "candidate_detections": len(candidates),
        "candidate_detection_rate_percent": percentage(
            len(candidates), len(readable_rows)
        ),
        "average_largest_contour_area_ratio": mean_value(
            readable_rows, "largest_contour_area_ratio"
        ),
        "average_largest_contour_rectangularity": mean_value(
            readable_rows, "largest_contour_rectangularity"
        ),
        "average_candidate_area_ratio": mean_value(
            candidates, "candidate_area_ratio"
        ),
        "average_candidate_rectangularity": mean_value(
            candidates, "candidate_rectangularity"
        ),
        "average_candidate_bbox_coverage_percent": mean_value(
            candidates, "candidate_bbox_coverage_percent"
        ),
    }

    boundary_sides = {
        "any": "candidate_touches_any_boundary",
        "left": "candidate_touches_left",
        "top": "candidate_touches_top",
        "right": "candidate_touches_right",
        "bottom": "candidate_touches_bottom",
    }
    for side, field in boundary_sides.items():
        touched_count = sum(row[field] is True for row in candidates)
        stat[f"candidate_touches_{side}_boundary_percent"] = percentage(
            touched_count,
            len(candidates),
        )

    return stat


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def format_stat(value, suffix=""):
    if value == "":
        return "n/a"
    return f"{float(value):.2f}{suffix}"


def create_summary(category_stats, group_stats, all_rows, missing_folders):
    lines = [
        "PCB GEOMETRY COMPARISON",
        "",
        f"Dataset directory: {DATASET_DIR}",
        "Expected labels: complete_pcb=True; partial_pcb=False; non_pcb=False.",
        "The unusable category is excluded.",
        "Candidate bbox coordinates and boundary distances use processed-image pixels.",
        "",
        "CATEGORY STATISTICS",
        (
            "category | total | readable | unreadable | correct | incorrect | "
            "detection % | avg candidate area ratio | avg rectangularity | "
            "avg bbox coverage % | touches any boundary %"
        ),
    ]

    for stat in category_stats:
        lines.append(
            " | ".join(
                [
                    stat["category"],
                    str(stat["total_images"]),
                    str(stat["readable_images"]),
                    str(stat["unreadable_images"]),
                    str(stat["correct_predictions"]),
                    str(stat["incorrect_predictions"]),
                    format_stat(stat["candidate_detection_rate_percent"]),
                    format_stat(stat["average_candidate_area_ratio"]),
                    format_stat(stat["average_candidate_rectangularity"]),
                    format_stat(
                        stat["average_candidate_bbox_coverage_percent"]
                    ),
                    format_stat(
                        stat["candidate_touches_any_boundary_percent"],
                        "%",
                    ),
                ]
            )
        )

    lines.extend(
        [
            "",
            "PREDICTION-GROUP COMPARISON",
            (
                "group | n readable | avg largest area ratio | "
                "avg largest rectangularity | avg candidate area ratio | "
                "avg candidate rectangularity | avg bbox coverage % | "
                "touches any boundary %"
            ),
        ]
    )

    for stat in group_stats:
        lines.append(
            " | ".join(
                [
                    stat["group"],
                    str(stat["readable_images"]),
                    format_stat(stat["average_largest_contour_area_ratio"]),
                    format_stat(
                        stat["average_largest_contour_rectangularity"]
                    ),
                    format_stat(stat["average_candidate_area_ratio"]),
                    format_stat(stat["average_candidate_rectangularity"]),
                    format_stat(
                        stat["average_candidate_bbox_coverage_percent"]
                    ),
                    format_stat(
                        stat["candidate_touches_any_boundary_percent"],
                        "%",
                    ),
                ]
            )
        )

    lines.extend(
        [
            "",
            "Interpretation notes:",
            "- Candidate averages include only images where V2 found a candidate.",
            "- Boundary-contact rates are descriptive and do not imply an incorrect prediction.",
            "- Missing or unreadable images are excluded from prediction rates and measurement averages.",
        ]
    )

    if missing_folders:
        lines.extend(["", "Missing category folders:"])
        lines.extend(f"- {folder}" for folder in missing_folders)

    unreadable_rows = [
        row for row in all_rows if row["image_status"] == "unreadable"
    ]
    if unreadable_rows:
        lines.extend(["", "Unreadable images:"])
        lines.extend(
            f"- {row['relative_path']}: {row['error']}"
            for row in unreadable_rows
        )

    return "\n".join(lines) + "\n"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    validator = PCBPresenceValidator()
    all_rows = []
    category_stats = []
    prediction_group_stats = []
    missing_folders = []

    for category, expected in CATEGORIES.items():
        category_dir = DATASET_DIR / category
        if not category_dir.is_dir():
            missing_folders.append(str(category_dir))
            print(f"WARNING: Missing category folder: {category_dir}")
            category_paths = []
        else:
            category_paths = sorted(
                path
                for path in category_dir.iterdir()
                if path.is_file()
                and path.suffix.lower() in IMAGE_EXTENSIONS
            )

        category_rows = []
        for image_path in category_paths:
            row = make_image_row(image_path, category, expected, validator)
            category_rows.append(row)
            all_rows.append(row)

            if row["image_status"] == "unreadable":
                print(f"WARNING: Could not read: {row['relative_path']}")

        readable_category_rows = [
            row for row in category_rows if row["image_status"] == "analyzed"
        ]
        unreadable_count = sum(
            row["image_status"] == "unreadable" for row in category_rows
        )
        category_stats.append(
            build_statistics_row(
                category,
                category,
                expected,
                readable_category_rows,
                total_images=len(category_paths),
                unreadable_images=unreadable_count,
            )
        )

    for group in PREDICTION_GROUPS:
        group_rows = [
            row
            for row in all_rows
            if row["image_status"] == "analyzed"
            and row["prediction_group"] == group
        ]
        category = next(
            name for name in CATEGORIES if group.startswith(f"{name}_")
        )
        expected = CATEGORIES[category]
        group_total = len(group_rows)
        prediction_group_stats.append(
            build_statistics_row(
                group,
                category,
                expected,
                group_rows,
                total_images=group_total,
                unreadable_images=0,
            )
        )

    all_images_path = OUTPUT_DIR / "all_images_geometry.csv"
    category_stats_path = OUTPUT_DIR / "category_statistics.csv"
    group_stats_path = OUTPUT_DIR / "prediction_group_statistics.csv"
    summary_path = OUTPUT_DIR / "geometry_comparison_summary.txt"

    write_csv(all_images_path, ALL_IMAGES_FIELDS, all_rows)
    write_csv(category_stats_path, STATISTICS_FIELDS, category_stats)
    write_csv(group_stats_path, STATISTICS_FIELDS, prediction_group_stats)
    summary_path.write_text(
        create_summary(
            category_stats,
            prediction_group_stats,
            all_rows,
            missing_folders,
        ),
        encoding="utf-8",
    )

    print(f"\nImage measurements saved: {all_images_path}")
    print(f"Category statistics saved: {category_stats_path}")
    print(f"Prediction-group statistics saved: {group_stats_path}")
    print(f"Comparison summary saved: {summary_path}")


if __name__ == "__main__":
    main()
