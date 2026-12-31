import csv
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

import cv2
import matplotlib


matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.validation.pcb_presence_validator import PCBPresenceValidator


DATASET_DIR = PROJECT_ROOT / "test_images"
INPUT_DIR = PROJECT_ROOT / "runs" / "pcb_contour_optimization"
CONTOURS_CSV = INPUT_DIR / "all_contours.csv"
IMAGE_REPORT_CSV = INPUT_DIR / "image_processing.csv"
OUTPUT_DIR = PROJECT_ROOT / "runs" / "advanced_pcb_feature_analysis"

CATEGORIES = {
    "complete_pcb": True,
    "partial_pcb": False,
    "non_pcb": False,
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

V2_MIN_AREA_RATIO = 0.13
V2_MAX_AREA_RATIO = 0.98
V2_MIN_RECTANGULARITY = 0.20
POLYGON_APPROXIMATION_PERIMETER_FRACTION = 0.02

GROUPS = (
    "complete_pcb_correctly_detected",
    "partial_pcb_false_positive",
    "non_pcb_false_positive",
    "partial_pcb_correctly_rejected",
    "non_pcb_correctly_rejected",
    "complete_pcb_false_negative",
)

FEATURE_FIELDS = [
    "contour_area",
    "area_ratio",
    "rectangularity",
    "bbox_coverage_percent",
    "aspect_ratio",
    "solidity",
    "extent",
    "perimeter",
    "approx_polygon_vertex_count",
    "normalized_bbox_width",
    "normalized_bbox_height",
    "normalized_distance_left",
    "normalized_distance_top",
    "normalized_distance_right",
    "normalized_distance_bottom",
    "boundaries_touched",
    "convex_hull_area_ratio",
]

GROUP_STAT_FIELDS = [
    "group",
    "category",
    "images_in_group",
    "images_with_selected_candidate",
    "images_without_selected_candidate",
    "feature",
    "sample_count",
    "mean",
    "median",
    "minimum",
    "maximum",
    "standard_deviation_population",
]

SELECTED_FIELDS = [
    "relative_path",
    "filename",
    "category",
    "group",
    "expected_candidate",
    "actual_validator_candidate_found",
    "image_status",
    "selection_status",
    "external_contour_count",
    "selected_contour_index",
    "image_width",
    "image_height",
    "processed_width",
    "processed_height",
    "feature_coordinate_space",
    "bbox_x",
    "bbox_y",
    "bbox_width",
    "bbox_height",
    "touches_left_boundary",
    "touches_top_boundary",
    "touches_right_boundary",
    "touches_bottom_boundary",
    "convex_hull_area",
    *FEATURE_FIELDS,
]

CONTOUR_FEATURE_FIELDS = [
    "image_relative_path",
    "image_filename",
    "ground_truth_category",
    "group",
    "expected_candidate",
    "image_width",
    "image_height",
    "processed_width",
    "processed_height",
    "contour_index",
    "is_selected_v2_candidate",
    "coordinate_space",
    "bbox_x",
    "bbox_y",
    "bbox_width",
    "bbox_height",
    "touches_left_boundary",
    "touches_top_boundary",
    "touches_right_boundary",
    "touches_bottom_boundary",
    "convex_hull_area",
    *FEATURE_FIELDS,
]

UNREADABLE_FIELDS = [
    "relative_path",
    "filename",
    "category",
    "error",
]

PAIRWISE_GROUPS = (
    (
        "complete_pcb_correctly_detected",
        "partial_pcb_false_positive",
    ),
    (
        "complete_pcb_correctly_detected",
        "non_pcb_false_positive",
    ),
)

CHART_FEATURES = (
    ("aspect_ratio", "Aspect ratio", "Width / height"),
    ("solidity", "Solidity", "Contour area / convex hull area"),
    ("extent", "Extent", "Contour area / bounding rectangle area"),
    (
        "approx_polygon_vertex_count",
        "Approximate polygon vertex count",
        "Vertices (epsilon = 2% of perimeter)",
    ),
)


def read_csv_rows(path, required_fields):
    if not path.is_file():
        raise FileNotFoundError(f"Required input report not found: {path}")

    with path.open("r", newline="", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        columns = set(reader.fieldnames or [])
        missing = required_fields - columns
        if missing:
            raise ValueError(
                f"{path.name} is missing column(s): "
                + ", ".join(sorted(missing))
            )
        return list(reader)


def parse_bool(value, field_name, relative_path):
    text = str(value).strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no"}:
        return False
    raise ValueError(
        f"Invalid {field_name} for {relative_path}: {value!r}"
    )


def parse_float(value, field_name, relative_path):
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"Invalid {field_name} for {relative_path}: {value!r}"
        ) from error
    if not math.isfinite(number):
        raise ValueError(
            f"Non-finite {field_name} for {relative_path}: {value!r}"
        )
    return number


def safe_ratio(numerator, denominator):
    if denominator is None or denominator <= 0:
        return ""
    value = numerator / denominator
    return value if math.isfinite(value) else ""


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


def extract_contours(processed_image):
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
    return contours


def contour_features(contour, contour_index, image_width, image_height):
    contour_area = float(cv2.contourArea(contour))
    x, y, width, height = cv2.boundingRect(contour)
    bbox_area = width * height
    image_area = image_width * image_height

    perimeter = (
        float(cv2.arcLength(contour, True))
        if len(contour) > 0
        else 0.0
    )
    hull = cv2.convexHull(contour) if len(contour) > 0 else None
    hull_area = (
        float(cv2.contourArea(hull))
        if hull is not None and len(hull) > 0
        else 0.0
    )

    if perimeter > 0 and len(contour) > 0:
        epsilon = POLYGON_APPROXIMATION_PERIMETER_FRACTION * perimeter
        approximation = cv2.approxPolyDP(contour, epsilon, True)
        vertex_count = int(len(approximation))
    else:
        vertex_count = 0

    distance_left = max(0, x)
    distance_top = max(0, y)
    distance_right = max(0, image_width - (x + width))
    distance_bottom = max(0, image_height - (y + height))

    rectangularity = safe_ratio(contour_area, bbox_area)
    return {
        "contour_index": contour_index,
        "contour_area": contour_area,
        "area_ratio": safe_ratio(contour_area, image_area),
        "rectangularity": rectangularity,
        "bbox_coverage_percent": (
            bbox_area / image_area * 100 if image_area > 0 else ""
        ),
        "bbox_x": int(x),
        "bbox_y": int(y),
        "bbox_width": int(width),
        "bbox_height": int(height),
        "aspect_ratio": safe_ratio(width, height),
        "solidity": safe_ratio(contour_area, hull_area),
        "extent": rectangularity,
        "perimeter": perimeter,
        "approx_polygon_vertex_count": vertex_count,
        "normalized_bbox_width": safe_ratio(width, image_width),
        "normalized_bbox_height": safe_ratio(height, image_height),
        "normalized_distance_left": safe_ratio(distance_left, image_width),
        "normalized_distance_top": safe_ratio(distance_top, image_height),
        "normalized_distance_right": safe_ratio(distance_right, image_width),
        "normalized_distance_bottom": safe_ratio(
            distance_bottom,
            image_height,
        ),
        "touches_left_boundary": x <= 0,
        "touches_top_boundary": y <= 0,
        "touches_right_boundary": x + width >= image_width,
        "touches_bottom_boundary": y + height >= image_height,
        "boundaries_touched": sum(
            (
                x <= 0,
                y <= 0,
                x + width >= image_width,
                y + height >= image_height,
            )
        ),
        "convex_hull_area": hull_area,
        "convex_hull_area_ratio": safe_ratio(hull_area, image_area),
        "coordinate_space": "processed_image_pixels",
    }


def select_largest_v2_candidate(contour_rows, validator_input_valid):
    if not validator_input_valid:
        return None

    best = None
    best_area = 0.0
    for row in contour_rows:
        area = row["contour_area"]
        if area <= 0:
            continue

        area_ratio = row["area_ratio"]
        if not (
            area_ratio >= V2_MIN_AREA_RATIO
            and area_ratio <= V2_MAX_AREA_RATIO
        ):
            continue

        bbox_area = row["bbox_width"] * row["bbox_height"]
        if bbox_area == 0:
            continue
        if row["extent"] < V2_MIN_RECTANGULARITY:
            continue

        if area > best_area:
            best_area = area
            best = row

    return best


def candidate_group(category, expected, predicted):
    if category == "complete_pcb":
        return (
            "complete_pcb_correctly_detected"
            if predicted
            else "complete_pcb_false_negative"
        )
    if category == "partial_pcb":
        return (
            "partial_pcb_false_positive"
            if predicted
            else "partial_pcb_correctly_rejected"
        )
    if category == "non_pcb":
        return (
            "non_pcb_false_positive"
            if predicted
            else "non_pcb_correctly_rejected"
        )
    return "unclassified"


def category_for_group(group):
    return next(
        (category for category in CATEGORIES if group.startswith(f"{category}_")),
        "unclassified",
    )


def same_number(left, right, tolerance=1e-7):
    try:
        return math.isclose(
            float(left),
            float(right),
            rel_tol=1e-9,
            abs_tol=tolerance,
        )
    except (TypeError, ValueError):
        return False


def compare_reprocessed_contours(relative_path, new_contours, saved_rows):
    issues = []
    saved_by_index = {}
    for saved_row in saved_rows:
        index = int(saved_row["contour_index"])
        if index in saved_by_index:
            issues.append(
                f"{relative_path}: duplicate saved contour index {index}"
            )
        saved_by_index[index] = saved_row

    new_indices = {row["contour_index"] for row in new_contours}
    saved_indices = set(saved_by_index)
    if new_indices != saved_indices:
        issues.append(
            f"{relative_path}: contour index set changed "
            f"(saved={len(saved_indices)}, reprocessed={len(new_indices)})"
        )

    integer_fields = (
        ("bbox_x", "bbox_x"),
        ("bbox_y", "bbox_y"),
        ("bbox_width", "bbox_width"),
        ("bbox_height", "bbox_height"),
    )
    float_fields = (
        ("contour_area", "contour_area"),
        ("area_ratio", "area_ratio"),
        ("rectangularity", "rectangularity"),
    )

    for contour_row in new_contours:
        index = contour_row["contour_index"]
        saved = saved_by_index.get(index)
        if saved is None:
            continue

        for saved_field, new_field in integer_fields:
            try:
                values_match = int(saved[saved_field]) == contour_row[new_field]
            except (TypeError, ValueError):
                values_match = False
            if not values_match:
                issues.append(
                    f"{relative_path}: contour {index} {saved_field} "
                    "differs from saved contour data"
                )

        for saved_field, new_field in float_fields:
            if not same_number(saved[saved_field], contour_row[new_field]):
                issues.append(
                    f"{relative_path}: contour {index} {saved_field} "
                    "differs from saved contour data"
                )

        try:
            saved_selected = parse_bool(
                saved["selected_by_v2_baseline"],
                "selected_by_v2_baseline",
                relative_path,
            )
        except ValueError as error:
            issues.append(str(error))
            continue
        new_selected = contour_row["is_selected_v2_candidate"]
        if saved_selected != new_selected:
            issues.append(
                f"{relative_path}: contour {index} baseline-selection "
                "flag differs from saved contour data"
            )

    return issues


def blank_selected_row(info, group, image_status, selection_status):
    row = {field: "" for field in SELECTED_FIELDS}
    row.update(
        {
            "relative_path": info["relative_path"],
            "filename": info["filename"],
            "category": info["category"],
            "group": group,
            "expected_candidate": info["expected_candidate"],
            "actual_validator_candidate_found": (
                info.get("actual_validator_candidate_found", "")
            ),
            "image_status": image_status,
            "selection_status": selection_status,
            "external_contour_count": info.get("external_contour_count", ""),
            "selected_contour_index": "",
            "image_width": info.get("image_width", ""),
            "image_height": info.get("image_height", ""),
            "processed_width": info.get("processed_width", ""),
            "processed_height": info.get("processed_height", ""),
            "feature_coordinate_space": "processed_image_pixels",
        }
    )
    return row


def image_path_from_relative(relative_path):
    return DATASET_DIR.joinpath(*PurePosixPath(relative_path).parts)


def analyze_manifest_image(
    info,
    saved_contours,
    validator,
    contour_feature_rows,
    integrity_issues,
    unreadable_rows,
):
    relative_path = info["relative_path"]
    category = info["category"]
    expected = CATEGORIES[category]
    saved_expected = parse_bool(
        info["expected_candidate"],
        "expected_candidate",
        relative_path,
    )
    if saved_expected != expected:
        integrity_issues.append(
            f"{relative_path}: saved expected label does not match category"
        )

    image_status = info["image_status"].strip().lower()
    if image_status == "unreadable":
        group = "unreadable"
        selected_row = blank_selected_row(
            info,
            group,
            "unreadable",
            "unavailable",
        )
        unreadable_rows.append(
            {
                "relative_path": relative_path,
                "filename": info["filename"],
                "category": category,
                "error": info.get("error", "Marked unreadable in source report"),
            }
        )
        if saved_contours:
            integrity_issues.append(
                f"{relative_path}: source report marks image unreadable "
                "but contour rows exist"
            )
        return selected_row, None

    if image_status != "analyzed":
        integrity_issues.append(
            f"{relative_path}: unexpected image_status {info['image_status']!r}"
        )
        selected_row = blank_selected_row(
            info,
            "unclassified",
            image_status,
            "source_status_invalid",
        )
        return selected_row, None

    image_path = image_path_from_relative(relative_path)
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        error = "cv2.imread returned None during feature analysis"
        unreadable_rows.append(
            {
                "relative_path": relative_path,
                "filename": info["filename"],
                "category": category,
                "error": error,
            }
        )
        integrity_issues.append(
            f"{relative_path}: readable in source report but unreadable now"
        )
        selected_row = blank_selected_row(
            info,
            "unreadable",
            "unreadable",
            "unavailable",
        )
        return selected_row, None

    image_height, image_width = image.shape[:2]
    processed = resize_for_validator(image)
    processed_height, processed_width = processed.shape[:2]
    validator_result = validator.validate(image)
    validator_input_valid = image_height >= 100 and image_width >= 100

    if (
        int(info["image_width"]) != image_width
        or int(info["image_height"]) != image_height
    ):
        integrity_issues.append(
            f"{relative_path}: source dimensions differ from image report"
        )
    if (
        int(info["processed_width"]) != processed_width
        or int(info["processed_height"]) != processed_height
    ):
        integrity_issues.append(
            f"{relative_path}: processed dimensions differ from image report"
        )

    contours = extract_contours(processed)
    contour_rows = [
        contour_features(contour, index, processed_width, processed_height)
        for index, contour in enumerate(contours)
    ]
    v2_candidate = select_largest_v2_candidate(
        contour_rows,
        validator_input_valid,
    )
    for contour_row in contour_rows:
        contour_row["is_selected_v2_candidate"] = (
            v2_candidate is not None
            and contour_row["contour_index"]
            == v2_candidate["contour_index"]
        )
    actual_candidate_found = validator_result["candidate_found"]

    if len(contours) != int(info["external_contour_count"]):
        integrity_issues.append(
            f"{relative_path}: external contour count differs from image report "
            f"(saved={info['external_contour_count']}, "
            f"reprocessed={len(contours)})"
        )

    integrity_issues.extend(
        compare_reprocessed_contours(
            relative_path,
            contour_rows,
            saved_contours,
        )
    )

    if actual_candidate_found != (v2_candidate is not None):
        integrity_issues.append(
            f"{relative_path}: actual validator prediction "
            f"{actual_candidate_found} differs from reprocessed selection "
            f"{v2_candidate is not None}"
        )

    try:
        saved_prediction = parse_bool(
            info["actual_validator_candidate_found"],
            "actual_validator_candidate_found",
            relative_path,
        )
        if saved_prediction != actual_candidate_found:
            integrity_issues.append(
                f"{relative_path}: actual validator prediction differs "
                "from saved image report"
            )
    except ValueError as error:
        integrity_issues.append(str(error))

    saved_selected_index = info["simulated_v2_selected_contour_index"].strip()
    selected_index = (
        v2_candidate["contour_index"] if v2_candidate is not None else None
    )
    if saved_selected_index:
        try:
            if selected_index != int(saved_selected_index):
                integrity_issues.append(
                    f"{relative_path}: selected contour index differs "
                    "from saved image report"
                )
        except ValueError:
            integrity_issues.append(
                f"{relative_path}: invalid saved selected contour index "
                f"{saved_selected_index!r}"
            )
    elif selected_index is not None:
        integrity_issues.append(
            f"{relative_path}: reprocessing found a V2 candidate but "
            "the saved image report has no selected index"
        )

    actual_candidate = validator_result.get("candidate")
    if v2_candidate is not None and actual_candidate is not None:
        candidate_matches = (
            actual_candidate["x"] == v2_candidate["bbox_x"]
            and actual_candidate["y"] == v2_candidate["bbox_y"]
            and actual_candidate["width"] == v2_candidate["bbox_width"]
            and actual_candidate["height"] == v2_candidate["bbox_height"]
            and actual_candidate["area_ratio"]
            == round(v2_candidate["area_ratio"], 4)
            and actual_candidate["rectangularity"]
            == round(v2_candidate["extent"], 4)
        )
        if not candidate_matches:
            integrity_issues.append(
                f"{relative_path}: selected candidate geometry differs "
                "from actual validator result"
            )

    group = candidate_group(category, expected, actual_candidate_found)
    is_selection_verified = (
        (v2_candidate is None and actual_candidate is None)
        or (
            v2_candidate is not None
            and actual_candidate is not None
            and candidate_matches
            and actual_candidate_found
        )
    )
    selection_status = (
        "verified"
        if is_selection_verified
        else "selection_mismatch"
    )

    for contour_row in contour_rows:
        contour_row.update(
            {
                "image_relative_path": relative_path,
                "image_filename": info["filename"],
                "ground_truth_category": category,
                "group": group,
                "expected_candidate": expected,
                "image_width": image_width,
                "image_height": image_height,
                "processed_width": processed_width,
                "processed_height": processed_height,
                "is_selected_v2_candidate": (
                    is_selection_verified
                    and v2_candidate is not None
                    and contour_row["contour_index"] == selected_index
                ),
            }
        )
        contour_feature_rows.append(contour_row)

    selected_row = blank_selected_row(
        {
            **info,
            "actual_validator_candidate_found": actual_candidate_found,
            "image_width": image_width,
            "image_height": image_height,
            "processed_width": processed_width,
            "processed_height": processed_height,
        },
        group,
        "analyzed",
        selection_status,
    )
    selected_row["external_contour_count"] = len(contours)

    if v2_candidate is not None and is_selection_verified:
        selected_row["selected_contour_index"] = selected_index
        for field in (
            "bbox_x",
            "bbox_y",
            "bbox_width",
            "bbox_height",
            "touches_left_boundary",
            "touches_top_boundary",
            "touches_right_boundary",
            "touches_bottom_boundary",
            "convex_hull_area",
        ):
            selected_row[field] = v2_candidate[field]
        for feature in FEATURE_FIELDS:
            selected_row[feature] = v2_candidate.get(feature, "")
    elif v2_candidate is None:
        selected_row["selection_status"] = "no_v2_candidate"

    return selected_row, {
        "contours": contour_rows,
        "category": category,
        "group": group,
        "candidate_selected": (
            v2_candidate is not None and is_selection_verified
        ),
    }


def feature_values_by_group(selected_rows):
    grouped = defaultdict(list)
    for row in selected_rows:
        if (
            row["image_status"] == "analyzed"
            and row["selection_status"] == "verified"
            and row["selected_contour_index"] != ""
        ):
            grouped[row["group"]].append(row)
    return grouped


def calculate_group_statistics(selected_rows):
    grouped = feature_values_by_group(selected_rows)
    images_per_group = Counter(
        row["group"]
        for row in selected_rows
        if row["image_status"] == "analyzed"
    )
    output_rows = []

    for group in GROUPS:
        candidates = grouped.get(group, [])
        category = category_for_group(group)
        for feature in FEATURE_FIELDS:
            values = [
                float(row[feature])
                for row in candidates
                if row.get(feature, "") != ""
                and math.isfinite(float(row[feature]))
            ]
            if values:
                mean = statistics.mean(values)
                median = statistics.median(values)
                minimum = min(values)
                maximum = max(values)
                stddev = statistics.pstdev(values)
            else:
                mean = median = minimum = maximum = stddev = ""

            output_rows.append(
                {
                    "group": group,
                    "category": category,
                    "images_in_group": images_per_group[group],
                    "images_with_selected_candidate": len(candidates),
                    "images_without_selected_candidate": (
                        images_per_group[group] - len(candidates)
                    ),
                    "feature": feature,
                    "sample_count": len(values),
                    "mean": mean,
                    "median": median,
                    "minimum": minimum,
                    "maximum": maximum,
                    "standard_deviation_population": stddev,
                }
            )

    return output_rows, grouped


def cliffs_delta(first, second):
    greater = 0
    less = 0
    for left in first:
        for right in second:
            if left > right:
                greater += 1
            elif left < right:
                less += 1

    pair_count = len(first) * len(second)
    return (greater - less) / pair_count if pair_count else ""


def range_overlap_fraction(first, second):
    if not first or not second:
        return ""

    first_min, first_max = min(first), max(first)
    second_min, second_max = min(second), max(second)
    intersection = max(
        0.0,
        min(first_max, second_max) - max(first_min, second_min),
    )
    union_span = max(first_max, second_max) - min(first_min, second_min)
    if union_span == 0:
        return 1.0 if first_min == second_min else 0.0
    return intersection / union_span


def build_pairwise_feature_comparisons(grouped):
    comparisons = {}
    for first_group, second_group in PAIRWISE_GROUPS:
        first_rows = grouped.get(first_group, [])
        second_rows = grouped.get(second_group, [])
        feature_results = []

        for feature in FEATURE_FIELDS:
            first_values = [
                float(row[feature])
                for row in first_rows
                if row.get(feature, "") != ""
            ]
            second_values = [
                float(row[feature])
                for row in second_rows
                if row.get(feature, "") != ""
            ]
            if not first_values or not second_values:
                continue

            delta = cliffs_delta(first_values, second_values)
            feature_results.append(
                {
                    "feature": feature,
                    "first_n": len(first_values),
                    "second_n": len(second_values),
                    "first_median": statistics.median(first_values),
                    "second_median": statistics.median(second_values),
                    "median_difference_first_minus_second": (
                        statistics.median(first_values)
                        - statistics.median(second_values)
                    ),
                    "cliffs_delta": delta,
                    "absolute_cliffs_delta": abs(delta),
                    "range_overlap_fraction": range_overlap_fraction(
                        first_values,
                        second_values,
                    ),
                }
            )

        comparisons[(first_group, second_group)] = sorted(
            feature_results,
            key=lambda result: (
                -result["absolute_cliffs_delta"],
                result["range_overlap_fraction"],
                result["feature"],
            ),
        )

    return comparisons


def save_boxplot_chart(selected_rows, feature, title, ylabel, output_path):
    groups = feature_values_by_group(selected_rows)
    plot_groups = []
    data = []
    labels = []

    for group in GROUPS:
        values = [
            float(row[feature])
            for row in groups.get(group, [])
            if row.get(feature, "") != ""
        ]
        if values:
            plot_groups.append(group)
            data.append(values)
            labels.append(group.replace("_", "\n"))

    figure, axis = plt.subplots(figsize=(11, 6))
    if data:
        axis.boxplot(
            data,
            tick_labels=labels,
            showmeans=True,
            showfliers=True,
        )
        axis.tick_params(axis="x", labelrotation=25)
        axis.set_ylabel(ylabel)
        axis.set_title(
            f"{title}\nSelected V2 candidates; distributions may overlap"
        )
        axis.grid(axis="y", alpha=0.25)
    else:
        axis.text(
            0.5,
            0.5,
            "No selected candidate measurements available",
            ha="center",
            va="center",
        )
        axis.set_title(title)
        axis.set_axis_off()

    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def save_boundary_distance_chart(selected_rows, output_path):
    groups = feature_values_by_group(selected_rows)
    sides = (
        ("normalized_distance_left", "Left"),
        ("normalized_distance_top", "Top"),
        ("normalized_distance_right", "Right"),
        ("normalized_distance_bottom", "Bottom"),
    )
    data = []
    labels = []

    for group in GROUPS:
        short_group = {
            "complete_pcb_correctly_detected": "Complete TP",
            "partial_pcb_false_positive": "Partial FP",
            "non_pcb_false_positive": "Non-PCB FP",
            "partial_pcb_correctly_rejected": "Partial TN",
            "non_pcb_correctly_rejected": "Non-PCB TN",
            "complete_pcb_false_negative": "Complete FN",
        }.get(group, group)
        for feature, side_label in sides:
            values = [
                float(row[feature])
                for row in groups.get(group, [])
                if row.get(feature, "") != ""
            ]
            if values:
                data.append(values)
                labels.append(f"{short_group}\n{side_label}")

    figure, axis = plt.subplots(figsize=(15, 7))
    if data:
        axis.boxplot(
            data,
            tick_labels=labels,
            showmeans=True,
            showfliers=True,
        )
        axis.tick_params(axis="x", labelrotation=35)
        axis.set_ylabel("Distance / corresponding processed image dimension")
        axis.set_title(
            "Normalized candidate-to-boundary distances\n"
            "Selected V2 candidates; lower values indicate nearer edges"
        )
        axis.grid(axis="y", alpha=0.25)
    else:
        axis.text(
            0.5,
            0.5,
            "No selected candidate measurements available",
            ha="center",
            va="center",
        )
        axis.set_title("Normalized boundary distances")
        axis.set_axis_off()

    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def format_stat(value):
    if value == "":
        return "n/a"
    return f"{float(value):.4f}"


def create_summary(
    selected_rows,
    contour_rows,
    group_statistics,
    grouped,
    pairwise_comparisons,
    integrity_issues,
    unreadable_rows,
    chart_paths,
):
    analyzed_images = [
        row for row in selected_rows if row["image_status"] == "analyzed"
    ]
    no_candidate_rows = [
        row
        for row in analyzed_images
        if row["selection_status"] == "no_v2_candidate"
    ]
    no_contour_count = sum(
        int(row["external_contour_count"]) == 0 for row in analyzed_images
    )

    lines = [
        "ADVANCED PCB GEOMETRIC FEATURE ANALYSIS",
        "",
        f"Source contour report: {CONTOURS_CSV}",
        f"Source image report: {IMAGE_REPORT_CSV}",
        "Contour coordinates and bounding boxes use processed_image_pixels.",
        (
            "Preprocessing: V2 resize, grayscale, 5x5 Gaussian blur, "
            "Canny(50,150), 11x11 rectangular closing (2 iterations), "
            "RETR_EXTERNAL."
        ),
        (
            "V2 baseline selection: largest positive-area contour with "
            "area ratio 0.13-0.98 and rectangularity >=0.20."
        ),
        (
            "Polygon approximation: cv2.approxPolyDP epsilon is "
            f"{POLYGON_APPROXIMATION_PERIMETER_FRACTION:.0%} of closed "
            "contour perimeter."
        ),
        "",
        "DATA AND SELECTION CHECKS",
        f"Images in image report: {len(selected_rows)}",
        f"Readable images reprocessed: {len(analyzed_images)}",
        f"External contours reprocessed: {len(contour_rows)}",
        f"Unreadable images: {len(unreadable_rows)}",
        f"Images with no external contours: {no_contour_count}",
        f"Images without a V2-selected candidate: {len(no_candidate_rows)}",
        f"Source/reprocessing integrity issues: {len(integrity_issues)}",
    ]

    if no_candidate_rows:
        lines.append("Images without a selected candidate:")
        lines.extend(
            f"  {row['relative_path']}" for row in no_candidate_rows
        )
    if unreadable_rows:
        lines.append("Unreadable images:")
        lines.extend(
            f"  {row['relative_path']}: {row['error']}"
            for row in unreadable_rows
        )
    if integrity_issues:
        lines.append("Integrity/selection discrepancies:")
        lines.extend(f"  {issue}" for issue in integrity_issues)
    else:
        lines.append(
            "Reprocessed contour geometry and selected candidates match "
            "the saved verified V2 reports."
        )

    lines.extend(
        [
            "",
            "SELECTED-CANDIDATE GROUPS",
            "group | images | selected candidates | no candidate",
        ]
    )
    for group in GROUPS:
        group_images = [
            row
            for row in analyzed_images
            if row["group"] == group
        ]
        selected_count = len(grouped.get(group, []))
        lines.append(
            f"{group} | {len(group_images)} | {selected_count} | "
            f"{len(group_images) - selected_count}"
        )

    lines.extend(
        [
            "",
            "FEATURE DISCRIMINATION (DESCRIPTIVE)",
            (
                "Ranked by absolute Cliff's delta, then min-max range "
                "overlap. Delta compares the first group against the second; "
                "range overlap is interval overlap divided by the union span."
            ),
            (
                "These are exploratory descriptive contrasts, not statistical "
                "proof or deployment criteria."
            ),
        ]
    )

    for first_group, second_group in PAIRWISE_GROUPS:
        comparisons = pairwise_comparisons[(first_group, second_group)]
        lines.append(f"\n{first_group} vs {second_group}")
        lines.append(
            "feature | n(first/second) | median(first/second) | "
            "median delta | Cliff's delta | range overlap"
        )
        if not comparisons:
            lines.append("  No comparable selected-candidate features.")
            continue

        for comparison in comparisons[:8]:
            lines.append(
                f"{comparison['feature']} | "
                f"{comparison['first_n']}/{comparison['second_n']} | "
                f"{format_stat(comparison['first_median'])}/"
                f"{format_stat(comparison['second_median'])} | "
                f"{format_stat(comparison['median_difference_first_minus_second'])} | "
                f"{format_stat(comparison['cliffs_delta'])} | "
                f"{format_stat(comparison['range_overlap_fraction'])}"
            )

    lines.extend(
        [
            "",
            "FEATURE DEFINITIONS",
            "- Aspect ratio = bounding-box width / bounding-box height.",
            "- Solidity = contour area / convex hull area.",
            "- Extent = contour area / bounding rectangle area.",
            (
                "- Bounding-box coverage = bounding rectangle area / image area "
                "(percentage); it is not extent."
            ),
            "- Convex hull area ratio = convex hull area / processed image area.",
            (
                "- Normalized bbox dimensions and edge distances divide "
                "processed-pixel measurements by processed image width or height."
            ),
            (
                "- Perimeter is measured in processed-image pixels; it is not "
                "scale-normalized."
            ),
            (
                "- Invalid or zero-denominator ratios are blank. Images with "
                "no V2 candidate have no selected-candidate features."
            ),
            (
                "- Boxplots show the selected-candidate distributions; "
                "substantial overlap means a feature alone may not distinguish "
                "the groups."
            ),
            "",
            "CHARTS",
        ]
    )
    lines.extend(f"- {path.name}" for path in chart_paths)
    lines.extend(
        [
            "",
            "LIMITATIONS",
            (
                "- This is a descriptive analysis of the current labeled "
                "evaluation dataset, not evidence of generalization to unseen "
                "PCB images."
            ),
            (
                "- No classifier is trained, no new thresholds are applied, "
                "and no feature is selected as suitable for deployment."
            ),
        ]
    )

    return "\n".join(lines) + "\n"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    contour_manifest_rows = read_csv_rows(
        CONTOURS_CSV,
        {
            "image_relative_path",
            "contour_index",
            "contour_area",
            "area_ratio",
            "bbox_x",
            "bbox_y",
            "bbox_width",
            "bbox_height",
            "rectangularity",
            "selected_by_v2_baseline",
            "coordinate_space",
        },
    )
    image_manifest_rows = read_csv_rows(
        IMAGE_REPORT_CSV,
        {
            "relative_path",
            "filename",
            "category",
            "expected_candidate",
            "image_status",
            "image_width",
            "image_height",
            "processed_width",
            "processed_height",
            "external_contour_count",
            "actual_validator_candidate_found",
            "simulated_v2_selected_contour_index",
        },
    )

    contour_manifest = defaultdict(list)
    for row in contour_manifest_rows:
        contour_manifest[row["image_relative_path"]].append(row)

    validator = PCBPresenceValidator()
    contour_feature_rows = []
    selected_rows = []
    unreadable_rows = []
    integrity_issues = []

    for info in image_manifest_rows:
        category = info["category"]
        if category not in CATEGORIES:
            integrity_issues.append(
                f"{info['relative_path']}: unexpected category {category!r}"
            )
            selected_rows.append(
                blank_selected_row(
                    info,
                    "unclassified",
                    info["image_status"],
                    "invalid_category",
                )
            )
            continue

        selected_row, _ = analyze_manifest_image(
            info,
            contour_manifest.get(info["relative_path"], []),
            validator,
            contour_feature_rows,
            integrity_issues,
            unreadable_rows,
        )
        selected_rows.append(selected_row)

    grouped = feature_values_by_group(selected_rows)
    group_statistics, grouped = calculate_group_statistics(selected_rows)
    pairwise_comparisons = build_pairwise_feature_comparisons(grouped)

    chart_paths = []
    for feature, title, ylabel in CHART_FEATURES:
        chart_path = OUTPUT_DIR / f"{feature}_by_group.png"
        save_boxplot_chart(
            selected_rows,
            feature,
            title,
            ylabel,
            chart_path,
        )
        chart_paths.append(chart_path)

    boundary_chart_path = (
        OUTPUT_DIR / "normalized_boundary_distances_by_group.png"
    )
    save_boundary_distance_chart(selected_rows, boundary_chart_path)
    chart_paths.append(boundary_chart_path)

    contour_features_path = OUTPUT_DIR / "all_contour_features.csv"
    selected_features_path = OUTPUT_DIR / "selected_candidate_features.csv"
    group_statistics_path = OUTPUT_DIR / "feature_group_statistics.csv"
    unreadable_path = OUTPUT_DIR / "unreadable_images.csv"
    summary_path = OUTPUT_DIR / "feature_analysis_summary.txt"

    write_csv(
        contour_features_path,
        CONTOUR_FEATURE_FIELDS,
        contour_feature_rows,
    )
    write_csv(selected_features_path, SELECTED_FIELDS, selected_rows)
    write_csv(
        group_statistics_path,
        GROUP_STAT_FIELDS,
        group_statistics,
    )
    write_csv(unreadable_path, UNREADABLE_FIELDS, unreadable_rows)
    summary_path.write_text(
        create_summary(
            selected_rows,
            contour_feature_rows,
            group_statistics,
            grouped,
            pairwise_comparisons,
            integrity_issues,
            unreadable_rows,
            chart_paths,
        ),
        encoding="utf-8",
    )

    print(f"All contour features saved: {contour_features_path}")
    print(f"Selected candidate features saved: {selected_features_path}")
    print(f"Feature group statistics saved: {group_statistics_path}")
    print(f"Unreadable images saved: {unreadable_path}")
    print(f"Feature analysis summary saved: {summary_path}")
    print(f"Charts saved in: {OUTPUT_DIR}")
    print(
        f"Images analyzed: {len(selected_rows)}; "
        f"contours analyzed: {len(contour_feature_rows)}; "
        f"integrity issues: {len(integrity_issues)}; "
        f"unreadable: {len(unreadable_rows)}"
    )


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
