import csv
import math
import sys
from collections import Counter
from pathlib import Path, PurePosixPath

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.validation.pcb_presence_validator import PCBPresenceValidator


ERROR_ANALYSIS_CSV = (
    PROJECT_ROOT
    / "runs"
    / "v3_multifeature_experiment"
    / "error_analysis"
    / "error_analysis.csv"
)
FEATURES_CSV = (
    PROJECT_ROOT
    / "runs"
    / "advanced_pcb_feature_analysis"
    / "selected_candidate_features.csv"
)
OUTPUT_DIR = (
    PROJECT_ROOT
    / "runs"
    / "v3_multifeature_experiment"
    / "contour_visual_investigation"
)

EXPECTED_V2 = {"TP": 84, "FP": 33, "TN": 16, "FN": 0}
EXPECTED_V3 = {"TP": 79, "FP": 16, "TN": 33, "FN": 5}
EXPECTED_GROUP_COUNTS = {
    "complete_pcb_v3_false_negative": 5,
    "negative_false_positive_eliminated_by_v3": 17,
    "negative_false_positive_remaining_in_v3": 16,
}

GROUP_TITLES = {
    "complete_pcb_v3_false_negative": "Complete PCB rejected by V3",
    "negative_false_positive_eliminated_by_v3": "V2 false positive eliminated by V3",
    "negative_false_positive_remaining_in_v3": "False positive remaining in V3",
}
GROUP_OUTPUTS = {
    "complete_pcb_v3_false_negative": "false_negative_contour_analysis.png",
    "negative_false_positive_eliminated_by_v3": (
        "eliminated_false_positive_contours.png"
    ),
    "negative_false_positive_remaining_in_v3": (
        "remaining_false_positive_contours.png"
    ),
}

CSV_FIELDS = [
    "filename",
    "full_image_path",
    "relative_path",
    "ground_truth_category",
    "comparison_group",
    "v2_prediction",
    "v3_prediction",
    "cross_validation_fold",
    "source_group",
    "training_fold_solidity_threshold",
    "original_width",
    "original_height",
    "processed_width",
    "processed_height",
    "external_contour_count",
    "v2_qualifying_contour_count",
    "selected_contour_index",
    "selected_contour_area",
    "selected_contour_area_ratio",
    "selected_contour_solidity",
    "selected_contour_extent",
    "selected_contour_aspect_ratio",
    "selected_contour_perimeter",
    "bbox_x",
    "bbox_y",
    "bbox_width",
    "bbox_height",
    "bbox_coverage_percent",
    "touches_left_boundary",
    "touches_top_boundary",
    "touches_right_boundary",
    "touches_bottom_boundary",
    "boundaries_touched",
    "v2_candidate_matches",
    "feature_csv_measurements_match",
]

FLOAT_FEATURES = {
    "contour_area": "contour_area",
    "area_ratio": "area_ratio",
    "solidity": "solidity",
    "extent": "extent",
    "aspect_ratio": "aspect_ratio",
    "perimeter": "perimeter",
    "bbox_coverage_percent": "bbox_coverage_percent",
}
INTEGER_FEATURES = {
    "bbox_x": "bbox_x",
    "bbox_y": "bbox_y",
    "bbox_width": "bbox_width",
    "bbox_height": "bbox_height",
}
BOUNDARY_FEATURES = (
    ("touches_left_boundary", "touches_left_boundary"),
    ("touches_top_boundary", "touches_top_boundary"),
    ("touches_right_boundary", "touches_right_boundary"),
    ("touches_bottom_boundary", "touches_bottom_boundary"),
)


def read_csv(path, required_fields):
    if not path.is_file():
        raise FileNotFoundError(f"Required input CSV not found: {path}")
    with path.open("r", newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        columns = set(reader.fieldnames or [])
        missing = required_fields - columns
        if missing:
            raise ValueError(
                f"{path.name} is missing required columns: "
                + ", ".join(sorted(missing))
            )
        return list(reader)


def parse_bool(value, field):
    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "yes"}:
        return True
    if normalized in {"false", "0", "no"}:
        return False
    raise ValueError(f"Invalid boolean value for {field}: {value!r}")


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


def preprocess_and_find_contours(image):
    processed = resize_for_validator(image)
    gray = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)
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
    return processed, edges, closed, contours


def measure_contour(contour, index, image_width, image_height):
    area = float(cv2.contourArea(contour))
    x, y, width, height = cv2.boundingRect(contour)
    bbox_area = width * height
    image_area = image_width * image_height
    hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
    perimeter = float(cv2.arcLength(contour, True))

    return {
        "contour_index": index,
        "contour_area": area,
        "area_ratio": area / image_area if image_area else 0.0,
        "solidity": area / hull_area if hull_area > 0 else 0.0,
        "extent": area / bbox_area if bbox_area > 0 else 0.0,
        "aspect_ratio": width / height if height > 0 else 0.0,
        "perimeter": perimeter,
        "bbox_x": int(x),
        "bbox_y": int(y),
        "bbox_width": int(width),
        "bbox_height": int(height),
        "bbox_coverage_percent": (
            bbox_area / image_area * 100 if image_area else 0.0
        ),
        "touches_left_boundary": x <= 0,
        "touches_top_boundary": y <= 0,
        "touches_right_boundary": x + width >= image_width,
        "touches_bottom_boundary": y + height >= image_height,
    }


def is_v2_eligible(measurement, validator):
    if measurement["contour_area"] <= 0:
        return False
    if not (
        validator.min_area_ratio
        <= measurement["area_ratio"]
        <= validator.max_area_ratio
    ):
        return False
    if measurement["bbox_width"] * measurement["bbox_height"] == 0:
        return False
    return (
        measurement["extent"] >= validator.min_rectangularity
    )


def select_largest_v2_candidate(measurements, validator):
    selected = None
    best_area = 0.0
    for measurement in measurements:
        if not is_v2_eligible(measurement, validator):
            continue
        if measurement["contour_area"] > best_area:
            best_area = measurement["contour_area"]
            selected = measurement
    return selected


def compare_feature_csv(measurement, feature_row):
    mismatches = []
    for measured_key, csv_key in FLOAT_FEATURES.items():
        expected = float(feature_row[csv_key])
        actual = float(measurement[measured_key])
        if not math.isclose(actual, expected, rel_tol=1e-8, abs_tol=1e-6):
            mismatches.append(
                f"{csv_key}: reproduced={actual:.12g}, saved={expected:.12g}"
            )

    for measured_key, csv_key in INTEGER_FEATURES.items():
        expected = int(feature_row[csv_key])
        actual = int(measurement[measured_key])
        if actual != expected:
            mismatches.append(
                f"{csv_key}: reproduced={actual}, saved={expected}"
            )

    for measured_key, csv_key in BOUNDARY_FEATURES:
        expected = parse_bool(feature_row[csv_key], csv_key)
        actual = bool(measurement[measured_key])
        if actual != expected:
            mismatches.append(
                f"{csv_key}: reproduced={actual}, saved={expected}"
            )

    if int(feature_row["selected_contour_index"]) != measurement["contour_index"]:
        mismatches.append(
            "selected_contour_index: "
            f"reproduced={measurement['contour_index']}, "
            f"saved={feature_row['selected_contour_index']}"
        )
    return mismatches


def verify_actual_validator(measurement, validator_result):
    if measurement is None:
        return not validator_result.get("candidate_found", False), []

    if not validator_result.get("candidate_found", False):
        return False, ["validator rejected reproduced V2 candidate"]
    actual = validator_result["candidate"]
    expected = {
        "x": measurement["bbox_x"],
        "y": measurement["bbox_y"],
        "width": measurement["bbox_width"],
        "height": measurement["bbox_height"],
        "area_ratio": round(measurement["area_ratio"], 4),
        "rectangularity": round(measurement["extent"], 4),
    }
    mismatches = [
        f"{key}: reproduced={expected[key]!r}, validator={actual.get(key)!r}"
        for key in expected
        if actual.get(key) != expected[key]
    ]
    return not mismatches, mismatches


def process_image(record, feature_row, validator):
    image_path = Path(record["full_image_path"])
    if not image_path.is_file():
        raise FileNotFoundError(f"Selected source image is missing: {image_path}")
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Selected source image is unreadable: {image_path}")

    height, width = image.shape[:2]
    processed, edges, closed, contours = preprocess_and_find_contours(image)
    processed_height, processed_width = processed.shape[:2]
    measurements = [
        measure_contour(contour, index, processed_width, processed_height)
        for index, contour in enumerate(contours)
    ]
    qualifying_count = sum(
        is_v2_eligible(measurement, validator) for measurement in measurements
    )
    selected = select_largest_v2_candidate(measurements, validator)

    actual_result = validator.validate(image)
    validator_match, validator_mismatches = verify_actual_validator(
        selected,
        actual_result,
    )
    if not validator_match:
        raise RuntimeError(
            f"V2 preprocessing/selection mismatch for {record['relative_path']}: "
            + "; ".join(validator_mismatches)
        )
    if not actual_result["candidate_found"]:
        raise RuntimeError(
            f"Expected V2 candidate for selected group image: "
            f"{record['relative_path']}"
        )
    if selected is None:
        raise RuntimeError(
            f"V2 candidate absent for selected group image: "
            f"{record['relative_path']}"
        )

    mismatches = compare_feature_csv(selected, feature_row)
    if mismatches:
        raise RuntimeError(
            f"Feature CSV mismatch for {record['relative_path']}: "
            + "; ".join(mismatches)
        )
    if int(feature_row["external_contour_count"]) != len(contours):
        raise RuntimeError(
            f"External contour count mismatch for {record['relative_path']}: "
            f"reproduced={len(contours)}, saved="
            f"{feature_row['external_contour_count']}"
        )
    if (int(feature_row["processed_width"]), int(feature_row["processed_height"])) != (
        processed_width,
        processed_height,
    ):
        raise RuntimeError(
            f"Processed dimensions mismatch for {record['relative_path']}"
        )
    if (int(feature_row["image_width"]), int(feature_row["image_height"])) != (
        width,
        height,
    ):
        raise RuntimeError(
            f"Original dimensions mismatch for {record['relative_path']}"
        )

    return {
        "record": record,
        "image": image,
        "processed": processed,
        "edges": edges,
        "closed": closed,
        "contours": contours,
        "measurements": measurements,
        "selected": selected,
        "qualifying_count": qualifying_count,
        "validator_result": actual_result,
        "original_width": width,
        "original_height": height,
        "processed_width": processed_width,
        "processed_height": processed_height,
    }


def build_csv_row(result):
    record = result["record"]
    selected = result["selected"]
    boundary_fields = (
        "touches_left_boundary",
        "touches_top_boundary",
        "touches_right_boundary",
        "touches_bottom_boundary",
    )
    return {
        "filename": record["filename"],
        "full_image_path": record["full_image_path"],
        "relative_path": record["relative_path"],
        "ground_truth_category": record["ground_truth_category"],
        "comparison_group": record["comparison_group"],
        "v2_prediction": record["v2_prediction"],
        "v3_prediction": record["v3_prediction"],
        "cross_validation_fold": record["cross_validation_fold"],
        "source_group": record["source_group"],
        "training_fold_solidity_threshold": record[
            "training_fold_solidity_threshold"
        ],
        "original_width": result["original_width"],
        "original_height": result["original_height"],
        "processed_width": result["processed_width"],
        "processed_height": result["processed_height"],
        "external_contour_count": len(result["contours"]),
        "v2_qualifying_contour_count": result["qualifying_count"],
        "selected_contour_index": selected["contour_index"],
        "selected_contour_area": selected["contour_area"],
        "selected_contour_area_ratio": selected["area_ratio"],
        "selected_contour_solidity": selected["solidity"],
        "selected_contour_extent": selected["extent"],
        "selected_contour_aspect_ratio": selected["aspect_ratio"],
        "selected_contour_perimeter": selected["perimeter"],
        "bbox_x": selected["bbox_x"],
        "bbox_y": selected["bbox_y"],
        "bbox_width": selected["bbox_width"],
        "bbox_height": selected["bbox_height"],
        "bbox_coverage_percent": selected["bbox_coverage_percent"],
        "touches_left_boundary": selected["touches_left_boundary"],
        "touches_top_boundary": selected["touches_top_boundary"],
        "touches_right_boundary": selected["touches_right_boundary"],
        "touches_bottom_boundary": selected["touches_bottom_boundary"],
        "boundaries_touched": sum(bool(selected[key]) for key in boundary_fields),
        "v2_candidate_matches": True,
        "feature_csv_measurements_match": True,
    }


def resize_panel(image, width, height):
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    scale = min(width / image.shape[1], height / image.shape[0])
    resized_width = max(1, int(round(image.shape[1] * scale)))
    resized_height = max(1, int(round(image.shape[0] * scale)))
    resized = cv2.resize(
        image,
        (resized_width, resized_height),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
    )
    panel = np.full((height, width, 3), 245, dtype=np.uint8)
    x = (width - resized_width) // 2
    y = (height - resized_height) // 2
    panel[y : y + resized_height, x : x + resized_width] = resized
    return panel


def add_panel(canvas, image, title, x, y, width, image_height):
    cv2.putText(
        canvas,
        title,
        (x, y + 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (35, 42, 50),
        1,
        cv2.LINE_AA,
    )
    panel = resize_panel(image, width, image_height)
    image_y = y + 22
    canvas[image_y : image_y + image_height, x : x + width] = panel
    cv2.rectangle(
        canvas,
        (x, image_y),
        (x + width - 1, image_y + image_height - 1),
        (155, 160, 165),
        1,
    )


def make_contour_overlay(result):
    overlay = result["processed"].copy()
    if result["contours"]:
        cv2.drawContours(
            overlay,
            result["contours"],
            -1,
            (0, 165, 255),
            1,
            cv2.LINE_AA,
        )
    selected = result["selected"]
    cv2.drawContours(
        overlay,
        result["contours"],
        selected["contour_index"],
        (0, 220, 0),
        3,
        cv2.LINE_AA,
    )
    x = selected["bbox_x"]
    y = selected["bbox_y"]
    width = selected["bbox_width"]
    height = selected["bbox_height"]
    cv2.rectangle(
        overlay,
        (x, y),
        (x + width - 1, y + height - 1),
        (0, 0, 255),
        2,
    )
    cv2.rectangle(
        overlay,
        (0, 0),
        (overlay.shape[1] - 1, overlay.shape[0] - 1),
        (255, 255, 0),
        2,
    )
    return overlay


def draw_card(canvas, result, row_index, column_index):
    card_width = 720
    card_height = 485
    header_height = 68
    x0 = column_index * card_width
    y0 = header_height + row_index * card_height
    record = result["record"]
    selected = result["selected"]
    cv2.rectangle(
        canvas,
        (x0 + 4, y0 + 4),
        (x0 + card_width - 5, y0 + card_height - 5),
        (255, 255, 255),
        -1,
    )
    cv2.rectangle(
        canvas,
        (x0 + 4, y0 + 4),
        (x0 + card_width - 5, y0 + card_height - 5),
        (205, 209, 213),
        1,
    )

    filename = record["filename"]
    if len(filename) > 74:
        filename = filename[:71] + "..."
    cv2.putText(
        canvas,
        filename,
        (x0 + 14, y0 + 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (20, 28, 36),
        1,
        cv2.LINE_AA,
    )
    status = (
        f"{record['ground_truth_category']} | "
        f"V2={'accept' if record['v2_prediction'] else 'reject'} | "
        f"V3={'accept' if record['v3_prediction'] else 'reject'} | "
        f"fold={record['cross_validation_fold']} | "
        f"contours={len(result['contours'])}"
    )
    cv2.putText(
        canvas,
        status,
        (x0 + 14, y0 + 46),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (55, 63, 70),
        1,
        cv2.LINE_AA,
    )

    panel_width = 338
    panel_height = 145
    left = x0 + 14
    right = x0 + 368
    top = y0 + 58
    bottom = y0 + 238
    overlay = make_contour_overlay(result)
    add_panel(canvas, result["image"], "Original image", left, top, panel_width, panel_height)
    add_panel(canvas, result["edges"], "Canny edges", right, top, panel_width, panel_height)
    add_panel(
        canvas,
        result["closed"],
        "Morphologically closed edges",
        left,
        bottom,
        panel_width,
        panel_height,
    )
    add_panel(
        canvas,
        overlay,
        "All external contours; selected contour + bbox",
        right,
        bottom,
        panel_width,
        panel_height,
    )

    line_one = (
        f"Selected #{selected['contour_index']} | area={selected['contour_area']:.1f} px^2 | "
        f"area ratio={selected['area_ratio']:.4f} | solidity={selected['solidity']:.4f} | "
        f"extent={selected['extent']:.4f}"
    )
    boundary_labels = "".join(
        label
        for key, label in (
            ("touches_left_boundary", "L"),
            ("touches_top_boundary", "T"),
            ("touches_right_boundary", "R"),
            ("touches_bottom_boundary", "B"),
        )
        if selected[key]
    )
    line_two = (
        f"bbox=({selected['bbox_x']},{selected['bbox_y']},"
        f"{selected['bbox_width']},{selected['bbox_height']}) | "
        f"coverage={selected['bbox_coverage_percent']:.1f}% | "
        f"touches={boundary_labels or 'none'} | "
        f"aspect={selected['aspect_ratio']:.3f}"
    )
    line_three = (
        f"perimeter={selected['perimeter']:.1f} px | "
        f"processed={result['processed_width']}x{result['processed_height']} | "
        "overlay: orange=other contours, green=selected, red=bbox, cyan=frame"
    )
    for offset, text in enumerate((line_one, line_two, line_three)):
        cv2.putText(
            canvas,
            text,
            (x0 + 14, y0 + 421 + offset * 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            (30, 38, 45),
            1,
            cv2.LINE_AA,
        )


def make_contact_sheet(results, title, output_path):
    columns = 2
    card_width = 720
    card_height = 485
    header_height = 68
    row_count = max(1, math.ceil(len(results) / columns))
    canvas = np.full(
        (header_height + row_count * card_height, columns * card_width, 3),
        232,
        dtype=np.uint8,
    )
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], header_height), (34, 43, 53), -1)
    cv2.putText(
        canvas,
        title,
        (16, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"{len(results)} images | original, Canny, closed edges, external contours",
        (17, 53),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (220, 226, 232),
        1,
        cv2.LINE_AA,
    )
    for index, result in enumerate(results):
        row, column = divmod(index, columns)
        draw_card(canvas, result, row, column)
    if not cv2.imwrite(str(output_path), canvas):
        raise OSError(f"Could not write contact sheet: {output_path}")


def confusion_matrix(rows, prediction_field):
    result = {"TP": 0, "FP": 0, "TN": 0, "FN": 0}
    for row in rows:
        actual = row["ground_truth_category"] == "complete_pcb"
        predicted = parse_bool(row[prediction_field], prediction_field)
        if actual and predicted:
            result["TP"] += 1
        elif actual:
            result["FN"] += 1
        elif predicted:
            result["FP"] += 1
        else:
            result["TN"] += 1
    return result


def write_summary(path, all_rows, selected_results, measurement_rows):
    v2 = confusion_matrix(all_rows, "v2_prediction")
    v3 = confusion_matrix(all_rows, "v3_prediction")
    group_counts = Counter(row["comparison_group"] for row in all_rows)

    lines = [
        "V2 / V3 SELECTED-CONTOUR VISUAL INVESTIGATION",
        "",
        f"Prediction source: {ERROR_ANALYSIS_CSV}",
        f"Feature comparison source: {FEATURES_CSV}",
        f"Selected images processed: {len(selected_results)}",
        "",
        "INTEGRITY",
        f"V2 confusion matrix from prediction source: {v2}",
        f"Expected V2 confusion matrix: {EXPECTED_V2}",
        f"V3 confusion matrix from prediction source: {v3}",
        f"Expected V3 confusion matrix: {EXPECTED_V3}",
        (
            "Preprocessing: max dimension 1200 (INTER_AREA when reducing), "
            "BGR-to-gray, GaussianBlur(5x5, sigma=0), Canny(50,150), "
            "MORPH_CLOSE with MORPH_RECT(11x11), iterations=2, "
            "findContours(RETR_EXTERNAL, CHAIN_APPROX_SIMPLE)."
        ),
        (
            "V2 candidate selection: largest positive-area external contour "
            "with area ratio in [0.13, 0.98] and area/bounding-box area >= 0.20."
        ),
        (
            f"Actual validator candidate/bbox/rounded measurements matched: "
            f"{sum(bool(row['v2_candidate_matches']) for row in measurement_rows)}"
            f"/{len(measurement_rows)}"
        ),
        (
            f"Selected contour measurements matched feature-analysis CSV: "
            f"{sum(bool(row['feature_csv_measurements_match']) for row in measurement_rows)}"
            f"/{len(measurement_rows)}"
        ),
        "Unmatched preprocessing or feature measurements: 0",
        "",
        "SELECTED GROUP COUNTS",
    ]
    for group, expected in EXPECTED_GROUP_COUNTS.items():
        lines.append(
            f"{GROUP_TITLES[group]}: "
            f"{group_counts[group]} verified (expected {expected})"
        )

    lines.extend(
        [
            "",
            "SELECTED-CANDIDATE GEOMETRY BY GROUP",
            "Group | n | mean area ratio | mean solidity | mean extent | "
            "mean bbox coverage (%) | mean external contours | "
            "mean V2 qualifiers | boxes touching all 4 edges",
        ]
    )
    for group in EXPECTED_GROUP_COUNTS:
        rows = [
            row
            for row in measurement_rows
            if row["comparison_group"] == group
        ]
        n = len(rows)
        if not rows:
            lines.append(f"{GROUP_TITLES[group]} | 0 | no measurements")
            continue
        mean_area = sum(
            float(row["selected_contour_area_ratio"]) for row in rows
        ) / n
        mean_solidity = sum(
            float(row["selected_contour_solidity"]) for row in rows
        ) / n
        mean_extent = sum(
            float(row["selected_contour_extent"]) for row in rows
        ) / n
        mean_coverage = sum(
            float(row["bbox_coverage_percent"]) for row in rows
        ) / n
        mean_contour_count = sum(
            int(row["external_contour_count"]) for row in rows
        ) / n
        mean_qualifying_count = sum(
            int(row["v2_qualifying_contour_count"]) for row in rows
        ) / n
        full_frame = sum(
            parse_bool(row["touches_left_boundary"], "touches_left_boundary")
            and parse_bool(row["touches_top_boundary"], "touches_top_boundary")
            and parse_bool(row["touches_right_boundary"], "touches_right_boundary")
            and parse_bool(row["touches_bottom_boundary"], "touches_bottom_boundary")
            for row in rows
        )
        lines.append(
            f"{GROUP_TITLES[group]} | {n} | {mean_area:.4f} | "
            f"{mean_solidity:.4f} | {mean_extent:.4f} | "
            f"{mean_coverage:.2f} | {mean_contour_count:.2f} | "
            f"{mean_qualifying_count:.2f} | {full_frame}"
        )

    lines.extend(
        [
            "",
            "VISUAL FINDINGS",
            (
                "Direct review of the five false-negative source images and "
                "their contour overlays: 00020__1024__1648___1648.png is a "
                "tight PCB close-up with no visible board perimeter; its "
                "selected contour and bbox span the entire frame. "
                "PCBA_27.jpg and PCBA_79.jpg show narrow green boards with "
                "visible board edges, but the selected contour/bbox also "
                "spans the full frame and the closed-edge view does not show "
                "a clean isolated outer-board outline. PCBA_527.jpg is a "
                "blue board filling nearly the full image; its selected bbox "
                "is the full frame amid a highly irregular closed-edge mask. "
                "pcb-vision-48.png is different: it shows a long memory-module "
                "assembly on a plain background, and the selected contour is "
                "an internal narrow box around the visible assembly rather "
                "than the image frame. No obvious missing board portion is "
                "visible in these five source views."
            ),
            (
                "Across the false-positive sheets, contour behavior is "
                "heterogeneous. At contact-sheet scale, eliminated negatives "
                "often have irregular, low-fill selected regions over cropped "
                "boards or cluttered/textured scenes. Remaining negatives "
                "include more filled, regular grid-like or panel-shaped "
                "regions, as well as PCB-like views. Numerically, eliminated "
                "negatives average solidity/extent 0.4724/0.3956 versus "
                "0.8050/0.7133 for remaining negatives; six eliminated cases "
                "and ten remaining cases still touch all four frame edges. "
                "Thus frame contact alone does not explain V3's decisions."
            ),
            (
                "Hypotheses, not established causes: for PCBA_27.jpg and "
                "PCBA_79.jpg, connected closed edges may merge the board "
                "outline with white margins/image borders; the overlays are "
                "consistent with that possibility but do not prove which "
                "pixels caused the connection. For 00020__1024__1648___1648.png "
                "and PCBA_527.jpg, the physical board edge is cropped or "
                "nearly coincident with the frame, so the image itself offers "
                "little separation between board boundary and frame. The "
                "memory-module image instead appears to have an isolated "
                "candidate around the object; its V3 rejection is consistent "
                "with the solidity cutoff being just above its measured "
                "solidity, not with an absent V2 contour."
            ),
            "",
            "LIMITATIONS",
            (
                "All visualization panels are resized for display only; "
                "processing and measurements use the V2 processed-image "
                "coordinate system."
            ),
            (
                "The V2 production validator and saved V2/V3 experiment "
                "results were not modified."
            ),
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    prediction_rows = read_csv(
        ERROR_ANALYSIS_CSV,
        {
            "filename",
            "full_image_path",
            "relative_path",
            "ground_truth_category",
            "v2_prediction",
            "v3_prediction",
            "comparison_group",
            "cross_validation_fold",
            "source_group",
            "training_fold_solidity_threshold",
            "image_status",
        },
    )
    feature_rows = read_csv(
        FEATURES_CSV,
        {
            "relative_path",
            "image_status",
            "external_contour_count",
            "selected_contour_index",
            "image_width",
            "image_height",
            "processed_width",
            "processed_height",
            "contour_area",
            "area_ratio",
            "bbox_x",
            "bbox_y",
            "bbox_width",
            "bbox_height",
            "bbox_coverage_percent",
            "touches_left_boundary",
            "touches_top_boundary",
            "touches_right_boundary",
            "touches_bottom_boundary",
            "aspect_ratio",
            "solidity",
            "extent",
            "perimeter",
        },
    )
    feature_by_path = {row["relative_path"]: row for row in feature_rows}

    if confusion_matrix(prediction_rows, "v2_prediction") != EXPECTED_V2:
        raise RuntimeError("Saved per-image predictions do not reproduce V2.")
    if confusion_matrix(prediction_rows, "v3_prediction") != EXPECTED_V3:
        raise RuntimeError("Saved per-image predictions do not reproduce V3.")
    if any(row["image_status"] != "analyzed" for row in prediction_rows):
        raise RuntimeError("Prediction CSV includes unanalyzed images.")

    selected_rows = [
        row
        for row in prediction_rows
        if row["comparison_group"] in EXPECTED_GROUP_COUNTS
    ]
    group_counts = Counter(row["comparison_group"] for row in selected_rows)
    if dict(group_counts) != EXPECTED_GROUP_COUNTS:
        raise RuntimeError(
            f"Unexpected selected group counts: {dict(group_counts)}"
        )
    validator = PCBPresenceValidator()
    if (
        validator.min_area_ratio != 0.13
        or validator.max_area_ratio != 0.98
        or validator.min_rectangularity != 0.20
    ):
        raise RuntimeError(
            "The actual validator defaults differ from the verified V2 baseline."
        )

    results = []
    csv_rows = []
    for record in selected_rows:
        if record["relative_path"] not in feature_by_path:
            raise ValueError(
                f"Selected feature row is missing: {record['relative_path']}"
            )
        result = process_image(
            record,
            feature_by_path[record["relative_path"]],
            validator,
        )
        results.append(result)
        csv_rows.append(build_csv_row(result))

    if len(results) != 38:
        raise RuntimeError(f"Expected 38 selected images, processed {len(results)}.")

    csv_path = OUTPUT_DIR / "contour_measurements.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(csv_rows)

    for group, filename in GROUP_OUTPUTS.items():
        group_results = sorted(
            (
                result
                for result in results
                if result["record"]["comparison_group"] == group
            ),
            key=lambda result: result["record"]["filename"].casefold(),
        )
        make_contact_sheet(
            group_results,
            GROUP_TITLES[group],
            OUTPUT_DIR / filename,
        )

    write_summary(
        OUTPUT_DIR / "contour_investigation_summary.txt",
        prediction_rows,
        results,
        csv_rows,
    )
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Selected images processed: {len(results)}")
    print(f"Measurements: {csv_path}")
    print("V2 and V3 confusion matrices verified.")
    print("All selected measurements matched the existing feature CSV.")


if __name__ == "__main__":
    main()
