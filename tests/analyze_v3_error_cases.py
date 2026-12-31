import csv
import importlib.util
import math
import statistics
import sys
import textwrap
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

V3_SCRIPT_PATH = PROJECT_ROOT / "tests" / "evaluate_v3_multifeature.py"
SELECTED_FEATURES_CSV = (
    PROJECT_ROOT
    / "runs"
    / "advanced_pcb_feature_analysis"
    / "selected_candidate_features.csv"
)
RULE_RESULTS_CSV = (
    PROJECT_ROOT
    / "runs"
    / "v3_multifeature_experiment"
    / "multifeature_rule_results.csv"
)
OUTPUT_DIR = (
    PROJECT_ROOT
    / "runs"
    / "v3_multifeature_experiment"
    / "error_analysis"
)

EXPECTED_V2 = {"TP": 84, "FP": 33, "TN": 16, "FN": 0}
EXPECTED_V3 = {"TP": 79, "FP": 16, "TN": 33, "FN": 5}
RULE_ID = "solidity__retain_95"
RETENTION = 0.95

ANALYSIS_FIELDS = [
    "filename",
    "full_image_path",
    "relative_path",
    "ground_truth_category",
    "expected_candidate",
    "v2_prediction",
    "v3_prediction",
    "comparison_group",
    "selected_contour_area_ratio",
    "solidity",
    "extent",
    "aspect_ratio",
    "normalized_perimeter",
    "bbox_coverage_percent",
    "boundaries_touched",
    "cross_validation_fold",
    "source_group",
    "training_fold_solidity_threshold",
    "selected_contour_index",
    "image_status",
    "measurement_issues",
]

COMPARE_FEATURES = (
    ("selected_contour_area_ratio", "Selected contour area ratio"),
    ("solidity", "Solidity"),
    ("extent", "Extent"),
    ("aspect_ratio", "Aspect ratio"),
    ("normalized_perimeter", "Normalized perimeter"),
    ("bbox_coverage_percent", "Bounding-box coverage (%)"),
    ("boundaries_touched", "Boundaries touched"),
)


def import_v3_experiment():
    if not V3_SCRIPT_PATH.is_file():
        raise FileNotFoundError(f"V3 experiment script not found: {V3_SCRIPT_PATH}")

    spec = importlib.util.spec_from_file_location(
        "v3_multifeature_experiment",
        V3_SCRIPT_PATH,
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load V3 experiment script: {V3_SCRIPT_PATH}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def read_csv(path, required_fields):
    if not path.is_file():
        raise FileNotFoundError(f"Required experiment output not found: {path}")
    with path.open("r", newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        columns = set(reader.fieldnames or [])
        missing = required_fields - columns
        if missing:
            raise ValueError(
                f"{path.name} is missing required fields: "
                + ", ".join(sorted(missing))
            )
        return list(reader)


def metric_confusion_rows(rows, predictions):
    return {
        "TP": sum(
            row["expected_candidate"] and predictions[row["relative_path"]]
            for row in rows
        ),
        "FP": sum(
            not row["expected_candidate"] and predictions[row["relative_path"]]
            for row in rows
        ),
        "TN": sum(
            not row["expected_candidate"] and not predictions[row["relative_path"]]
            for row in rows
        ),
        "FN": sum(
            row["expected_candidate"] and not predictions[row["relative_path"]]
            for row in rows
        ),
    }


def reproduce_oof_predictions(v3, raw_rows):
    normalized_rows = [
        v3.normalize_selected_row(row)
        for row in raw_rows
        if row["image_status"].strip().lower() == "analyzed"
    ]

    for row in normalized_rows:
        row["group"] = v3.GROUP_NAME[
            (row["category"], row["actual_v2_candidate"])
        ]

    folds, group_count = v3.make_grouped_folds(
        normalized_rows,
        v3.FOLD_COUNT,
    )
    fold_by_path = {}
    threshold_by_fold = {}
    v3_predictions = {}

    for fold_index, validation_rows in enumerate(folds, start=1):
        validation_paths = {
            row["relative_path"] for row in validation_rows
        }
        train_rows = [
            row
            for row in normalized_rows
            if row["relative_path"] not in validation_paths
        ]
        condition = v3.derive_rule_thresholds(
            ("solidity",),
            train_rows,
            RETENTION,
        )["solidity"]
        threshold_by_fold[fold_index] = condition["threshold"]

        for row in validation_rows:
            path = row["relative_path"]
            fold_by_path[path] = fold_index
            v3_predictions[path] = (
                row["actual_v2_candidate"]
                and v3.accepts_rule(row, {"solidity": condition})
            )

    if len(v3_predictions) != len(normalized_rows):
        raise RuntimeError(
            "Exact grouped-CV replay did not produce one prediction per image."
        )

    return (
        normalized_rows,
        fold_by_path,
        threshold_by_fold,
        v3_predictions,
        group_count,
    )


def comparison_group(category, v2_prediction, v3_prediction):
    if category == "complete_pcb":
        return (
            "complete_pcb_v3_false_negative"
            if not v3_prediction
            else "complete_pcb_v3_true_positive"
        )

    if v2_prediction and not v3_prediction:
        return "negative_false_positive_eliminated_by_v3"
    if v3_prediction:
        return "negative_false_positive_remaining_in_v3"
    if not v2_prediction:
        return "negative_already_correctly_rejected_by_v2"
    return "other"


def build_analysis_rows(
    v3,
    raw_rows,
    normalized_by_path,
    fold_by_path,
    threshold_by_fold,
    predictions,
):
    selected_rows = {row["relative_path"]: row for row in raw_rows}
    result_rows = []
    missing_paths = []

    for path, normalized in normalized_by_path.items():
        selected = selected_rows[path]
        source_path = PROJECT_ROOT / "test_images" / Path(
            *PurePosixPath(path).parts
        )
        if not source_path.is_file():
            missing_paths.append(path)

        v2_prediction = normalized["actual_v2_candidate"]
        v3_prediction = predictions[path]
        values = {
            "filename": selected["filename"],
            "full_image_path": str(source_path.resolve()),
            "relative_path": path,
            "ground_truth_category": normalized["category"],
            "expected_candidate": normalized["expected_candidate"],
            "v2_prediction": v2_prediction,
            "v3_prediction": v3_prediction,
            "comparison_group": comparison_group(
                normalized["category"],
                v2_prediction,
                v3_prediction,
            ),
            "selected_contour_area_ratio": selected["area_ratio"],
            "solidity": selected["solidity"],
            "extent": selected["extent"],
            "aspect_ratio": selected["aspect_ratio"],
            "normalized_perimeter": normalized["normalized_perimeter"],
            "bbox_coverage_percent": selected["bbox_coverage_percent"],
            "boundaries_touched": selected["boundaries_touched"],
            "cross_validation_fold": fold_by_path[path],
            "source_group": normalized["source_group"],
            "training_fold_solidity_threshold": threshold_by_fold[
                fold_by_path[path]
            ],
            "selected_contour_index": selected["selected_contour_index"],
            "image_status": selected["image_status"],
            "measurement_issues": normalized["measurement_issues"],
        }
        result_rows.append(values)

    return result_rows, missing_paths


def verify_rule_metrics(rule_rows, reproduced):
    matches = [
        row for row in rule_rows if row.get("rule_id") == RULE_ID
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one {RULE_ID!r} row in multifeature_rule_results.csv; "
            f"found {len(matches)}."
        )
    stored = matches[0]
    stored_metrics = {
        "TP": int(stored["oof_TP"]),
        "FP": int(stored["oof_FP"]),
        "TN": int(stored["oof_TN"]),
        "FN": int(stored["oof_FN"]),
    }
    if stored_metrics != reproduced:
        raise RuntimeError(
            f"Exact fold replay {reproduced} does not match stored "
            f"{RULE_ID} OOF metrics {stored_metrics}."
        )
    return stored


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def numeric_values(rows, field):
    values = []
    for row in rows:
        value = row.get(field, "")
        if value in ("", None):
            continue
        number = float(value)
        if math.isfinite(number):
            values.append(number)
    return values


def descriptive_stats(values):
    if not values:
        return None
    return {
        "n": len(values),
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "minimum": min(values),
        "maximum": max(values),
        "stdev": statistics.pstdev(values),
    }


def range_overlap(first, second):
    if not first or not second:
        return ""
    low = max(min(first), min(second))
    high = min(max(first), max(second))
    overlap = max(0.0, high - low)
    span = max(max(first), max(second)) - min(min(first), min(second))
    if span == 0:
        return 1.0
    return overlap / span


def make_contact_sheet(rows, title, output_path):
    columns = 4
    card_width = 360
    card_height = 340
    thumbnail_width = 340
    thumbnail_height = 190
    header_height = 76
    sorted_rows = sorted(rows, key=lambda row: row["relative_path"].casefold())
    row_count = max(1, math.ceil(len(sorted_rows) / columns))
    canvas = np.full(
        (
            header_height + row_count * card_height,
            columns * card_width,
            3,
        ),
        238,
        dtype=np.uint8,
    )

    cv2.rectangle(
        canvas,
        (0, 0),
        (canvas.shape[1], header_height),
        (32, 42, 54),
        -1,
    )
    cv2.putText(
        canvas,
        title,
        (18, 31),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"Images: {len(sorted_rows)} | Values are selected V2 contour features",
        (18, 59),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (220, 226, 232),
        1,
        cv2.LINE_AA,
    )

    for index, row in enumerate(sorted_rows):
        grid_row, grid_column = divmod(index, columns)
        x0 = grid_column * card_width
        y0 = header_height + grid_row * card_height
        cv2.rectangle(
            canvas,
            (x0 + 5, y0 + 5),
            (x0 + card_width - 6, y0 + card_height - 6),
            (255, 255, 255),
            -1,
        )

        image_path = Path(row["full_image_path"])
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            cv2.putText(
                canvas,
                "Image unavailable",
                (x0 + 16, y0 + 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 0, 200),
                1,
                cv2.LINE_AA,
            )
        else:
            image_height, image_width = image.shape[:2]
            scale = min(
                thumbnail_width / image_width,
                thumbnail_height / image_height,
            )
            resized = cv2.resize(
                image,
                (
                    max(1, int(image_width * scale)),
                    max(1, int(image_height * scale)),
                ),
                interpolation=cv2.INTER_AREA,
            )
            offset_x = x0 + (card_width - resized.shape[1]) // 2
            offset_y = y0 + 10 + (thumbnail_height - resized.shape[0]) // 2
            canvas[
                offset_y : offset_y + resized.shape[0],
                offset_x : offset_x + resized.shape[1],
            ] = resized

        lines = textwrap.wrap(row["filename"], width=47, break_long_words=True)
        lines = lines[:2] if lines else [row["filename"]]
        text_y = y0 + 218
        for line in lines:
            cv2.putText(
                canvas,
                line,
                (x0 + 12, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.39,
                (25, 35, 45),
                1,
                cv2.LINE_AA,
            )
            text_y += 17

        feature_lines = [
            (
                f"area={fmt(row['selected_contour_area_ratio'])} "
                f"sol={fmt(row['solidity'])} ext={fmt(row['extent'])}"
            ),
            (
                f"aspect={fmt(row['aspect_ratio'])} "
                f"normP={fmt(row['normalized_perimeter'])}"
            ),
            (
                f"bbox={fmt(row['bbox_coverage_percent'])}% "
                f"edges={row['boundaries_touched']}"
            ),
            (
                f"fold={row['cross_validation_fold']} "
                f"cutoff={fmt(row['training_fold_solidity_threshold'])}"
            ),
        ]
        for line in feature_lines:
            cv2.putText(
                canvas,
                line,
                (x0 + 12, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.39,
                (25, 35, 45),
                1,
                cv2.LINE_AA,
            )
            text_y += 17

    if not cv2.imwrite(str(output_path), canvas):
        raise OSError(f"Could not write contact sheet: {output_path}")


def fmt(value):
    if value in ("", None):
        return "n/a"
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return str(value)


def format_stats_table(rows, groups):
    lines = [
        "Group comparison: V3 false negatives vs V3 true positives",
        "feature | FN n | FN mean | FN median | FN population SD | FN min..max | "
        "TP n | TP mean | TP median | TP population SD | TP min..max | "
        "range overlap",
    ]
    fn_rows = [row for row in rows if row["comparison_group"] == groups[0]]
    tp_rows = [row for row in rows if row["comparison_group"] == groups[1]]

    for field, label in COMPARE_FEATURES:
        fn_values = numeric_values(fn_rows, field)
        tp_values = numeric_values(tp_rows, field)
        fn = descriptive_stats(fn_values)
        tp = descriptive_stats(tp_values)
        if not fn or not tp:
            lines.append(f"{label} | insufficient measurements")
            continue
        lines.append(
            f"{label} | {fn['n']} | {fn['mean']:.4f} | "
            f"{fn['median']:.4f} | {fn['stdev']:.4f} | "
            f"{fn['minimum']:.4f}..{fn['maximum']:.4f} | "
            f"{tp['n']} | {tp['mean']:.4f} | {tp['median']:.4f} | "
            f"{tp['stdev']:.4f} | "
            f"{tp['minimum']:.4f}..{tp['maximum']:.4f} | "
            f"{range_overlap(fn_values, tp_values):.4f}"
        )
    return lines


def write_summary(
    path,
    analysis_rows,
    v2_metrics,
    v3_metrics,
    stored_rule,
    fold_thresholds,
    group_count,
    missing_paths,
):
    group_counts = Counter(row["comparison_group"] for row in analysis_rows)
    fn_rows = [
        row
        for row in analysis_rows
        if row["comparison_group"] == "complete_pcb_v3_false_negative"
    ]
    accepted_rows = [
        row
        for row in analysis_rows
        if row["comparison_group"] == "complete_pcb_v3_true_positive"
    ]
    false_negative_boundary_counts = Counter(
        row["boundaries_touched"] for row in fn_rows
    )
    false_negative_full_frame_count = sum(
        int(row["boundaries_touched"]) == 4 for row in fn_rows
    )
    false_negative_full_coverage_count = sum(
        float(row["bbox_coverage_percent"]) >= 99.999 for row in fn_rows
    )
    isolated_false_negative_coverages = [
        float(row["bbox_coverage_percent"])
        for row in fn_rows
        if int(row["boundaries_touched"]) < 4
    ]
    boundary_distribution = ", ".join(
        f"{count} edges: {number} image(s)"
        for count, number in sorted(
            false_negative_boundary_counts.items(),
            key=lambda item: int(item[0]),
        )
    )
    false_negative_solidity_gaps = [
        float(row["training_fold_solidity_threshold"])
        - float(row["solidity"])
        for row in fn_rows
    ]

    lines = [
        "V2 VS V3 SOLIDITY-RETENTION ERROR ANALYSIS",
        "",
        f"V3 rule: {RULE_ID}",
        f"Selected-candidate source: {SELECTED_FEATURES_CSV}",
        f"Rule results source: {RULE_RESULTS_CSV}",
        f"Per-image rows analyzed: {len(analysis_rows)}",
        f"Filename-derived source groups: {group_count}",
        "",
        "VALIDATION",
        f"Reproduced V2 confusion matrix: {v2_metrics}",
        f"Expected V2 confusion matrix: {EXPECTED_V2}",
        f"Reproduced V3 OOF confusion matrix: {v3_metrics}",
        f"Expected V3 OOF confusion matrix: {EXPECTED_V3}",
        (
            "Stored rule row agrees with reproduced OOF metrics: "
            f"{'yes' if all(int(stored_rule[f'oof_{key}']) == v3_metrics[key] for key in EXPECTED_V3) else 'no'}"
        ),
        (
            "Prediction reconstruction method: exact deterministic grouped "
            "fold allocator and training-fold-only 95th-retention solidity "
            "threshold from tests/evaluate_v3_multifeature.py. No global "
            "full-data threshold was used to create OOF predictions."
        ),
        "",
        "SOLIDITY THRESHOLD BY HELD-OUT FOLD",
    ]
    lines.extend(
        f"fold {fold}: {threshold:.8f}"
        for fold, threshold in sorted(fold_thresholds.items())
    )
    lines.extend(
        [
            "",
            "IMAGE GROUP COUNTS",
            "Group | Observed | Requested",
            (
                "Complete PCB false negatives under V3 | "
                f"{group_counts['complete_pcb_v3_false_negative']} | 5"
            ),
            (
                "V2 false positives eliminated by V3 | "
                f"{group_counts['negative_false_positive_eliminated_by_v3']} | 17"
            ),
            (
                "False positives remaining under V3 | "
                f"{group_counts['negative_false_positive_remaining_in_v3']} | 16"
            ),
            (
                "Negative images already correctly rejected by V2 | "
                f"{group_counts['negative_already_correctly_rejected_by_v2']} | 16"
            ),
            (
                "Complete PCB true positives under V3 | "
                f"{group_counts['complete_pcb_v3_true_positive']} | 79"
            ),
            "",
            "FALSE NEGATIVES VS CORRECTLY ACCEPTED COMPLETE PCBS",
        ]
    )
    lines.extend(
        format_stats_table(
            analysis_rows,
            (
                "complete_pcb_v3_false_negative",
                "complete_pcb_v3_true_positive",
            ),
        )
    )
    lines.extend(
        [
            "",
            "FALSE-NEGATIVE IMAGE DETAILS",
        ]
    )

    for row in sorted(fn_rows, key=lambda item: item["filename"].casefold()):
        lines.append(
            f"- {row['filename']} | fold={row['cross_validation_fold']} | "
            f"solidity={fmt(row['solidity'])} | "
            f"fold cutoff={fmt(row['training_fold_solidity_threshold'])} | "
            f"extent={fmt(row['extent'])} | "
            f"area ratio={fmt(row['selected_contour_area_ratio'])} | "
            f"aspect={fmt(row['aspect_ratio'])} | "
            f"normalized perimeter={fmt(row['normalized_perimeter'])}"
        )

    lines.extend(
        [
            "",
            "VISUAL REVIEW",
            (
                "At contact-sheet scale, all five false-negative source "
                "images visibly contain PCB-like assemblies, but their "
                "compositions differ: one is a narrow horizontal subject, "
                "while the others are compact or portrait-oriented boards. "
                "The sheet does not show one consistent missing-board pattern."
            ),
            (
                f"Geometry confirms {false_negative_full_frame_count}/5 "
                "selected boxes touch all four image boundaries and "
                f"{false_negative_full_coverage_count}/5 cover at least "
                "99.999% of the image; the remaining candidate is isolated "
                f"(coverage={isolated_false_negative_coverages[0]:.2f}%). "
                f"Boundary-touch counts: {boundary_distribution}. "
                "This makes border/background "
                "merging a plausible explanation for the full-frame cases, "
                "but does not prove it. The contact sheet has no contour "
                "overlay, so it cannot confirm irregular board boundaries, "
                "missing portions, or exactly where edge extraction merged "
                "the board with its background."
            ),
            (
                "All five had a selected V2 candidate; these are not V2 "
                "contour-absence errors. V3 rejected each because its "
                "selected-candidate solidity fell below that fold's "
                "training-only cutoff. Solidity deficits (cutoff minus "
                "measured solidity) range from "
                f"{min(false_negative_solidity_gaps):.4f} to "
                f"{max(false_negative_solidity_gaps):.4f}; two cases are "
                "close to their fold cutoffs. Candidate solidity separates "
                "these five from accepted complete PCBs in this sample "
                "(FN max="
                f"{max(numeric_values(fn_rows, 'solidity')):.4f}, TP min="
                f"{min(numeric_values(accepted_rows, 'solidity')):.4f}), "
                "but this observed gap is not evidence of generalization."
            ),
            (
                "Visual observations are limited to the displayed source "
                "thumbnails. Confirming background merging or contour "
                "extraction failure requires full-resolution edge/contour "
                "overlays for these images; occlusion and missing PCB "
                "portions are not established by this analysis."
            ),
            "",
            "LIMITATIONS",
            (
                "V3 out-of-fold predictions were not stored per image in the "
                "original experiment output. They were regenerated by replaying "
                "the exact source-script fold assignment and fold-specific "
                "training quantiles, then checked against the stored aggregate "
                "rule row and requested confusion matrix."
            ),
            (
                "Fold grouping relies on the experiment's filename heuristics; "
                "shared provenance not encoded in filenames may remain split."
            ),
            (
                "Numerical separation does not prove a feature causes "
                "classification errors or generalizes beyond this dataset."
            ),
            "No thresholds or production code were changed.",
        ]
    )

    if missing_paths:
        lines.extend(["", "Missing source image files:"])
        lines.extend(f"- {item}" for item in missing_paths)
    else:
        lines.extend(["", "Missing source image files: 0"])

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    v3 = import_v3_experiment()
    raw_rows = read_csv(
        SELECTED_FEATURES_CSV,
        v3.REQUIRED_COLUMNS
        | {
            "bbox_coverage_percent",
            "boundaries_touched",
            "selected_contour_index",
        },
    )
    rule_rows = read_csv(
        RULE_RESULTS_CSV,
        {"rule_id", "oof_TP", "oof_FP", "oof_TN", "oof_FN"},
    )

    (
        normalized_rows,
        fold_by_path,
        threshold_by_fold,
        v3_predictions,
        group_count,
    ) = reproduce_oof_predictions(v3, raw_rows)
    normalized_by_path = {
        row["relative_path"]: row for row in normalized_rows
    }

    v2_predictions = {
        row["relative_path"]: row["actual_v2_candidate"]
        for row in normalized_rows
    }
    v2_metrics = metric_confusion_rows(normalized_rows, v2_predictions)
    v3_metrics = metric_confusion_rows(normalized_rows, v3_predictions)
    if v2_metrics != EXPECTED_V2:
        raise RuntimeError(
            f"V2 baseline verification failed: {v2_metrics}; "
            f"expected {EXPECTED_V2}."
        )
    if v3_metrics != EXPECTED_V3:
        raise RuntimeError(
            f"V3 OOF verification failed: {v3_metrics}; "
            f"expected {EXPECTED_V3}."
        )
    stored_rule = verify_rule_metrics(rule_rows, v3_metrics)

    analysis_rows, missing_paths = build_analysis_rows(
        v3,
        raw_rows,
        normalized_by_path,
        fold_by_path,
        threshold_by_fold,
        v3_predictions,
    )
    group_counts = Counter(row["comparison_group"] for row in analysis_rows)
    expected_groups = {
        "complete_pcb_v3_false_negative": 5,
        "negative_false_positive_eliminated_by_v3": 17,
        "negative_false_positive_remaining_in_v3": 16,
        "negative_already_correctly_rejected_by_v2": 16,
        "complete_pcb_v3_true_positive": 79,
    }
    if any(group_counts[group] != count for group, count in expected_groups.items()):
        raise RuntimeError(
            f"Requested image-group counts do not match reproduced OOF data: "
            f"{dict(group_counts)}"
        )

    fn_rows = [
        row
        for row in analysis_rows
        if row["comparison_group"] == "complete_pcb_v3_false_negative"
    ]
    eliminated_rows = [
        row
        for row in analysis_rows
        if row["comparison_group"]
        == "negative_false_positive_eliminated_by_v3"
    ]
    remaining_rows = [
        row
        for row in analysis_rows
        if row["comparison_group"]
        == "negative_false_positive_remaining_in_v3"
    ]
    accepted_rows = [
        row
        for row in analysis_rows
        if row["comparison_group"] == "complete_pcb_v3_true_positive"
    ]

    write_csv(OUTPUT_DIR / "error_analysis.csv", ANALYSIS_FIELDS, analysis_rows)
    make_contact_sheet(
        fn_rows,
        "Complete PCB false negatives under V3 solidity retention",
        OUTPUT_DIR / "complete_pcb_false_negatives.png",
    )
    make_contact_sheet(
        eliminated_rows,
        "V2 false positives eliminated by V3",
        OUTPUT_DIR / "eliminated_false_positives.png",
    )
    make_contact_sheet(
        remaining_rows,
        "False positives still accepted by V3",
        OUTPUT_DIR / "remaining_false_positives.png",
    )
    make_contact_sheet(
        accepted_rows,
        "Complete PCB images accepted by V3",
        OUTPUT_DIR / "accepted_complete_pcbs.png",
    )

    write_summary(
        OUTPUT_DIR / "error_analysis_summary.txt",
        analysis_rows,
        v2_metrics,
        v3_metrics,
        stored_rule,
        threshold_by_fold,
        group_count,
        missing_paths,
    )

    print(f"Per-image analysis: {OUTPUT_DIR / 'error_analysis.csv'}")
    print(f"Detailed summary: {OUTPUT_DIR / 'error_analysis_summary.txt'}")
    print(f"Contact sheets: {OUTPUT_DIR}")
    print(f"V2 verified: {v2_metrics}")
    print(f"V3 OOF verified: {v3_metrics}")
    print(
        "Groups verified: "
        + ", ".join(f"{key}={group_counts[key]}" for key in expected_groups)
    )
    print(f"Missing source images: {len(missing_paths)}")


if __name__ == "__main__":
    main()
