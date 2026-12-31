import csv
import itertools
import math
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib


matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_CSV = (
    PROJECT_ROOT
    / "runs"
    / "advanced_pcb_feature_analysis"
    / "selected_candidate_features.csv"
)
OUTPUT_DIR = PROJECT_ROOT / "runs" / "v3_multifeature_experiment"

LABELS = {
    "complete_pcb": True,
    "partial_pcb": False,
    "non_pcb": False,
}
V2_BASELINE = {"TP": 84, "FP": 33, "TN": 16, "FN": 0}
MAX_AREA_RATIO = 0.98
FOLD_COUNT = 5
RETENTION_LEVELS = (0.80, 0.85, 0.90, 0.95, 1.00)

RULE_FEATURES = (
    "area_ratio",
    "solidity",
    "extent",
    "aspect_ratio",
    "normalized_perimeter",
)
INDIVIDUAL_FEATURES = (
    "area_ratio",
    "solidity",
    "extent",
    "aspect_ratio",
    "normalized_perimeter",
    "approx_polygon_vertex_count",
)

REQUIRED_COLUMNS = {
    "relative_path",
    "filename",
    "category",
    "expected_candidate",
    "actual_validator_candidate_found",
    "image_status",
    "selection_status",
    "processed_width",
    "processed_height",
    "contour_area",
    "area_ratio",
    "solidity",
    "extent",
    "perimeter",
    "aspect_ratio",
    "approx_polygon_vertex_count",
}

NORMALIZED_FIELDS = [
    "relative_path",
    "filename",
    "category",
    "source_group",
    "expected_candidate",
    "actual_v2_candidate",
    "image_status",
    "selection_status",
    "processed_width",
    "processed_height",
    "image_diagonal_processed_px",
    "contour_area",
    "area_ratio",
    "solidity",
    "extent",
    "aspect_ratio",
    "perimeter_processed_px",
    "normalized_perimeter",
    "perimeter_over_sqrt_contour_area",
    "approx_polygon_vertex_count",
    "candidate_available",
    "measurement_issues",
]

RULE_RESULT_FIELDS = [
    "rule_id",
    "feature_set",
    "conditions",
    "retention_level",
    "threshold_derivation",
    "training_fit_TP",
    "training_fit_FP",
    "training_fit_TN",
    "training_fit_FN",
    "training_fit_accuracy_percent",
    "training_fit_precision_percent",
    "training_fit_recall_percent",
    "training_fit_specificity_percent",
    "training_fit_f1_percent",
    "training_fit_partial_fp",
    "training_fit_non_pcb_fp",
    "oof_TP",
    "oof_FP",
    "oof_TN",
    "oof_FN",
    "oof_accuracy_percent",
    "oof_precision_percent",
    "oof_recall_percent",
    "oof_specificity_percent",
    "oof_f1_percent",
    "oof_partial_fp",
    "oof_non_pcb_fp",
    "oof_reduces_fp_vs_v2",
    "oof_preserves_100_percent_recall",
    "oof_qualifies",
    "oof_rank",
]

INDIVIDUAL_RESULT_FIELDS = [
    "feature",
    "feature_definition",
    "retention_level",
    "threshold_policy",
    "derived_full_data_threshold",
    *RULE_RESULT_FIELDS,
]

BEST_FIELDS = [
    "selection_basis",
    *[field for field in RULE_RESULT_FIELDS if field != "oof_rank"],
    "oof_rank",
]

GROUP_NAME = {
    ("complete_pcb", True): "complete_pcb_true_positive",
    ("complete_pcb", False): "complete_pcb_false_negative",
    ("partial_pcb", True): "partial_pcb_false_positive",
    ("partial_pcb", False): "partial_pcb_true_negative",
    ("non_pcb", True): "non_pcb_false_positive",
    ("non_pcb", False): "non_pcb_true_negative",
}

FEATURE_DEFINITIONS = {
    "area_ratio": "Contour area / processed image area; V2 candidate >=0.13 and <=0.98.",
    "solidity": "Contour area / convex hull area.",
    "extent": "Contour area / bounding rectangle area; mathematically identical to V2 rectangularity.",
    "aspect_ratio": "Bounding-box width / bounding-box height.",
    "normalized_perimeter": "Contour perimeter / processed-image diagonal.",
    "approx_polygon_vertex_count": "OpenCV approxPolyDP vertex count, epsilon=2% of closed contour perimeter.",
}

CHART_FEATURES = (
    ("solidity", "Solidity", "Contour area / convex hull area"),
    ("extent", "Extent", "Contour area / bounding-rectangle area"),
    ("aspect_ratio", "Aspect ratio", "Bounding-box width / height"),
    ("normalized_perimeter", "Normalized perimeter", "Perimeter / processed-image diagonal"),
    ("area_ratio", "Area ratio", "Contour area / processed-image area"),
    ("approx_polygon_vertex_count", "Polygon vertex count", "approxPolyDP vertices"),
)


def read_selected_rows():
    if not INPUT_CSV.is_file():
        raise FileNotFoundError(f"Selected-candidate CSV not found: {INPUT_CSV}")

    with INPUT_CSV.open("r", newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        columns = set(reader.fieldnames or [])
        missing = REQUIRED_COLUMNS - columns
        if missing:
            raise ValueError(
                "Selected-candidate CSV is missing required columns: "
                + ", ".join(sorted(missing))
            )
        return list(reader)


def parse_bool(value, field, path):
    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "yes"}:
        return True
    if normalized in {"false", "0", "no"}:
        return False
    raise ValueError(f"Invalid {field} for {path}: {value!r}")


def finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("value is not finite")
    return number


def source_group(filename):
    stem = Path(filename).stem.casefold()
    crop = re.match(r"^(.+?)__\d+__\d+___\d+(?:__.*)?$", stem)
    if crop:
        return f"crop-source:{crop.group(1)}"

    paired_view = re.match(
        r"^(.+?)[ _.-]+(?:top|bottom|front|back|side(?:[ _.-]*\d+)?)$",
        stem,
    )
    if paired_view:
        return f"paired-source:{paired_view.group(1).strip(' _.-')}"

    return f"image:{stem}"


def add_measurement_issue(issues, message):
    if message not in issues:
        issues.append(message)


def normalize_selected_row(row):
    path = row["relative_path"].strip()
    category = row["category"].strip()
    if category not in LABELS:
        raise ValueError(f"Unexpected category in selected CSV: {category!r}")

    expected = parse_bool(row["expected_candidate"], "expected_candidate", path)
    if expected != LABELS[category]:
        raise ValueError(
            f"Label mismatch for {path}: {expected} does not match "
            f"{category}={LABELS[category]}"
        )

    image_status = row["image_status"].strip().lower()
    selection_status = row["selection_status"].strip().lower()
    actual_prediction = (
        parse_bool(
            row["actual_validator_candidate_found"],
            "actual_validator_candidate_found",
            path,
        )
        if image_status == "analyzed"
        else ""
    )
    candidate_available = (
        image_status == "analyzed"
        and selection_status == "verified"
        and row["selected_contour_index"].strip() != ""
    )

    width = height = diagonal = ""
    measurement_issues = []
    try:
        width = finite_float(row["processed_width"])
        height = finite_float(row["processed_height"])
        if width <= 0 or height <= 0:
            raise ValueError("processed dimensions must be positive")
        diagonal = math.hypot(width, height)
    except (TypeError, ValueError):
        add_measurement_issue(
            measurement_issues,
            "invalid processed image dimensions",
        )

    values = {}
    if candidate_available:
        for feature in (
            "contour_area",
            "area_ratio",
            "solidity",
            "extent",
            "aspect_ratio",
            "perimeter",
            "approx_polygon_vertex_count",
        ):
            try:
                values[feature] = finite_float(row[feature])
            except (TypeError, ValueError):
                values[feature] = ""
                add_measurement_issue(
                    measurement_issues,
                    f"missing or invalid {feature}",
                )

        for feature in ("contour_area", "perimeter", "approx_polygon_vertex_count"):
            if values.get(feature, "") != "" and values[feature] < 0:
                values[feature] = ""
                add_measurement_issue(
                    measurement_issues,
                    f"{feature} must not be negative",
                )
        for feature in ("area_ratio", "solidity", "extent"):
            if values.get(feature, "") != "" and not (
                0 <= values[feature] <= 1
            ):
                values[feature] = ""
                add_measurement_issue(
                    measurement_issues,
                    f"{feature} must be between 0 and 1",
                )
        polygon_vertices = values.get("approx_polygon_vertex_count", "")
        if polygon_vertices != "" and not polygon_vertices.is_integer():
            values["approx_polygon_vertex_count"] = ""
            add_measurement_issue(
                measurement_issues,
                "approx_polygon_vertex_count must be an integer",
            )

    if candidate_available and values.get("perimeter") != "" and diagonal != "":
        normalized_perimeter = values["perimeter"] / diagonal
        perimeter_over_sqrt_area = (
            values["perimeter"] / math.sqrt(values["contour_area"])
            if values.get("contour_area", 0) > 0
            else ""
        )
    else:
        normalized_perimeter = ""
        perimeter_over_sqrt_area = ""

    if candidate_available and values.get("aspect_ratio") != "":
        if values["aspect_ratio"] <= 0:
            add_measurement_issue(measurement_issues, "aspect_ratio must be positive")
            values["aspect_ratio"] = ""

    return {
        "relative_path": path,
        "filename": row["filename"].strip(),
        "category": category,
        "source_group": source_group(row["filename"]),
        "expected_candidate": expected,
        "actual_v2_candidate": actual_prediction,
        "image_status": image_status,
        "selection_status": selection_status,
        "processed_width": width,
        "processed_height": height,
        "image_diagonal_processed_px": diagonal,
        "contour_area": values.get("contour_area", ""),
        "area_ratio": values.get("area_ratio", ""),
        "solidity": values.get("solidity", ""),
        "extent": values.get("extent", ""),
        "aspect_ratio": values.get("aspect_ratio", ""),
        "perimeter_processed_px": values.get("perimeter", ""),
        "normalized_perimeter": normalized_perimeter,
        "perimeter_over_sqrt_contour_area": perimeter_over_sqrt_area,
        "approx_polygon_vertex_count": values.get(
            "approx_polygon_vertex_count",
            "",
        ),
        "candidate_available": candidate_available,
        "measurement_issues": "; ".join(measurement_issues),
        "features": {
            "area_ratio": values.get("area_ratio", ""),
            "solidity": values.get("solidity", ""),
            "extent": values.get("extent", ""),
            "aspect_ratio": values.get("aspect_ratio", ""),
            "normalized_perimeter": normalized_perimeter,
            "approx_polygon_vertex_count": values.get(
                "approx_polygon_vertex_count",
                "",
            ),
        },
    }


def verify_baseline(rows):
    evaluable_rows = [
        row for row in rows if row["image_status"] == "analyzed"
    ]
    actual = calculate_metrics(
        evaluable_rows,
        {
            row["relative_path"]: row["actual_v2_candidate"]
            for row in evaluable_rows
        },
    )
    matches = all(actual[key] == V2_BASELINE[key] for key in V2_BASELINE)
    return actual, matches


def calculate_metrics(rows, predictions):
    tp = fp = tn = fn = 0
    partial_fp = non_pcb_fp = 0

    for row in rows:
        predicted = predictions[row["relative_path"]]
        expected = row["expected_candidate"]
        if expected and predicted:
            tp += 1
        elif expected and not predicted:
            fn += 1
        elif not expected and predicted:
            fp += 1
            if row["category"] == "partial_pcb":
                partial_fp += 1
            elif row["category"] == "non_pcb":
                non_pcb_fp += 1
        else:
            tn += 1

    total = tp + fp + tn + fn
    precision = tp / (tp + fp) * 100 if tp + fp else 0.0
    recall = tp / (tp + fn) * 100 if tp + fn else 0.0
    specificity = tn / (tn + fp) * 100 if tn + fp else 0.0
    accuracy = (tp + tn) / total * 100 if total else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "accuracy_percent": accuracy,
        "precision_percent": precision,
        "recall_percent": recall,
        "specificity_percent": specificity,
        "f1_percent": f1,
        "partial_fp": partial_fp,
        "non_pcb_fp": non_pcb_fp,
    }


def make_grouped_folds(rows, fold_count):
    groups = defaultdict(list)
    for row in rows:
        groups[row["source_group"]].append(row)

    if len(groups) < 2:
        raise ValueError(
            "Grouped cross-validation requires at least two identifiable groups."
        )
    actual_fold_count = min(fold_count, len(groups))

    group_items = sorted(
        groups.items(),
        key=lambda item: (
            -len(item[1]),
            item[0],
        ),
    )
    folds = [[] for _ in range(actual_fold_count)]
    fold_sizes = [0] * actual_fold_count
    fold_complete_counts = [0] * actual_fold_count
    fold_negative_counts = [0] * actual_fold_count

    for group_name, group_rows in group_items:
        complete_count = sum(
            row["category"] == "complete_pcb" for row in group_rows
        )
        negative_count = len(group_rows) - complete_count
        target_fold = min(
            range(actual_fold_count),
            key=lambda index: (
                fold_complete_counts[index] + complete_count,
                fold_negative_counts[index] + negative_count,
                fold_sizes[index] + len(group_rows),
                index,
            ),
        )
        folds[target_fold].extend(group_rows)
        fold_sizes[target_fold] += len(group_rows)
        fold_complete_counts[target_fold] += complete_count
        fold_negative_counts[target_fold] += negative_count

    return folds, len(groups)


def complete_candidate_rows(rows):
    return [
        row
        for row in rows
        if row["category"] == "complete_pcb"
        and row["candidate_available"]
        and all(
            row["features"].get(feature, "") != ""
            for feature in RULE_FEATURES
        )
    ]


def quantile(values, q):
    ordered = sorted(values)
    if not ordered:
        raise ValueError("Cannot derive a threshold from an empty sample.")
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def threshold_for_feature(feature, train_rows, retention):
    candidates = [
        row
        for row in train_rows
        if row["category"] == "complete_pcb"
        and row["candidate_available"]
        and row["features"].get(feature, "") != ""
    ]
    if not candidates:
        raise ValueError("Training fold contains no complete-PCB candidates.")

    values = [float(row["features"][feature]) for row in candidates]
    if feature in {
        "area_ratio",
        "solidity",
        "extent",
        "approx_polygon_vertex_count",
    }:
        threshold = quantile(values, 1 - retention)
        return {"operator": ">=", "threshold": threshold}

    if feature == "normalized_perimeter":
        threshold = quantile(values, retention)
        return {"operator": "<=", "threshold": threshold}

    if feature == "aspect_ratio":
        log_values = [math.log(value) for value in values if value > 0]
        if not log_values:
            raise ValueError("Training fold has no positive aspect ratios.")
        center = statistics.median(log_values)
        deviations = [abs(value - center) for value in log_values]
        threshold = quantile(deviations, retention)
        return {
            "operator": "log_deviation<=",
            "center_log": center,
            "threshold": threshold,
        }

    raise ValueError(f"No threshold policy defined for feature {feature!r}")


def derive_rule_thresholds(features, train_rows, retention):
    thresholds = {}
    for feature in features:
        thresholds[feature] = threshold_for_feature(
            feature,
            train_rows,
            retention,
        )
    return thresholds


def threshold_description(feature, threshold):
    if threshold["operator"] == "log_deviation<=":
        return (
            f"abs(log(aspect_ratio)-{threshold['center_log']:.8g})"
            f" <= {threshold['threshold']:.8g}"
        )
    return (
        f"{feature} {threshold['operator']} "
        f"{threshold['threshold']:.8g}"
    )


def accepts_rule(row, thresholds):
    if not row["candidate_available"]:
        return False

    values = row["features"]
    for feature, condition in thresholds.items():
        value = values.get(feature, "")
        if value == "":
            return False
        value = float(value)
        if condition["operator"] == ">=" and value < condition["threshold"]:
            return False
        if condition["operator"] == "<=" and value > condition["threshold"]:
            return False
        if condition["operator"] == "log_deviation<=":
            if value <= 0:
                return False
            deviation = abs(math.log(value) - condition["center_log"])
            if deviation > condition["threshold"]:
                return False
    return True


def predictions_for(rows, thresholds):
    return {
        row["relative_path"]: (
            row["actual_v2_candidate"] and accepts_rule(row, thresholds)
        )
        for row in rows
    }


def rule_specs():
    specs = []
    for size in range(1, len(RULE_FEATURES) + 1):
        for feature_set in itertools.combinations(RULE_FEATURES, size):
            for retention in RETENTION_LEVELS:
                specs.append(
                    {
                        "features": feature_set,
                        "retention": retention,
                        "rule_id": (
                            f"{'+'.join(feature_set)}"
                            f"__retain_{int(retention * 100)}"
                        ),
                    }
                )
    return specs


def evaluate_rule_cv(rows, folds, spec):
    out_of_fold_predictions = {}
    fold_threshold_notes = []

    for fold_index, validation_rows in enumerate(folds):
        validation_paths = {
            row["relative_path"] for row in validation_rows
        }
        train_rows = [
            row for row in rows if row["relative_path"] not in validation_paths
        ]
        thresholds = derive_rule_thresholds(
            spec["features"],
            train_rows,
            spec["retention"],
        )
        fold_threshold_notes.append(
            f"fold{fold_index + 1}: "
            + "; ".join(
                threshold_description(feature, condition)
                for feature, condition in thresholds.items()
            )
        )
        out_of_fold_predictions.update(
            predictions_for(validation_rows, thresholds)
        )

    if len(out_of_fold_predictions) != len(rows):
        raise RuntimeError("Grouped CV did not produce exactly one prediction per image.")

    return (
        calculate_metrics(rows, out_of_fold_predictions),
        " | ".join(fold_threshold_notes),
    )


def make_rule_result(rows, folds, spec, rank=""):
    full_thresholds = derive_rule_thresholds(
        spec["features"],
        rows,
        spec["retention"],
    )
    fit_metrics = calculate_metrics(rows, predictions_for(rows, full_thresholds))
    oof_metrics, fold_notes = evaluate_rule_cv(rows, folds, spec)

    preserves_recall = oof_metrics["recall_percent"] == 100.0
    reduces_fp = oof_metrics["FP"] < V2_BASELINE["FP"]

    result = {
        "rule_id": spec["rule_id"],
        "feature_set": "+".join(spec["features"]),
        "conditions": "; ".join(
            threshold_description(feature, threshold)
            for feature, threshold in full_thresholds.items()
        ),
        "retention_level": spec["retention"],
        "threshold_derivation": (
            "Thresholds are learned from complete-PCB candidate measurements "
            "in the training data; CV conditions: " + fold_notes
        ),
    }
    result.update(
        {f"training_fit_{key}": value for key, value in fit_metrics.items()}
    )
    result.update({f"oof_{key}": value for key, value in oof_metrics.items()})
    result.update(
        {
            "oof_reduces_fp_vs_v2": reduces_fp,
            "oof_preserves_100_percent_recall": preserves_recall,
            "oof_qualifies": preserves_recall and reduces_fp,
            "oof_rank": rank,
        }
    )
    return result


def make_individual_results(rows, folds):
    results = []
    for feature in INDIVIDUAL_FEATURES:
        for retention in RETENTION_LEVELS:
            spec = {
                "features": (feature,),
                "retention": retention,
                "rule_id": f"{feature}__retain_{int(retention * 100)}",
            }
            result = make_rule_result(rows, folds, spec)
            result.update(
                {
                    "feature": feature,
                    "feature_definition": FEATURE_DEFINITIONS[feature],
                    "retention_level": retention,
                    "threshold_policy": (
                        "Positive training-candidate quantile. Area/solidity/"
                        "extent use lower-tail cutoff; normalized perimeter "
                        "uses upper-tail cutoff; aspect ratio uses absolute "
                        "log-distance from training-positive median."
                    ),
                    "derived_full_data_threshold": result["conditions"],
                }
            )
            results.append(result)
    return results


def rank_results(results):
    ranked = sorted(
        results,
        key=lambda result: (
            -float(result["oof_recall_percent"]),
            int(result["oof_FP"]),
            -float(result["oof_f1_percent"]),
            result["rule_id"],
        ),
    )
    for rank, result in enumerate(ranked, start=1):
        result["oof_rank"] = rank
    return ranked


def unique_best_results(ranked):
    qualifying = [
        result
        for result in ranked
        if result["oof_qualifies"]
    ]
    selected = []
    seen = set()
    for result in qualifying + ranked:
        if result["rule_id"] in seen:
            continue
        selected.append(result)
        seen.add(result["rule_id"])
        if len(selected) >= 25 and not qualifying:
            break
        if qualifying and len(selected) >= max(25, len(qualifying)):
            break
    return selected


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def percentile(values, q):
    return quantile(values, q) if values else ""


def make_individual_chart(rows, feature, title, ylabel, output_path):
    groups = (
        "complete_pcb_true_positive",
        "partial_pcb_false_positive",
        "non_pcb_false_positive",
    )
    labels = {
        "complete_pcb_true_positive": "Complete PCB TP",
        "partial_pcb_false_positive": "Partial PCB FP",
        "non_pcb_false_positive": "Non-PCB FP",
    }
    plot_data = []
    plot_labels = []
    for group in groups:
        values = [
            float(row["features"][feature])
            for row in rows
            if row["group"] == group
            and row["candidate_available"]
            and row["features"].get(feature, "") != ""
        ]
        if values:
            plot_data.append(values)
            plot_labels.append(labels[group])

    figure, axis = plt.subplots(figsize=(8, 5))
    if plot_data:
        axis.boxplot(
            plot_data,
            tick_labels=plot_labels,
            showmeans=True,
            showfliers=True,
        )
        axis.set_ylabel(ylabel)
        axis.grid(axis="y", alpha=0.25)
    else:
        axis.text(0.5, 0.5, "No feature measurements", ha="center", va="center")
        axis.set_axis_off()
    axis.set_title(f"{title}\nSelected V2 candidates; distributions overlap")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def create_summary(
    rows,
    invalid_measurements,
    baseline_metrics,
    baseline_matches,
    group_count,
    folds,
    rule_results,
    best_rows,
):
    candidate_rows = [row for row in rows if row["candidate_available"]]
    missing_feature_counts = Counter()
    for row in rows:
        for feature in INDIVIDUAL_FEATURES:
            if row["candidate_available"] and row["features"].get(feature, "") == "":
                missing_feature_counts[feature] += 1

    grouped = defaultdict(list)
    for row in candidate_rows:
        grouped[row["group"]].append(row)

    lines = [
        "V3 MULTI-FEATURE OFFLINE EXPERIMENT",
        "",
        f"Input selected-candidate data: {INPUT_CSV}",
        f"Images in dataset report: {len(rows)}",
        f"Images with selected V2 candidate: {len(candidate_rows)}",
        f"Images without selected candidate: {len(rows) - len(candidate_rows)}",
        f"Invalid/missing feature measurements: {len(invalid_measurements)}",
        f"Identifiable source groups: {group_count}",
        f"Grouped cross-validation folds: {len(folds)}",
        "",
        "BASELINE CHECK",
        (
            f"Recomputed V2 baseline: TP={baseline_metrics['TP']}, "
            f"FP={baseline_metrics['FP']}, TN={baseline_metrics['TN']}, "
            f"FN={baseline_metrics['FN']}"
        ),
        f"Expected V2 baseline: {V2_BASELINE}",
        f"Baseline verified: {'yes' if baseline_matches else 'NO'}",
        "",
        "FEATURE DEFINITIONS",
        "- normalized_perimeter = perimeter / processed-image diagonal.",
        (
            "- perimeter_over_sqrt_contour_area = perimeter / "
            "sqrt(contour area); dimensionless and scale-normalized."
        ),
        "- aspect_ratio = bounding-box width / bounding-box height.",
        "- solidity = contour area / convex hull area.",
        "- extent = contour area / bounding rectangle area.",
        "- Extent is identical to V2 rectangularity; they are aliases, not independent features.",
        (
            "- Polygon vertex count uses approxPolyDP with epsilon = 2% "
            "of closed contour perimeter."
        ),
        "",
        "VALIDATION DESIGN",
        (
            f"Deterministic {len(folds)}-fold grouped cross-validation. "
            "Source groups are inferred from crop-tile source IDs and "
            "Top/Bottom/Front/Back filename pairs; remaining images use "
            "their normalized filename stem."
        ),
        (
            "Within each fold, thresholds are derived from complete-PCB "
            "selected-candidate values in the training folds only. "
            "Out-of-fold metrics are aggregated across all held-out folds."
        ),
        (
            "Rule retention levels are fixed at "
            + ", ".join(f"{value:.0%}" for value in RETENTION_LEVELS)
            + "; these are quantile policies, not hand-picked feature cutoffs."
        ),
        (
            "All rule decisions are conjunctive; the grid tests every "
            "non-empty feature subset and each retention level."
        ),
        "",
        "EXPLORATORY FEATURE DISTRIBUTIONS",
        "Group | n | median | 10th percentile | 90th percentile",
    ]

    for group in (
        "complete_pcb_true_positive",
        "partial_pcb_false_positive",
        "non_pcb_false_positive",
    ):
        for feature in INDIVIDUAL_FEATURES:
            values = [
                float(row["features"][feature])
                for row in grouped[group]
                if row["features"].get(feature, "") != ""
            ]
            if values:
                lines.append(
                    f"{group} | {feature} | n={len(values)} | "
                    f"median={statistics.median(values):.6g} | "
                    f"p10={percentile(values, 0.10):.6g} | "
                    f"p90={percentile(values, 0.90):.6g}"
                )
            else:
                lines.append(f"{group} | {feature} | n=0 | no measurements")

    lines.extend(
        [
            "",
            "MISSING OR INVALID MEASUREMENTS",
        ]
    )
    if missing_feature_counts:
        lines.extend(
            f"- {feature}: {count} candidate rows missing/invalid"
            for feature, count in sorted(missing_feature_counts.items())
        )
    else:
        lines.append("- No missing individual-feature values among candidates.")
    if invalid_measurements:
        lines.append("Rows with measurement issues:")
        lines.extend(
            f"- {row['relative_path']}: {row['measurement_issues']}"
            for row in invalid_measurements
        )
    else:
        lines.append("- No invalid measurement rows.")

    lines.extend(
        [
            "",
            "CROSS-VALIDATED RULE RESULTS",
            (
                f"Rules tested: {len(rule_results)}. "
                "Priority: highest OOF recall, lowest OOF FP, highest OOF F1."
            ),
        ]
    )
    qualifying = [row for row in rule_results if row["oof_qualifies"]]
    lines.append(
        "Rules preserving 100% OOF recall and reducing false positives: "
        f"{len(qualifying)}"
    )
    if qualifying:
        for result in qualifying[:15]:
            lines.append(
                f"- {result['rule_id']}: OOF TP={result['oof_TP']}, "
                f"FP={result['oof_FP']} "
                f"(partial={result['oof_partial_fp']}, "
                f"non-PCB={result['oof_non_pcb_fp']}), "
                f"TN={result['oof_TN']}, FN={result['oof_FN']}, "
                f"recall={result['oof_recall_percent']:.2f}%, "
                f"F1={result['oof_f1_percent']:.2f}%"
            )
    else:
        lines.append(
            "No tested rule meets both conditions on grouped out-of-fold "
            "predictions."
        )

    lines.extend(
        [
            "",
            "Best configurations file contains the top-ranked OOF rules "
            "and, if present, every qualifying rule.",
            (
                "Training-fit results are exploratory and are not "
                "generalization estimates. OOF results are internal grouped "
                "validation, not independent external validation."
            ),
            (
                "Feature dependence matters: solidity and extent can correlate "
                "with area and shape; extent is exactly V2 rectangularity. "
                "Conjunctive rules may therefore compound rather than provide "
                "independent evidence."
            ),
            (
                "Filename-based grouping is heuristic. Unrecognized shared "
                "image sources may not be grouped together; inspect the "
                "source_group column before relying on CV estimates."
            ),
            (
                "The same dataset informed feature exploration and rule "
                "definition. Grouped CV reduces source leakage but does not "
                "turn this experiment into independent validation."
            ),
            "No rules are deployed or applied to the actual validator.",
            "",
            "CHARTS",
        ]
    )
    for feature, _, _ in CHART_FEATURES:
        lines.append(f"- {feature}_by_group.png")
    lines.append("- Individual charts compare complete PCB TP, partial PCB FP, and non-PCB FP.")

    if best_rows:
        lines.extend(
            [
                "",
                "TOP GROUPED-VALIDATION CONFIGURATIONS",
                "rank | rule | feature set | OOF TP/FP/TN/FN | OOF recall | OOF F1",
            ]
        )
        for result in best_rows[:10]:
            lines.append(
                f"{result['oof_rank']} | {result['rule_id']} | "
                f"{result['feature_set']} | "
                f"{result['oof_TP']}/{result['oof_FP']}/"
                f"{result['oof_TN']}/{result['oof_FN']} | "
                f"{result['oof_recall_percent']:.2f}% | "
                f"{result['oof_f1_percent']:.2f}%"
            )

    return "\n".join(lines) + "\n"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_rows = read_selected_rows()
    rows = [normalize_selected_row(row) for row in raw_rows]

    if not rows:
        raise ValueError("No image rows found in selected-candidate data.")

    for row in rows:
        row["group"] = (
            GROUP_NAME[(row["category"], row["actual_v2_candidate"])]
            if row["image_status"] == "analyzed"
            else "unreadable"
        )

    baseline_metrics, baseline_matches = verify_baseline(rows)
    if not baseline_matches:
        raise RuntimeError(
            "Selected-candidate rows do not reproduce the required V2 "
            f"baseline. Recomputed={baseline_metrics}; expected={V2_BASELINE}."
        )

    candidate_rows = [row for row in rows if row["candidate_available"]]
    invalid_measurements = [
        row for row in candidate_rows if row["measurement_issues"]
    ]

    evaluable_rows = [
        row for row in rows if row["image_status"] == "analyzed"
    ]
    folds, group_count = make_grouped_folds(evaluable_rows, FOLD_COUNT)
    specs = rule_specs()
    rule_results = [
        make_rule_result(evaluable_rows, folds, spec)
        for spec in specs
    ]
    ranked_rules = rank_results(rule_results)
    best_rows = unique_best_results(ranked_rules)

    individual_results = make_individual_results(evaluable_rows, folds)

    normalized_rows = []
    for row in rows:
        normalized_rows.append(
            {
                key: value
                for key, value in row.items()
                if key != "features" and key != "group"
            }
            | {"group": row["group"]}
        )

    normalized_fields = NORMALIZED_FIELDS + ["group"]
    individual_fields = list(dict.fromkeys(INDIVIDUAL_RESULT_FIELDS))

    write_csv(
        OUTPUT_DIR / "normalized_feature_data.csv",
        normalized_fields,
        normalized_rows,
    )
    write_csv(
        OUTPUT_DIR / "individual_feature_results.csv",
        individual_fields,
        individual_results,
    )
    write_csv(
        OUTPUT_DIR / "multifeature_rule_results.csv",
        RULE_RESULT_FIELDS,
        ranked_rules,
    )

    best_output_rows = []
    qualifying = [row for row in ranked_rules if row["oof_qualifies"]]
    selected_best = qualifying + [
        row
        for row in ranked_rules
        if row not in qualifying
    ][: max(0, 25 - len(qualifying))]
    for row in selected_best:
        best_output_rows.append(
            {
                "selection_basis": (
                    "qualifies_100_percent_OOF_recall_and_reduced_FP"
                    if row["oof_qualifies"]
                    else "top_ranked_OOF_not_qualifying"
                ),
                **row,
            }
        )

    write_csv(
        OUTPUT_DIR / "best_configurations.csv",
        BEST_FIELDS,
        best_output_rows,
    )

    chart_paths = []
    for feature, title, ylabel in CHART_FEATURES:
        chart_path = OUTPUT_DIR / f"{feature}_by_group.png"
        make_individual_chart(rows, feature, title, ylabel, chart_path)
        chart_paths.append(chart_path)

    summary = create_summary(
        rows,
        invalid_measurements,
        baseline_metrics,
        baseline_matches,
        group_count,
        folds,
        ranked_rules,
        best_output_rows,
    )
    (OUTPUT_DIR / "v3_feasibility_summary.txt").write_text(
        summary,
        encoding="utf-8",
    )

    print(f"Normalized feature data: {OUTPUT_DIR / 'normalized_feature_data.csv'}")
    print(f"Individual feature results: {OUTPUT_DIR / 'individual_feature_results.csv'}")
    print(f"Multifeature rule results: {OUTPUT_DIR / 'multifeature_rule_results.csv'}")
    print(f"Best configurations: {OUTPUT_DIR / 'best_configurations.csv'}")
    print(f"Feasibility summary: {OUTPUT_DIR / 'v3_feasibility_summary.txt'}")
    print(f"Charts generated: {len(chart_paths)}")
    print(
        f"Baseline verified ({baseline_metrics['TP']} TP, "
        f"{baseline_metrics['FP']} FP, {baseline_metrics['TN']} TN, "
        f"{baseline_metrics['FN']} FN); "
        f"grouped folds={len(folds)}, source groups={group_count}, "
        f"rules={len(ranked_rules)}"
    )


if __name__ == "__main__":
    main()
