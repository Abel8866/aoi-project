import csv
import math
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_CSV = (
    PROJECT_ROOT
    / "runs"
    / "pcb_geometry_comparison"
    / "all_images_geometry.csv"
)
OUTPUT_DIR = PROJECT_ROOT / "runs" / "pcb_threshold_optimization"

LABELS = {
    "complete_pcb": True,
    "partial_pcb": False,
    "non_pcb": False,
}

AREA_THRESHOLDS = (0.13, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50)
RECTANGULARITY_THRESHOLDS = (
    0.20,
    0.25,
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
)
BASELINE_MIN_AREA_RATIO = 0.13
BASELINE_MIN_RECTANGULARITY = 0.20
MAX_AREA_RATIO = 0.98

REFERENCE_BASELINE = {
    "TP": 84,
    "FP": 33,
    "TN": 16,
    "FN": 0,
    "partial_fp": 22,
    "non_pcb_fp": 11,
}

REQUIRED_COLUMNS = {
    "relative_path",
    "category",
    "expected_candidate",
    "image_status",
    "v2_predicted_candidate",
    "candidate_area_ratio",
    "candidate_rectangularity",
}

RESULT_FIELDS = [
    "experiment",
    "min_area_ratio",
    "min_rectangularity",
    "max_area_ratio",
    "TP",
    "FP",
    "TN",
    "FN",
    "accuracy_percent",
    "precision_percent",
    "recall_percent",
    "specificity_percent",
    "f1_score_percent",
    "partial_pcb_false_positives",
    "non_pcb_false_positives",
    "fp_reduction_vs_v2",
    "partial_fp_reduction_vs_v2",
    "non_pcb_fp_reduction_vs_v2",
    "preserves_100_percent_recall",
    "reduces_false_positives",
    "qualifies",
    "overall_rank",
    "qualifying_rank",
]


def parse_bool(value, field_name, image_path):
    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "yes"}:
        return True
    if normalized in {"false", "0", "no"}:
        return False
    raise ValueError(
        f"Invalid boolean in {field_name} for {image_path}: {value!r}"
    )


def parse_measurement(value, field_name, image_path):
    try:
        measurement = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"Missing or invalid {field_name} for candidate "
            f"{image_path}: {value!r}"
        ) from error

    if not math.isfinite(measurement):
        raise ValueError(
            f"Non-finite {field_name} for candidate {image_path}: {value!r}"
        )
    return measurement


def load_image_measurements():
    if not INPUT_CSV.is_file():
        raise FileNotFoundError(f"Geometry CSV not found: {INPUT_CSV}")

    measurements = []
    skipped_unreadable = 0
    skipped_unusable = 0

    with INPUT_CSV.open("r", newline="", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        columns = set(reader.fieldnames or [])
        missing_columns = REQUIRED_COLUMNS - columns
        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(
                f"Geometry CSV is missing required column(s): {missing}"
            )

        for row in reader:
            category = row["category"].strip()
            image_path = row["relative_path"].strip()

            if category == "unusable":
                skipped_unusable += 1
                continue
            if category not in LABELS:
                raise ValueError(
                    f"Unexpected category in geometry CSV: {category!r}"
                )

            if row["image_status"].strip().lower() == "unreadable":
                skipped_unreadable += 1
                continue
            if row["image_status"].strip().lower() != "analyzed":
                raise ValueError(
                    f"Unexpected image_status for {image_path}: "
                    f"{row['image_status']!r}"
                )

            expected = parse_bool(
                row["expected_candidate"],
                "expected_candidate",
                image_path,
            )
            if expected != LABELS[category]:
                raise ValueError(
                    f"Label mismatch for {image_path}: CSV says "
                    f"{expected}, configured label for {category} is "
                    f"{LABELS[category]}."
                )

            baseline_candidate = parse_bool(
                row["v2_predicted_candidate"],
                "v2_predicted_candidate",
                image_path,
            )

            candidate_area_ratio = None
            candidate_rectangularity = None
            if baseline_candidate:
                candidate_area_ratio = parse_measurement(
                    row["candidate_area_ratio"],
                    "candidate_area_ratio",
                    image_path,
                )
                candidate_rectangularity = parse_measurement(
                    row["candidate_rectangularity"],
                    "candidate_rectangularity",
                    image_path,
                )

            measurements.append(
                {
                    "relative_path": image_path,
                    "category": category,
                    "expected": expected,
                    "baseline_candidate": baseline_candidate,
                    "candidate_area_ratio": candidate_area_ratio,
                    "candidate_rectangularity": candidate_rectangularity,
                }
            )

    return measurements, skipped_unreadable, skipped_unusable


def calculate_metrics(measurements, min_area_ratio, min_rectangularity):
    tp = fp = tn = fn = 0
    partial_fp = non_pcb_fp = 0

    for item in measurements:
        candidate_found = item["baseline_candidate"]
        if candidate_found:
            candidate_found = (
                item["candidate_area_ratio"] >= min_area_ratio
                and item["candidate_area_ratio"] <= MAX_AREA_RATIO
                and item["candidate_rectangularity"] >= min_rectangularity
            )

        if item["expected"] and candidate_found:
            tp += 1
        elif item["expected"] and not candidate_found:
            fn += 1
        elif not item["expected"] and candidate_found:
            fp += 1
            if item["category"] == "partial_pcb":
                partial_fp += 1
            elif item["category"] == "non_pcb":
                non_pcb_fp += 1
        else:
            tn += 1

    total = tp + fp + tn + fn
    accuracy = (tp + tn) / total * 100 if total else 0.0
    precision = tp / (tp + fp) * 100 if tp + fp else 0.0
    recall = tp / (tp + fn) * 100 if tp + fn else 0.0
    specificity = tn / (tn + fp) * 100 if tn + fp else 0.0
    f1_score = (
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
        "f1_score_percent": f1_score,
        "partial_pcb_false_positives": partial_fp,
        "non_pcb_false_positives": non_pcb_fp,
    }


def make_configuration(experiment, min_area_ratio, min_rectangularity, data):
    preserves_recall = data["recall_percent"] == 100.0
    reduces_false_positives = data["FP"] < REFERENCE_BASELINE["FP"]

    return {
        "experiment": experiment,
        "min_area_ratio": min_area_ratio,
        "min_rectangularity": min_rectangularity,
        "max_area_ratio": MAX_AREA_RATIO,
        **data,
        "fp_reduction_vs_v2": REFERENCE_BASELINE["FP"] - data["FP"],
        "partial_fp_reduction_vs_v2": (
            REFERENCE_BASELINE["partial_fp"]
            - data["partial_pcb_false_positives"]
        ),
        "non_pcb_fp_reduction_vs_v2": (
            REFERENCE_BASELINE["non_pcb_fp"]
            - data["non_pcb_false_positives"]
        ),
        "preserves_100_percent_recall": preserves_recall,
        "reduces_false_positives": reduces_false_positives,
        "qualifies": preserves_recall and reduces_false_positives,
        "overall_rank": "",
        "qualifying_rank": "",
    }


def ranking_key(result):
    return (
        -result["recall_percent"],
        result["FP"],
        -result["f1_score_percent"],
        result["min_area_ratio"],
        result["min_rectangularity"],
        result["experiment"],
    )


def run_sweeps(measurements):
    configurations = []

    for min_area_ratio in AREA_THRESHOLDS:
        data = calculate_metrics(
            measurements,
            min_area_ratio,
            BASELINE_MIN_RECTANGULARITY,
        )
        configurations.append(
            make_configuration(
                "individual_min_area",
                min_area_ratio,
                BASELINE_MIN_RECTANGULARITY,
                data,
            )
        )

    for min_rectangularity in RECTANGULARITY_THRESHOLDS:
        data = calculate_metrics(
            measurements,
            BASELINE_MIN_AREA_RATIO,
            min_rectangularity,
        )
        configurations.append(
            make_configuration(
                "individual_min_rectangularity",
                BASELINE_MIN_AREA_RATIO,
                min_rectangularity,
                data,
            )
        )

    for min_area_ratio in AREA_THRESHOLDS:
        for min_rectangularity in RECTANGULARITY_THRESHOLDS:
            data = calculate_metrics(
                measurements,
                min_area_ratio,
                min_rectangularity,
            )
            configurations.append(
                make_configuration(
                    "combined",
                    min_area_ratio,
                    min_rectangularity,
                    data,
                )
            )

    ranked = sorted(configurations, key=ranking_key)
    for rank, result in enumerate(ranked, start=1):
        result["overall_rank"] = rank

    qualifying = [result for result in ranked if result["qualifies"]]
    for rank, result in enumerate(qualifying, start=1):
        result["qualifying_rank"] = rank

    return configurations, ranked, qualifying


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def format_metrics(result):
    return (
        f"TP={result['TP']}, FP={result['FP']} "
        f"(partial={result['partial_pcb_false_positives']}, "
        f"non-PCB={result['non_pcb_false_positives']}), "
        f"TN={result['TN']}, FN={result['FN']}, "
        f"recall={result['recall_percent']:.2f}%, "
        f"precision={result['precision_percent']:.2f}%, "
        f"F1={result['f1_score_percent']:.2f}%"
    )


def create_summary(
    measurements,
    skipped_unreadable,
    skipped_unusable,
    baseline_metrics,
    baseline_matches_reference,
    configurations,
    ranked,
    qualifying,
):
    experiment_counts = {
        "individual_min_area": len(AREA_THRESHOLDS),
        "individual_min_rectangularity": len(RECTANGULARITY_THRESHOLDS),
        "combined": (
            len(AREA_THRESHOLDS) * len(RECTANGULARITY_THRESHOLDS)
        ),
    }

    lines = [
        "PCB PRESENCE THRESHOLD OPTIMIZATION",
        "",
        f"Input CSV: {INPUT_CSV}",
        "Thresholds are evaluated on individual image records, not group averages.",
        f"Usable analyzed images: {len(measurements)}",
        f"Skipped unreadable images: {skipped_unreadable}",
        f"Skipped unusable images: {skipped_unusable}",
        f"Maximum area ratio held constant: {MAX_AREA_RATIO:.2f}",
        "",
        "EXPERIMENTS",
        (
            "A1 minimum-area sweep: "
            + ", ".join(f"{value:.2f}" for value in AREA_THRESHOLDS)
            + f" ({experiment_counts['individual_min_area']} configurations)"
        ),
        (
            "A2 minimum-rectangularity sweep: "
            + ", ".join(
                f"{value:.2f}" for value in RECTANGULARITY_THRESHOLDS
            )
            + (
                f" ({experiment_counts['individual_min_rectangularity']} "
                "configurations)"
            )
        ),
        (
            "B combined sweep: "
            f"{experiment_counts['combined']} area/rectangularity combinations"
        ),
        f"Total result rows: {len(configurations)}",
        "",
        "V2 BASELINE",
        (
            "Reference confusion matrix: "
            f"TP={REFERENCE_BASELINE['TP']}, FP={REFERENCE_BASELINE['FP']}, "
            f"TN={REFERENCE_BASELINE['TN']}, FN={REFERENCE_BASELINE['FN']}"
        ),
        (
            "Recomputed from CSV at min_area_ratio=0.13 and "
            f"min_rectangularity=0.20: {format_metrics(baseline_metrics)}"
        ),
        (
            "CSV baseline matches reference: "
            f"{'yes' if baseline_matches_reference else 'NO - inspect input data'}"
        ),
        "",
        "QUALIFYING CONFIGURATIONS",
        (
            "A configuration qualifies only if it keeps 100% recall and "
            "reduces total false positives below 33."
        ),
        f"Number of qualifying tested rows: {len(qualifying)}",
    ]

    if qualifying:
        lines.append(
            "Rank order: recall (highest), false positives (lowest), "
            "then F1-score (highest)."
        )
        lines.append(
            "rank | experiment | min area | min rectangularity | results"
        )
        for result in qualifying[:15]:
            lines.append(
                f"{result['qualifying_rank']} | {result['experiment']} | "
                f"{result['min_area_ratio']:.2f} | "
                f"{result['min_rectangularity']:.2f} | "
                f"{format_metrics(result)}"
            )
        if len(qualifying) > 15:
            lines.append(
                "Remaining qualifying configurations are listed in "
                "best_configurations.csv."
            )
    else:
        lines.append("No tested configuration met both requirements.")
        lines.append("Top ranked tested configurations (same ranking order):")
        lines.append(
            "rank | experiment | min area | min rectangularity | results"
        )
        for result in ranked[:10]:
            lines.append(
                f"{result['overall_rank']} | {result['experiment']} | "
                f"{result['min_area_ratio']:.2f} | "
                f"{result['min_rectangularity']:.2f} | "
                f"{format_metrics(result)}"
            )

    lines.extend(
        [
            "",
            "TRADE-OFFS AND LIMITATIONS",
            (
                "- Higher minimum thresholds can reject false-positive "
                "candidates, but may also reject complete-PCB candidates "
                "and reduce recall."
            ),
            (
                "- Ranking prioritizes recall, then fewer total false "
                "positives, then F1-score; accuracy alone is not used to "
                "select configurations."
            ),
            (
                "- The input CSV stores only each image's V2-selected "
                "candidate, not measurements for every contour. This sweep "
                "retests that stored candidate against each threshold; it "
                "cannot model fallback to another contour if the stored "
                "candidate fails a stricter threshold."
            ),
            (
                "- Images with no V2 candidate remain rejected; no candidate "
                "measurements are inferred for them."
            ),
            (
                "- These are experiments on the current evaluation dataset, "
                "not evidence of generalization to unseen PCB images. "
                "No thresholds are applied to the validator."
            ),
        ]
    )

    return "\n".join(lines) + "\n"


def main():
    measurements, skipped_unreadable, skipped_unusable = (
        load_image_measurements()
    )
    if not measurements:
        raise ValueError("No readable labeled images were found in the CSV.")

    baseline_metrics = calculate_metrics(
        measurements,
        BASELINE_MIN_AREA_RATIO,
        BASELINE_MIN_RECTANGULARITY,
    )
    baseline_matches_reference = all(
        baseline_metrics[key] == REFERENCE_BASELINE[key]
        for key in ("TP", "FP", "TN", "FN")
    ) and (
        baseline_metrics["partial_pcb_false_positives"]
        == REFERENCE_BASELINE["partial_fp"]
    ) and (
        baseline_metrics["non_pcb_false_positives"]
        == REFERENCE_BASELINE["non_pcb_fp"]
    )

    configurations, ranked, qualifying = run_sweeps(measurements)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results_path = OUTPUT_DIR / "threshold_sweep_results.csv"
    best_path = OUTPUT_DIR / "best_configurations.csv"
    summary_path = OUTPUT_DIR / "threshold_optimization_summary.txt"

    write_csv(results_path, RESULT_FIELDS, ranked)
    write_csv(best_path, RESULT_FIELDS, qualifying)
    summary_path.write_text(
        create_summary(
            measurements,
            skipped_unreadable,
            skipped_unusable,
            baseline_metrics,
            baseline_matches_reference,
            configurations,
            ranked,
            qualifying,
        ),
        encoding="utf-8",
    )

    print(f"Threshold results saved: {results_path}")
    print(f"Qualifying configurations saved: {best_path}")
    print(f"Optimization summary saved: {summary_path}")
    print(
        f"Configurations tested: {len(configurations)} "
        f"(qualifying: {len(qualifying)})"
    )


if __name__ == "__main__":
    main()
