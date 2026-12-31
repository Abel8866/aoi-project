import csv
import sys
from collections import Counter
from pathlib import Path

import cv2


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.validation.pcb_presence_validator import PCBPresenceValidator


DATASET_DIR = PROJECT_ROOT / "test_images"
OUTPUT_DIR = PROJECT_ROOT / "runs" / "pcb_contour_optimization"

CATEGORIES = {
    "complete_pcb": True,
    "partial_pcb": False,
    "non_pcb": False,
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

MIN_AREA_RATIOS = (0.13, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50)
MIN_RECTANGULARITIES = (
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
BASELINE_MAX_AREA_RATIO = 0.98
BASELINE_MIN_RECTANGULARITY = 0.20

EXPECTED_BASELINE = {
    "TP": 84,
    "FP": 33,
    "TN": 16,
    "FN": 0,
    "partial_pcb_false_positives": 22,
    "non_pcb_false_positives": 11,
}

CONTOUR_FIELDS = [
    "image_relative_path",
    "image_filename",
    "ground_truth_category",
    "expected_candidate",
    "image_width",
    "image_height",
    "processed_width",
    "processed_height",
    "contour_index",
    "contour_area",
    "area_ratio",
    "bbox_x",
    "bbox_y",
    "bbox_width",
    "bbox_height",
    "rectangularity",
    "bbox_coverage_percent",
    "touches_left_boundary",
    "touches_top_boundary",
    "touches_right_boundary",
    "touches_bottom_boundary",
    "touches_any_boundary",
    "distance_left_px",
    "distance_top_px",
    "distance_right_px",
    "distance_bottom_px",
    "coordinate_space",
    "v2_eligible",
    "selected_by_v2_baseline",
]

IMAGE_FIELDS = [
    "relative_path",
    "filename",
    "category",
    "expected_candidate",
    "image_status",
    "error",
    "image_width",
    "image_height",
    "processed_width",
    "processed_height",
    "resize_scale_x",
    "resize_scale_y",
    "external_contour_count",
    "validator_input_valid",
    "actual_validator_status",
    "actual_validator_message",
    "actual_validator_candidate_found",
    "simulated_v2_candidate_found",
    "simulated_v2_selected_contour_index",
    "v2_qualifying_contour_count",
    "baseline_prediction_agrees",
    "no_external_contours",
    "no_qualifying_contour_under_v2",
]

UNREADABLE_FIELDS = [
    "relative_path",
    "filename",
    "category",
    "error",
]

RESULT_FIELDS = [
    "min_area_ratio",
    "max_area_ratio",
    "min_rectangularity",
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


def measure_contour(contour, contour_index, image_width, image_height):
    area = float(cv2.contourArea(contour))
    x, y, width, height = cv2.boundingRect(contour)
    bounding_area = width * height
    image_area = image_width * image_height

    return {
        "contour_index": contour_index,
        "contour_area": area,
        "area_ratio": area / image_area if image_area else 0.0,
        "bbox_x": int(x),
        "bbox_y": int(y),
        "bbox_width": int(width),
        "bbox_height": int(height),
        "rectangularity": (
            area / bounding_area if bounding_area else 0.0
        ),
        "bbox_coverage_percent": (
            bounding_area / image_area * 100 if image_area else 0.0
        ),
        "touches_left_boundary": x <= 0,
        "touches_top_boundary": y <= 0,
        "touches_right_boundary": x + width >= image_width,
        "touches_bottom_boundary": y + height >= image_height,
        "touches_any_boundary": (
            x <= 0
            or y <= 0
            or x + width >= image_width
            or y + height >= image_height
        ),
        "distance_left_px": int(max(0, x)),
        "distance_top_px": int(max(0, y)),
        "distance_right_px": int(max(0, image_width - (x + width))),
        "distance_bottom_px": int(max(0, image_height - (y + height))),
        "coordinate_space": "processed_image_pixels",
    }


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


def is_eligible(contour_data, min_area_ratio, max_area_ratio, min_rectangularity):
    if contour_data["contour_area"] <= 0:
        return False
    if not (
        min_area_ratio
        <= contour_data["area_ratio"]
        <= max_area_ratio
    ):
        return False
    if (
        contour_data["bbox_width"] * contour_data["bbox_height"]
        == 0
    ):
        return False
    return contour_data["rectangularity"] >= min_rectangularity


def select_largest_eligible(contour_data_list, min_area_ratio, max_area_ratio, min_rectangularity):
    best_candidate = None
    best_area = 0.0

    for contour_data in contour_data_list:
        if not is_eligible(
            contour_data,
            min_area_ratio,
            max_area_ratio,
            min_rectangularity,
        ):
            continue

        if contour_data["contour_area"] > best_area:
            best_area = contour_data["contour_area"]
            best_candidate = contour_data

    return best_candidate


def candidate_matches_validator(simulated, validator_result):
    actual = validator_result.get("candidate")
    if simulated is None or actual is None:
        return simulated is None and actual is None

    return (
        actual["x"] == simulated["bbox_x"]
        and actual["y"] == simulated["bbox_y"]
        and actual["width"] == simulated["bbox_width"]
        and actual["height"] == simulated["bbox_height"]
        and actual["area_ratio"] == round(simulated["area_ratio"], 4)
        and actual["rectangularity"]
        == round(simulated["rectangularity"], 4)
    )


def image_paths_for_category(category):
    folder = DATASET_DIR / category
    if not folder.is_dir():
        return None

    return sorted(
        path
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def analyze_image(image_path, category, expected, validator):
    relative_path = image_path.relative_to(DATASET_DIR).as_posix()
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)

    if image is None:
        unreadable = {
            "relative_path": relative_path,
            "filename": image_path.name,
            "category": category,
            "error": "cv2.imread returned None",
        }
        image_info = {field: "" for field in IMAGE_FIELDS}
        image_info.update(
            {
                "relative_path": relative_path,
                "filename": image_path.name,
                "category": category,
                "expected_candidate": expected,
                "image_status": "unreadable",
                "error": unreadable["error"],
            }
        )
        return image_info, [], unreadable, None, None

    image_height, image_width = image.shape[:2]
    validator_result = validator.validate(image)
    validator_input_valid = image_height >= 100 and image_width >= 100

    processed = resize_for_validator(image)
    processed_height, processed_width = processed.shape[:2]
    scale_x = processed_width / image_width
    scale_y = processed_height / image_height

    contours = extract_contours(processed)
    contour_data_list = [
        measure_contour(contour, index, processed_width, processed_height)
        for index, contour in enumerate(contours)
    ]

    for contour_data in contour_data_list:
        contour_data["v2_eligible"] = (
            validator_input_valid
            and is_eligible(
                contour_data,
                validator.min_area_ratio,
                validator.max_area_ratio,
                validator.min_rectangularity,
            )
        )

    simulated_candidate = (
        select_largest_eligible(
            contour_data_list,
            validator.min_area_ratio,
            validator.max_area_ratio,
            validator.min_rectangularity,
        )
        if validator_input_valid
        else None
    )
    actual_prediction = validator_result["candidate_found"]
    simulated_prediction = simulated_candidate is not None
    selection_matches = candidate_matches_validator(
        simulated_candidate,
        validator_result,
    )
    prediction_agrees = actual_prediction == simulated_prediction

    for contour_data in contour_data_list:
        contour_data["selected_by_v2_baseline"] = (
            simulated_candidate is not None
            and contour_data["contour_index"]
            == simulated_candidate["contour_index"]
        )
        contour_data.update(
            {
                "image_relative_path": relative_path,
                "image_filename": image_path.name,
                "ground_truth_category": category,
                "expected_candidate": expected,
                "image_width": image_width,
                "image_height": image_height,
                "processed_width": processed_width,
                "processed_height": processed_height,
            }
        )

    image_info = {
        "relative_path": relative_path,
        "filename": image_path.name,
        "category": category,
        "expected_candidate": expected,
        "image_status": "analyzed",
        "error": "",
        "image_width": image_width,
        "image_height": image_height,
        "processed_width": processed_width,
        "processed_height": processed_height,
        "resize_scale_x": scale_x,
        "resize_scale_y": scale_y,
        "external_contour_count": len(contours),
        "validator_input_valid": validator_input_valid,
        "actual_validator_status": validator_result["status"],
        "actual_validator_message": validator_result["message"],
        "actual_validator_candidate_found": actual_prediction,
        "simulated_v2_candidate_found": simulated_prediction,
        "simulated_v2_selected_contour_index": (
            simulated_candidate["contour_index"]
            if simulated_candidate is not None
            else ""
        ),
        "v2_qualifying_contour_count": sum(
            contour_data["v2_eligible"] for contour_data in contour_data_list
        ),
        "baseline_prediction_agrees": prediction_agrees,
        "no_external_contours": len(contours) == 0,
        "no_qualifying_contour_under_v2": (
            validator_input_valid and simulated_candidate is None
        ),
    }

    image_record = {
        "relative_path": relative_path,
        "category": category,
        "expected": expected,
        "actual_prediction": actual_prediction,
        "simulated_prediction": simulated_prediction,
        "validator_input_valid": validator_input_valid,
        "contours": contour_data_list,
        "no_external_contours": len(contours) == 0,
        "no_qualifying_contour_under_v2": (
            validator_input_valid and simulated_candidate is None
        ),
        "prediction_agrees": prediction_agrees,
        "selection_matches": selection_matches,
        "actual_validator_status": validator_result["status"],
    }

    return image_info, contour_data_list, None, image_record, selection_matches


def compute_confusion(image_records, prediction_key):
    tp = fp = tn = fn = 0
    partial_fp = non_pcb_fp = 0

    for record in image_records:
        predicted = record[prediction_key]
        expected = record["expected"]

        if expected and predicted:
            tp += 1
        elif expected and not predicted:
            fn += 1
        elif not expected and predicted:
            fp += 1
            if record["category"] == "partial_pcb":
                partial_fp += 1
            elif record["category"] == "non_pcb":
                non_pcb_fp += 1
        else:
            tn += 1

    total = tp + fp + tn + fn
    precision = tp / (tp + fp) * 100 if tp + fp else 0.0
    recall = tp / (tp + fn) * 100 if tp + fn else 0.0
    specificity = tn / (tn + fp) * 100 if tn + fp else 0.0
    accuracy = (tp + tn) / total * 100 if total else 0.0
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


def make_sweep_result(image_records, min_area_ratio, min_rectangularity):
    configured_records = []
    for record in image_records:
        selected = (
            select_largest_eligible(
                record["contours"],
                min_area_ratio,
                BASELINE_MAX_AREA_RATIO,
                min_rectangularity,
            )
            if record["validator_input_valid"]
            else None
        )
        configured_records.append(
            {
                "category": record["category"],
                "expected": record["expected"],
                "predicted": selected is not None,
            }
        )

    metrics = compute_confusion(configured_records, "predicted")
    preserves_recall = metrics["recall_percent"] == 100.0
    reduces_false_positives = metrics["FP"] < EXPECTED_BASELINE["FP"]

    return {
        "min_area_ratio": min_area_ratio,
        "max_area_ratio": BASELINE_MAX_AREA_RATIO,
        "min_rectangularity": min_rectangularity,
        **metrics,
        "fp_reduction_vs_v2": EXPECTED_BASELINE["FP"] - metrics["FP"],
        "partial_fp_reduction_vs_v2": (
            EXPECTED_BASELINE["partial_pcb_false_positives"]
            - metrics["partial_pcb_false_positives"]
        ),
        "non_pcb_fp_reduction_vs_v2": (
            EXPECTED_BASELINE["non_pcb_false_positives"]
            - metrics["non_pcb_false_positives"]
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
    )


def run_threshold_sweep(image_records):
    results = [
        make_sweep_result(image_records, min_area_ratio, min_rectangularity)
        for min_area_ratio in MIN_AREA_RATIOS
        for min_rectangularity in MIN_RECTANGULARITIES
    ]
    ranked = sorted(results, key=ranking_key)
    for rank, result in enumerate(ranked, start=1):
        result["overall_rank"] = rank

    qualifying = [result for result in ranked if result["qualifies"]]
    for rank, result in enumerate(qualifying, start=1):
        result["qualifying_rank"] = rank

    return ranked, qualifying


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def expected_confusion_matches(metrics):
    return all(
        metrics[key] == EXPECTED_BASELINE[key]
        for key in ("TP", "FP", "TN", "FN")
    ) and (
        metrics["partial_pcb_false_positives"]
        == EXPECTED_BASELINE["partial_pcb_false_positives"]
    ) and (
        metrics["non_pcb_false_positives"]
        == EXPECTED_BASELINE["non_pcb_false_positives"]
    )


def format_confusion(metrics):
    return (
        f"TP={metrics['TP']}, FP={metrics['FP']} "
        f"(partial={metrics['partial_pcb_false_positives']}, "
        f"non-PCB={metrics['non_pcb_false_positives']}), "
        f"TN={metrics['TN']}, FN={metrics['FN']}, "
        f"accuracy={metrics['accuracy_percent']:.2f}%, "
        f"precision={metrics['precision_percent']:.2f}%, "
        f"recall={metrics['recall_percent']:.2f}%, "
        f"specificity={metrics['specificity_percent']:.2f}%, "
        f"F1={metrics['f1_score_percent']:.2f}%"
    )


def format_expected_baseline():
    return (
        f"TP={EXPECTED_BASELINE['TP']}, "
        f"FP={EXPECTED_BASELINE['FP']} "
        f"(partial={EXPECTED_BASELINE['partial_pcb_false_positives']}, "
        f"non-PCB={EXPECTED_BASELINE['non_pcb_false_positives']}), "
        f"TN={EXPECTED_BASELINE['TN']}, FN={EXPECTED_BASELINE['FN']}"
    )


def create_summary(
    image_infos,
    image_records,
    unreadable_rows,
    missing_categories,
    actual_baseline,
    simulated_baseline,
    prediction_disagreements,
    candidate_disagreements,
    baseline_verified,
    sweep_results,
    qualifying_results,
    optimization_skipped,
):
    readable_infos = [
        row for row in image_infos if row["image_status"] == "analyzed"
    ]
    no_contour_rows = [
        row for row in readable_infos if row["no_external_contours"]
    ]
    no_qualifier_rows = [
        row
        for row in readable_infos
        if row["no_qualifying_contour_under_v2"]
    ]
    contour_count_distribution = Counter(
        int(row["external_contour_count"]) for row in readable_infos
    )

    lines = [
        "PCB CONTOUR-LEVEL THRESHOLD OPTIMIZATION",
        "",
        f"Dataset directory: {DATASET_DIR}",
        "Labels: complete_pcb=True; partial_pcb=False; non_pcb=False.",
        "The unusable category is excluded.",
        f"Readable images: {len(readable_infos)}",
        f"Unreadable images: {len(unreadable_rows)}",
        f"Missing category folders: {len(missing_categories)}",
        f"External contour records: {sum(len(row['contours']) for row in image_records)}",
        "",
        "BASELINE REPRODUCTION",
        (
            "V2 thresholds: min_area_ratio=0.13, max_area_ratio=0.98, "
            "min_rectangularity=0.20"
        ),
        f"Expected baseline: {format_expected_baseline()}",
        f"Actual validator: {format_confusion(actual_baseline)}",
        f"Contour simulation: {format_confusion(simulated_baseline)}",
        f"Baseline verified: {'yes' if baseline_verified else 'NO'}",
        f"Prediction disagreements: {len(prediction_disagreements)}",
        f"Selected-candidate disagreements: {len(candidate_disagreements)}",
    ]

    if prediction_disagreements:
        lines.append("Prediction disagreement details:")
        lines.extend(f"  {item}" for item in prediction_disagreements)
    if candidate_disagreements:
        lines.append("Selected-candidate disagreement details:")
        lines.extend(f"  {item}" for item in candidate_disagreements)

    lines.extend(
        [
            "",
            "CONTOUR DIAGNOSTICS",
            f"Images with no external contours: {len(no_contour_rows)}",
            f"Images with no qualifying contour under V2: {len(no_qualifier_rows)}",
            "Contour-count distribution (contours per image: image count):",
        ]
    )
    if contour_count_distribution:
        lines.extend(
            f"  {count}: {image_count}"
            for count, image_count in sorted(contour_count_distribution.items())
        )
    else:
        lines.append("  No readable images were processed.")

    for label, rows in (
        ("No external contours", no_contour_rows),
        ("No qualifying contour under V2", no_qualifier_rows),
    ):
        lines.append(f"{label} image paths:")
        if rows:
            lines.extend(f"  {row['relative_path']}" for row in rows)
        else:
            lines.append("  None")

    if unreadable_rows:
        lines.append("Unreadable images:")
        lines.extend(
            f"  {row['relative_path']}: {row['error']}"
            for row in unreadable_rows
        )

    if missing_categories:
        lines.append("Missing category folders:")
        lines.extend(f"  {folder}" for folder in missing_categories)

    lines.extend(
        [
            "",
            "THRESHOLD OPTIMIZATION",
        ]
    )
    if optimization_skipped:
        lines.append(
            "Optimization was skipped because baseline reproduction did not "
            "match both the actual validator and the expected confusion matrix."
        )
    else:
        lines.extend(
            [
                f"Combined configurations tested: {len(sweep_results)}",
                (
                    "Ranking: highest recall, then lowest false-positive "
                    "count, then highest F1-score."
                ),
                (
                    "Configurations preserving 100% recall and reducing "
                    f"false positives: {len(qualifying_results)}"
                ),
            ]
        )

        if qualifying_results:
            lines.append(
                "rank | min area | min rectangularity | TP | FP "
                "(partial/non-PCB) | TN | FN | recall | F1"
            )
            for result in qualifying_results[:20]:
                lines.append(
                    f"{result['qualifying_rank']} | "
                    f"{result['min_area_ratio']:.2f} | "
                    f"{result['min_rectangularity']:.2f} | "
                    f"{result['TP']} | {result['FP']} "
                    f"({result['partial_pcb_false_positives']}/"
                    f"{result['non_pcb_false_positives']}) | "
                    f"{result['TN']} | {result['FN']} | "
                    f"{result['recall_percent']:.2f}% | "
                    f"{result['f1_score_percent']:.2f}%"
                )
            if len(qualifying_results) > 20:
                lines.append(
                    "Additional qualifying configurations are listed in "
                    "best_configurations.csv."
                )
        else:
            lines.append(
                "No tested configuration reduces false positives while "
                "preserving 100% recall."
            )
            if sweep_results:
                lines.append("Top ranked configurations:")
                lines.append(
                    "rank | min area | min rectangularity | TP | FP "
                    "(partial/non-PCB) | TN | FN | recall | F1"
                )
                for result in sweep_results[:10]:
                    lines.append(
                        f"{result['overall_rank']} | "
                        f"{result['min_area_ratio']:.2f} | "
                        f"{result['min_rectangularity']:.2f} | "
                        f"{result['TP']} | {result['FP']} "
                        f"({result['partial_pcb_false_positives']}/"
                        f"{result['non_pcb_false_positives']}) | "
                        f"{result['TN']} | {result['FN']} | "
                        f"{result['recall_percent']:.2f}% | "
                        f"{result['f1_score_percent']:.2f}%"
                    )

    lines.extend(
        [
            "",
            "The threshold sweep is an offline experiment on this evaluation "
            "dataset; it does not prove generalization to unseen images.",
            "No optimized thresholds are applied to the validator.",
        ]
    )
    return "\n".join(lines) + "\n"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    validator = PCBPresenceValidator()
    contour_rows = []
    image_infos = []
    unreadable_rows = []
    image_records = []
    missing_categories = []
    prediction_disagreements = []
    candidate_disagreements = []

    for category, expected in CATEGORIES.items():
        paths = image_paths_for_category(category)
        if paths is None:
            missing_folder = str(DATASET_DIR / category)
            missing_categories.append(missing_folder)
            print(f"WARNING: Missing category folder: {missing_folder}")
            continue

        for image_path in paths:
            (
                image_info,
                image_contours,
                unreadable,
                image_record,
                selection_matches,
            ) = analyze_image(image_path, category, expected, validator)
            image_infos.append(image_info)

            if unreadable is not None:
                unreadable_rows.append(unreadable)
                print(f"WARNING: Could not read image: {image_info['relative_path']}")
                continue

            contour_rows.extend(image_contours)
            image_records.append(image_record)

            if not image_record["prediction_agrees"]:
                prediction_disagreements.append(
                    f"{image_record['relative_path']}: "
                    f"actual={image_record['actual_prediction']}, "
                    f"simulated={image_record['simulated_prediction']}"
                )
            elif not selection_matches:
                candidate_disagreements.append(
                    f"{image_record['relative_path']}: selected contour "
                    "measurements differ from validator output"
                )

    actual_baseline = compute_confusion(image_records, "actual_prediction")
    simulated_baseline = compute_confusion(
        image_records,
        "simulated_prediction",
    )
    baseline_verified = (
        expected_confusion_matches(actual_baseline)
        and expected_confusion_matches(simulated_baseline)
        and not prediction_disagreements
        and not candidate_disagreements
    )
    optimization_skipped = not baseline_verified

    all_contours_path = OUTPUT_DIR / "all_contours.csv"
    image_processing_path = OUTPUT_DIR / "image_processing.csv"
    unreadable_path = OUTPUT_DIR / "unreadable_images.csv"
    sweep_path = OUTPUT_DIR / "threshold_sweep_results.csv"
    best_path = OUTPUT_DIR / "best_configurations.csv"
    summary_path = OUTPUT_DIR / "contour_optimization_summary.txt"

    write_csv(all_contours_path, CONTOUR_FIELDS, contour_rows)
    write_csv(image_processing_path, IMAGE_FIELDS, image_infos)
    write_csv(unreadable_path, UNREADABLE_FIELDS, unreadable_rows)

    sweep_results = []
    qualifying_results = []
    if not optimization_skipped:
        sweep_results, qualifying_results = run_threshold_sweep(image_records)

    write_csv(sweep_path, RESULT_FIELDS, sweep_results)
    write_csv(best_path, RESULT_FIELDS, qualifying_results)
    summary_path.write_text(
        create_summary(
            image_infos,
            image_records,
            unreadable_rows,
            missing_categories,
            actual_baseline,
            simulated_baseline,
            prediction_disagreements,
            candidate_disagreements,
            baseline_verified,
            sweep_results,
            qualifying_results,
            optimization_skipped,
        ),
        encoding="utf-8",
    )

    print(f"All contour measurements saved: {all_contours_path}")
    print(f"Image processing details saved: {image_processing_path}")
    print(f"Unreadable-image report saved: {unreadable_path}")
    print(f"Threshold sweep saved: {sweep_path}")
    print(f"Best configurations saved: {best_path}")
    print(f"Summary saved: {summary_path}")
    print(
        f"Images processed: {len(image_records)}; "
        f"contours: {len(contour_rows)}; "
        f"unreadable: {len(unreadable_rows)}"
    )

    if optimization_skipped:
        print(
            "ERROR: Baseline reproduction failed; threshold optimization "
            "was not run. See the summary for discrepancies."
        )
        return 1

    print(
        f"Baseline verified. Configurations tested: {len(sweep_results)}; "
        f"qualifying: {len(qualifying_results)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
