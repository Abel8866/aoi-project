import sys
import cv2
import shutil
from pathlib import Path
from datetime import datetime

# ==========================================
# PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PROJECT_ROOT))

from src.validation.pcb_presence_validator import PCBPresenceValidator

DATASET = PROJECT_ROOT / "test_images"

# Each category has an expected PCB-presence label.
# None means the category is excluded from PCB metrics.

CATEGORIES = {
    "complete_pcb": True,
    "partial_pcb": False,
    "non_pcb": False,
    "unusable": None
}

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp"
}

# Create a unique output directory for each evaluation.
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

OUTPUT_DIR = PROJECT_ROOT / "runs" / f"evaluation_v2_{timestamp}"

FALSE_POSITIVE_DIR = OUTPUT_DIR / "false_positive"
FALSE_NEGATIVE_DIR = OUTPUT_DIR / "false_negative"
UNUSABLE_DIR = OUTPUT_DIR / "unusable"

for folder in [
    FALSE_POSITIVE_DIR / "partial_pcb",
    FALSE_POSITIVE_DIR / "non_pcb",
    FALSE_NEGATIVE_DIR,
    UNUSABLE_DIR
]:
    folder.mkdir(parents=True, exist_ok=True)


# ==========================================
# INITIALIZE VALIDATOR
# ==========================================

validator = PCBPresenceValidator()


# ==========================================
# INITIALIZE STATISTICS
# ==========================================

results = {
    category: {
        "correct": 0,
        "incorrect": 0,
        "total": 0
    }
    for category in CATEGORIES
}

TP = 0
FP = 0
TN = 0
FN = 0

report_lines = []

def log(message=""):
    print(message)
    report_lines.append(str(message))


# ==========================================
# EVALUATION
# ==========================================

log("\n========== COMPLETE PCB EVALUATION ==========")

for category, expected in CATEGORIES.items():

    folder = DATASET / category

    if not folder.exists():
        log(f"\nWARNING: Missing folder: {folder}")
        continue

    log(f"\n--- {category.upper()} ---")

    image_paths = sorted(
        p for p in folder.iterdir()
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    for image_path in image_paths:

        image = cv2.imread(str(image_path))

        if image is None:
            log(f"Cannot read: {image_path.name}")
            continue

        result = validator.validate(image)

        predicted = result["candidate_found"]

        results[category]["total"] += 1

        # ==================================
        # HANDLE UNUSABLE IMAGES SEPARATELY
        # ==================================

        if expected is None:

            shutil.copy2(
                image_path,
                UNUSABLE_DIR / image_path.name
            )

            log(
                f"{image_path.name} | "
                f"Predicted: {predicted} | "
                f"EXCLUDED FROM PCB METRICS"
            )

            continue

        # ==================================
        # NORMAL PCB EVALUATION
        # ==================================

        correct = predicted == expected

        if correct:
            results[category]["correct"] += 1
        else:
            results[category]["incorrect"] += 1

        # Update confusion matrix.

        if expected and predicted:
            TP += 1

        elif expected and not predicted:
            FN += 1

            shutil.copy2(
                image_path,
                FALSE_NEGATIVE_DIR / image_path.name
            )

        elif not expected and predicted:
            FP += 1

            destination = (
                FALSE_POSITIVE_DIR / category / image_path.name
            )

            shutil.copy2(image_path, destination)

        else:
            TN += 1

        status = "CORRECT" if correct else "INCORRECT"

        log(
            f"{image_path.name} | "
            f"Predicted: {predicted} | "
            f"{status}"
        )


# ==========================================
# CATEGORY SUMMARY
# ==========================================

log("\n========== CATEGORY SUMMARY ==========")

for category, data in results.items():

    total = data["total"]

    if total == 0:
        continue

    if category == "unusable":

        log(f"\n{category.upper()}")
        log(f"Total: {total}")
        log("Excluded from PCB-presence metrics.")

        continue

    category_accuracy = (
        data["correct"] / total * 100
    )

    log(f"\n{category.upper()}")
    log(f"Total: {total}")
    log(f"Correct: {data['correct']}")
    log(f"Incorrect: {data['incorrect']}")
    log(f"Accuracy: {category_accuracy:.2f}%")


# ==========================================
# PERFORMANCE METRICS
# ==========================================

total = TP + FP + TN + FN

accuracy = (
    (TP + TN) / total * 100
    if total else 0
)

precision = (
    TP / (TP + FP) * 100
    if TP + FP else 0
)

recall = (
    TP / (TP + FN) * 100
    if TP + FN else 0
)

specificity = (
    TN / (TN + FP) * 100
    if TN + FP else 0
)

f1 = (
    2 * precision * recall / (precision + recall)
    if precision + recall else 0
)


# ==========================================
# FINAL REPORT
# ==========================================

log("\n========== CONFUSION MATRIX ==========")

log(f"True Positives:  {TP}")
log(f"False Positives: {FP}")
log(f"True Negatives:  {TN}")
log(f"False Negatives: {FN}")

log("\n========== PERFORMANCE METRICS ==========")

log(f"Evaluated images: {total}")
log(f"Accuracy:         {accuracy:.2f}%")
log(f"Precision:        {precision:.2f}%")
log(f"Recall:           {recall:.2f}%")
log(f"Specificity:      {specificity:.2f}%")
log(f"F1-score:         {f1:.2f}%")

log("\n========== ERROR COLLECTION ==========")

log(f"False positives: {FP}")
log(f"False negatives: {FN}")

log(f"\nResults saved in: {OUTPUT_DIR}")


# ==========================================
# SAVE REPORT
# ==========================================

report_path = OUTPUT_DIR / "evaluation_report.txt"

report_path.write_text(
    "\n".join(report_lines),
    encoding="utf-8"
)

print(f"\nEvaluation report saved: {report_path}")