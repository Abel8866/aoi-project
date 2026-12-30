import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import cv2

from src.validation.pcb_presence_validator import PCBPresenceValidator


DATASET = PROJECT_ROOT / "test_images"

CATEGORIES = {
    "complete_pcb": True,
    "partial_pcb": False,
    "non_pcb": False,
    "unusable": False
}

validator = PCBPresenceValidator()

results = {
    category: {
        "correct": 0,
        "incorrect": 0,
        "total": 0
    }
    for category in CATEGORIES
}

TP = FP = TN = FN = 0

print("\n========== COMPLETE PCB EVALUATION ==========")

for category, expected in CATEGORIES.items():

    folder = DATASET / category

    if not folder.exists():
        print(f"\nWARNING: Missing folder: {folder}")
        continue

    print(f"\n--- {category.upper()} ---")

    for image_path in folder.iterdir():

        if image_path.suffix.lower() not in [
            ".jpg", ".jpeg", ".png", ".bmp"
        ]:
            continue

        image = cv2.imread(str(image_path))

        if image is None:
            print(f"Cannot read: {image_path.name}")
            continue

        result = validator.validate(image)

        predicted = result["candidate_found"]

        correct = predicted == expected

        results[category]["total"] += 1

        if correct:
            results[category]["correct"] += 1
        else:
            results[category]["incorrect"] += 1

        if expected and predicted:
            TP += 1
        elif expected and not predicted:
            FN += 1
        elif not expected and predicted:
            FP += 1
        else:
            TN += 1

        status = "CORRECT" if correct else "INCORRECT"

        print(
            f"{image_path.name} | "
            f"Predicted: {predicted} | "
            f"{status}"
        )


print("\n========== CATEGORY SUMMARY ==========")

for category, data in results.items():

    total = data["total"]

    if total == 0:
        continue

    accuracy = data["correct"] / total * 100

    print(f"\n{category.upper()}")
    print(f"Total: {total}")
    print(f"Correct: {data['correct']}")
    print(f"Incorrect: {data['incorrect']}")
    print(f"Accuracy: {accuracy:.2f}%")


total = TP + FP + TN + FN

accuracy = (TP + TN) / total * 100 if total else 0
precision = TP / (TP + FP) * 100 if TP + FP else 0
recall = TP / (TP + FN) * 100 if TP + FN else 0
specificity = TN / (TN + FP) * 100 if TN + FP else 0

f1 = (
    2 * precision * recall / (precision + recall)
    if precision + recall else 0
)

print("\n========== CONFUSION MATRIX ==========")
print("True Positives:", TP)
print("False Positives:", FP)
print("True Negatives:", TN)
print("False Negatives:", FN)

print("\n========== PERFORMANCE METRICS ==========")
print(f"Total images: {total}")
print(f"Accuracy:     {accuracy:.2f}%")
print(f"Precision:    {precision:.2f}%")
print(f"Recall:       {recall:.2f}%")
print(f"Specificity:  {specificity:.2f}%")
print(f"F1-score:     {f1:.2f}%")