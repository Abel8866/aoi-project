import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.validation.pcb_presence_validator import PCBPresenceValidator


# Dataset directories
PCB_DIR = PROJECT_ROOT / "test_images" / "pcb"
NON_PCB_DIR = PROJECT_ROOT / "test_images" / "non_pcb"

SUPPORTED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}


validator = PCBPresenceValidator()


# Evaluation counters
TP = 0
FP = 0
TN = 0
FN = 0


def evaluate_folder(folder, actual_class):

    global TP, FP, TN, FN

    image_paths = [
        path for path in folder.iterdir()
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    ]

    for image_path in image_paths:

        import cv2

        image = cv2.imread(str(image_path))

        if image is None:
            print(f"Could not load: {image_path.name}")
            continue

        result = validator.validate(image)

        predicted_class = result["candidate_found"]

        if actual_class and predicted_class:
            TP += 1
            outcome = "TRUE POSITIVE"

        elif actual_class and not predicted_class:
            FN += 1
            outcome = "FALSE NEGATIVE"

        elif not actual_class and predicted_class:
            FP += 1
            outcome = "FALSE POSITIVE"

        else:
            TN += 1
            outcome = "TRUE NEGATIVE"

        print(
            f"{image_path.name} | "
            f"Predicted: {predicted_class} | "
            f"Result: {outcome}"
        )


print("\n========== PCB IMAGE EVALUATION ==========")

evaluate_folder(PCB_DIR, True)

print("\n========== NON-PCB IMAGE EVALUATION ==========")

evaluate_folder(NON_PCB_DIR, False)


# Calculate metrics
total = TP + FP + TN + FN

accuracy = (TP + TN) / total if total else 0

precision = TP / (TP + FP) if (TP + FP) else 0

recall = TP / (TP + FN) if (TP + FN) else 0

specificity = TN / (TN + FP) if (TN + FP) else 0

f1_score = (
    2 * precision * recall / (precision + recall)
    if (precision + recall)
    else 0
)


print("\n========== CONFUSION MATRIX ==========")

print(f"True Positives:  {TP}")
print(f"False Positives: {FP}")
print(f"True Negatives:  {TN}")
print(f"False Negatives: {FN}")

print("\n========== PERFORMANCE METRICS ==========")

print(f"Total images: {total}")
print(f"Accuracy:     {accuracy * 100:.2f}%")
print(f"Precision:    {precision * 100:.2f}%")
print(f"Recall:       {recall * 100:.2f}%")
print(f"Specificity:  {specificity * 100:.2f}%")
print(f"F1-score:     {f1_score * 100:.2f}%")