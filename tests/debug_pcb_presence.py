import sys
from pathlib import Path
import cv2

# Add project root to Python import path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.validation.pcb_presence_validator import PCBPresenceValidator


PCB_FOLDER = PROJECT_ROOT / "test_images" / "pcb"
OUTPUT_FOLDER = PROJECT_ROOT / "runs" / "false_negatives"

OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

validator = PCBPresenceValidator()

false_negative_count = 0

for image_path in PCB_FOLDER.iterdir():

    if image_path.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
        continue

    image = cv2.imread(str(image_path))

    if image is None:
        continue

    result = validator.validate(image)

    if not result["candidate_found"]:

        false_negative_count += 1

        output_path = OUTPUT_FOLDER / image_path.name

        cv2.imwrite(str(output_path), image)

        print(
            f"FALSE NEGATIVE: {image_path.name} | "
            f"{result.get('message', 'No message')}"
        )

print("\n========== SUMMARY ==========")
print("False negatives:", false_negative_count)
print("Saved to:", OUTPUT_FOLDER)