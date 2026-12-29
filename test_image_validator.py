import cv2

from src.validation.image_validator import ImageValidator


validator = ImageValidator()

image_path = "captured_images/pcb_20261229_091553_563190.jpg"

image = cv2.imread(image_path)

result = validator.validate_image_quality(image)

print("\n========== IMAGE VALIDATION ==========")

for key, value in result.items():
    print(f"{key}: {value}")