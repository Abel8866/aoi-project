import cv2
import numpy as np

from src.validation.image_validator import ImageValidator


validator = ImageValidator()


# =====================================
# TEST 1: DARK IMAGE
# =====================================

dark_image = np.full(
    (480, 640, 3),
    20,
    dtype=np.uint8
)


# =====================================
# TEST 2: OVEREXPOSED IMAGE
# =====================================

bright_image = np.full(
    (480, 640, 3),
    245,
    dtype=np.uint8
)


# =====================================
# TEST 3: CLEAR TEXTURED IMAGE
# =====================================

np.random.seed(42)

clear_image = np.random.randint(
    50,
    200,
    (480, 640, 3),
    dtype=np.uint8
)


# =====================================
# TEST 4: BLURRY IMAGE
# =====================================

blurry_image = cv2.GaussianBlur(
    clear_image,
    (31, 31),
    0
)


# =====================================
# RUN TESTS
# =====================================

test_images = {
    "Dark Image": dark_image,
    "Overexposed Image": bright_image,
    "Clear Textured Image": clear_image,
    "Blurry Image": blurry_image
}


print("\n========== IMAGE VALIDATION TESTS ==========")

for name, image in test_images.items():

    result = validator.validate_image_quality(image)

    print(f"\nTest: {name}")
    print(f"Valid: {result['valid']}")
    print(f"Message: {result['message']}")

    if "brightness" in result:
        print(f"Brightness: {result['brightness']}")

    if "sharpness" in result:
        print(f"Sharpness: {result['sharpness']}")


# =====================================
# INVALID INPUT TEST
# =====================================

print("\n========== INVALID INPUT TEST ==========")

result = validator.validate_image_quality(None)

print(result)

print("\nAll validation tests completed.")