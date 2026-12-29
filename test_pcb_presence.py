import cv2
import numpy as np

from src.validation.pcb_presence_validator import (
    PCBPresenceValidator
)


validator = PCBPresenceValidator()


# ==================================
# TEST 1: SIMULATED BOARD-LIKE OBJECT
# ==================================

background = np.zeros(
    (480, 640, 3),
    dtype=np.uint8
)

# Draw a rectangular object.
cv2.rectangle(
    background,
    (120, 80),
    (520, 400),
    (180, 180, 180),
    -1
)

# Add some simulated component-like details.
cv2.rectangle(
    background,
    (180, 130),
    (250, 190),
    (50, 50, 50),
    -1
)

cv2.circle(
    background,
    (350, 250),
    25,
    (30, 30, 30),
    -1
)


# ==================================
# TEST 2: EMPTY BACKGROUND
# ==================================

empty_image = np.zeros(
    (480, 640, 3),
    dtype=np.uint8
)


# ==================================
# RUN TESTS
# ==================================

test_images = {
    "Simulated Board": background,
    "Empty Background": empty_image
}


print("\n========== PCB PRESENCE TESTS ==========")

for name, image in test_images.items():

    result = validator.validate(image)

    print(f"\nTest: {name}")

    for key, value in result.items():
        print(f"{key}: {value}")


# ==================================
# INVALID INPUT
# ==================================

print("\n========== INVALID INPUT TEST ==========")

print(validator.validate(None))

print("\nPCB presence tests completed.")