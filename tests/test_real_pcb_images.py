import sys
from pathlib import Path

import cv2

# Add project root to Python module search path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.validation.image_validator import ImageValidator
from src.validation.pcb_presence_validator import PCBPresenceValidator


image_validator = ImageValidator()
pcb_validator = PCBPresenceValidator()

image_paths = [
    PROJECT_ROOT / "test_images" / "CanoScan_5600F_main_PCB_top_view.jpg",
    PROJECT_ROOT / "test_images" / "EPIA-P720-top_view_(3919198440).jpg",
    PROJECT_ROOT / "test_images" / "Pin_side_of_Gateway_Intel_586_133_MHz_PCI_MB_-Part_-MBDSAC010ADWW-_(15828469933).jpg",
    PROJECT_ROOT / "test_images" / "PS2-SCPH39001-PSU.jpg",
    PROJECT_ROOT / "test_images" / "Simple_ATmega325_Development_Board_(8414307586).jpg"
]


for image_path in image_paths:

    print("\n" + "=" * 60)
    print("Testing:", image_path.name)
    print("=" * 60)

    image = cv2.imread(str(image_path))

    if image is None:
        print("ERROR: Could not load image.")
        continue

    print("Image dimensions:", image.shape)

    # Step 1: Image quality validation
    quality_result = image_validator.validate_image_quality(image)

    print("\nIMAGE QUALITY RESULT:")
    print(quality_result)

    # Step 2: PCB presence validation
    pcb_result = pcb_validator.validate(image)

    print("\nPCB PRESENCE RESULT:")
    print(pcb_result)