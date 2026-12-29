import cv2
import numpy as np


class ImageValidator:

    def __init__(
        self,
        min_brightness=40,
        max_brightness=220,
        min_sharpness=50
    ):

        self.min_brightness = min_brightness
        self.max_brightness = max_brightness
        self.min_sharpness = min_sharpness

    def validate_image_quality(self, image):

        if image is None:
            return {
                "valid": False,
                "message": "No image received."
            }

        if not isinstance(image, np.ndarray):
            return {
                "valid": False,
                "message": "Invalid image format."
            }

        if image.size == 0:
            return {
                "valid": False,
                "message": "Image is empty."
            }

        if len(image.shape) != 3 or image.shape[2] != 3:
            return {
                "valid": False,
                "message": "Invalid image dimensions."
            }

        height, width = image.shape[:2]

        if height < 100 or width < 100:
            return {
                "valid": False,
                "message": "Image resolution is too low."
            }

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        brightness = float(np.mean(gray))

        sharpness = float(
            cv2.Laplacian(
                gray,
                cv2.CV_64F
            ).var()
        )

        if brightness < self.min_brightness:

            return {
                "valid": False,
                "message": "Image is too dark.",
                "brightness": round(brightness, 2),
                "sharpness": round(sharpness, 2)
            }

        if brightness > self.max_brightness:

            return {
                "valid": False,
                "message": "Image is overexposed.",
                "brightness": round(brightness, 2),
                "sharpness": round(sharpness, 2)
            }

        if sharpness < self.min_sharpness:

            return {
                "valid": False,
                "message": "Image is too blurry.",
                "brightness": round(brightness, 2),
                "sharpness": round(sharpness, 2)
            }

        return {
            "valid": True,
            "message": "Image quality is acceptable.",
            "brightness": round(brightness, 2),
            "sharpness": round(sharpness, 2)
        }