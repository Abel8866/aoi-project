import cv2
import numpy as np


class PCBPresenceValidator:

    def __init__(
        self,
        min_area_ratio=0.13,
        max_area_ratio=0.98,
        min_rectangularity=0.20
    ):

        self.min_area_ratio = min_area_ratio
        self.max_area_ratio = max_area_ratio
        self.min_rectangularity = min_rectangularity

    def validate(self, image):

        # Step 1: Validate input

        if image is None:

            return {
                "status": "ERROR",
                "message": "No image received.",
                "candidate_found": False
            }

        if not isinstance(image, np.ndarray):

            return {
                "status": "ERROR",
                "message": "Invalid image format.",
                "candidate_found": False
            }

        if (
            len(image.shape) != 3
            or image.shape[2] != 3
        ):

            return {
                "status": "ERROR",
                "message": "Invalid image dimensions.",
                "candidate_found": False
            }

        height, width = image.shape[:2]

        if height < 100 or width < 100:

            return {
                "status": "ERROR",
                "message": "Image resolution is too low.",
                "candidate_found": False
            }

        # Step 2: Resize image for efficient processing

        scale = min(
            1200 / width,
            1200 / height,
            1.0
        )

        if scale < 1.0:

            processed_image = cv2.resize(
                image,
                None,
                fx=scale,
                fy=scale,
                interpolation=cv2.INTER_AREA
            )

        else:

            processed_image = image.copy()

        # Step 3: Convert to grayscale

        gray = cv2.cvtColor(
            processed_image,
            cv2.COLOR_BGR2GRAY
        )

        # Step 4: Apply Gaussian blur

        blurred = cv2.GaussianBlur(
            gray,
            (5, 5),
            0
        )

        # Step 5: Detect edges

        edges = cv2.Canny(
            blurred,
            50,
            150
        )

        # Step 6: Apply morphological closing

        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (11, 11)
        )

        closed = cv2.morphologyEx(
            edges,
            cv2.MORPH_CLOSE,
            kernel,
            iterations=2
        )

        # Step 7: Find external contours

        contours, _ = cv2.findContours(
            closed,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        image_area = (
            processed_image.shape[0]
            * processed_image.shape[1]
        )

        best_candidate = None
        best_area = 0

        # Step 8: Evaluate candidate regions

        for contour in contours:

            contour_area = cv2.contourArea(contour)

            if contour_area <= 0:
                continue

            area_ratio = contour_area / image_area

            if not (
                self.min_area_ratio
                <= area_ratio
                <= self.max_area_ratio
            ):
                continue

            x, y, w, h = cv2.boundingRect(contour)

            bounding_area = w * h

            if bounding_area == 0:
                continue

            rectangularity = (
                contour_area / bounding_area
            )

            if rectangularity < self.min_rectangularity:
                continue

            if contour_area > best_area:

                best_area = contour_area

                best_candidate = {
                    "x": int(x),
                    "y": int(y),
                    "width": int(w),
                    "height": int(h),
                    "area_ratio": round(
                        area_ratio,
                        4
                    ),
                    "rectangularity": round(
                        rectangularity,
                        4
                    )
                }

        # Step 9: Generate result

        if best_candidate is None:

            return {
                "status": "NO_CANDIDATE",
                "message": "No suitable board-like region found.",
                "candidate_found": False
            }

        return {
            "status": "CANDIDATE_FOUND",
            "message": (
                "A board-like rectangular region was detected. "
                "PCB identity is not confirmed."
            ),
            "candidate_found": True,
            "candidate": best_candidate
        }