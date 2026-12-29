import time
import cv2
from ultralytics import YOLO


class PCBDetector:

    def __init__(self, model_path="models/best.pt", confidence=0.25):

        self.model_path = model_path
        self.confidence = confidence

        print("Loading YOLO model...")

        self.model = YOLO(self.model_path)

        self.class_names = self.model.names

        print("YOLO model loaded successfully.")
        print("Available classes:", self.class_names)

    def detect(self, image):
        if image is None:
            raise ValueError("Invalid input image.")

        start_time = time.perf_counter()

        results = self.model.predict(
            source=image,
            conf=self.confidence,
            verbose=False,
            device="cpu"
        )

        inference_time = (
            time.perf_counter() - start_time
        ) * 1000

        detections = []

        for result in results:

            for box in result.boxes:

                class_id = int(box.cls[0])

                confidence = float(box.conf[0])

                coordinates = box.xyxy[0].tolist()

                detection = {
                    "class_id": class_id,
                    "class_name": self.class_names[class_id],
                    "confidence": confidence,
                    "coordinates": coordinates
                }

                detections.append(detection)

        return {
            "detections": detections,
            "inference_time_ms": inference_time
        }

    def draw_detections(self, image, detections):

        output = image.copy()

        for detection in detections:

            x1, y1, x2, y2 = map(
                int,
                detection["coordinates"]
            )

            label = (
                f'{detection["class_name"]}: '
                f'{detection["confidence"]:.2f}'
            )

            cv2.rectangle(
                output,
                (x1, y1),
                (x2, y2),
                (0, 0, 255),
                2
            )

            cv2.putText(
                output,
                label,
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                2
            )

        return output