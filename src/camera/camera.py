import cv2
from datetime import datetime
from pathlib import Path


class Camera:
    def __init__(self, camera_index=0, width=1280, height=720):

        self.camera_index = camera_index
        self.width = width
        self.height = height

        self.cap = None

    def connect(self):

        self.cap = cv2.VideoCapture(self.camera_index)

        if not self.cap.isOpened():
            raise RuntimeError("Unable to connect to camera.")

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

        print("Camera connected successfully.")

    def capture_frame(self):

        if self.cap is None or not self.cap.isOpened():
            raise RuntimeError("Camera is not connected.")

        ret, frame = self.cap.read()

        if not ret:
            raise RuntimeError("Failed to capture image.")

        return frame

    def save_image(self, frame, directory="captured_images"):

        output_dir = Path(directory)
        output_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

        filename = output_dir / f"pcb_{timestamp}.jpg"

        success = cv2.imwrite(str(filename), frame)

        if not success:
            raise RuntimeError("Failed to save image.")

        print(f"Image saved: {filename}")

        return filename

    def release(self):

        if self.cap is not None:
            self.cap.release()
            self.cap = None

        print("Camera disconnected.")