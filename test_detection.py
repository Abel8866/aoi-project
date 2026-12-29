import cv2

from src.detection.detector import PCBDetector


def main():

    image_path = "captured_images/pcb_20261229_091553_563190.jpg"

    image = cv2.imread(image_path)

    if image is None:
        print("Unable to load image.")
        return

    detector = PCBDetector(
        model_path="models/best.pt",
        confidence=0.25
    )

    print("\nRunning PCB defect detection...")

    result = detector.detect(image)

    detections = result["detections"]

    print(
        f'\nInference time: '
        f'{result["inference_time_ms"]:.2f} ms'
    )

    print("\nDetection Results:")

    if not detections:

        print("No defects detected.")

    else:

        for detection in detections:

            print(
                f'Defect: {detection["class_name"]} | '
                f'Confidence: {detection["confidence"]:.3f}'
            )

    output = detector.draw_detections(image, detections)

    cv2.imshow("PCB Defect Detection", output)

    cv2.imwrite(
        "captured_images/detection_result.jpg",
        output
    )

    cv2.waitKey(0)

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()