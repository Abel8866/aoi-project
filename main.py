import cv2
import time
from datetime import datetime

from src.camera.camera import Camera
from src.detection.detector import PCBDetector
from src.inspection.inspection_engine import InspectionEngine
from src.database.database import Database


def main():

    print("=" * 50)
    print("PCB AUTOMATED OPTICAL INSPECTION SYSTEM")
    print("=" * 50)

    camera = Camera(
        camera_index=0,
        width=1280,
        height=720
    )

    detector = PCBDetector(
        model_path="models/best.pt",
        confidence=0.25
    )

    inspection_engine = InspectionEngine()

    db = Database()

    try:

        camera.connect()

        print("\nAOI system is ready.")
        print("Press SPACE to inspect a PCB.")
        print("Press Q to quit.")

        while True:

            frame = camera.capture_frame()

            cv2.imshow("PCB AOI - Live Camera", frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):

                break

            elif key == ord(" "):

                print("\nStarting inspection...")

                # Step 1: Run AI detection
                inspection_start_time = datetime.now()
                start_counter = time.perf_counter()

                detection_result = detector.detect(frame)

                end_counter = time.perf_counter()
                inspection_end_time = datetime.now()

                main_inference_time = (end_counter - start_counter) * 1000
                wall_clock_time = (
                    inspection_end_time - inspection_start_time
                ).total_seconds() * 1000

                print("\n========== TIMING DIAGNOSTICS ==========")
                print(f"Start time: {inspection_start_time}")
                print(f"End time: {inspection_end_time}")
                print(f"Detector time: {detection_result['inference_time_ms']:.2f} ms")
                print(f"Main measured time: {main_inference_time:.2f} ms")
                print(f"Wall-clock elapsed time: {wall_clock_time:.2f} ms")

                # Step 2: Process inspection decision
                inspection_result = inspection_engine.inspect(
                    detection_result
                )

                # Step 3: Display inspection report
                print("\n========== INSPECTION REPORT ==========")

                for field, value in inspection_result.items():

                    print(f"{field}: {value}")

                # Step 4: Draw detected defects
                detections = detection_result["detections"]

                output = detector.draw_detections(
                    frame,
                    detections
                )

                # Step 5: Display final decision
                status = inspection_result["status"]

                print("\nFINAL RESULT:", status)

                cv2.imshow(
                    "PCB AOI - Inspection Result",
                    output
                )

                # Save captured inspection image
                timestamp = inspection_result["timestamp"].replace(
                    ":", "-"
                ).replace(".", "-")

                filename = (
                    f"captured_images/inspection_{timestamp}.jpg"
                )

                cv2.imwrite(filename, output)

                db.save_inspection(inspection_result, filename)

                print("Inspection image saved:", filename)

    except Exception as error:

        print("\nSYSTEM ERROR:", error)

    finally:

        camera.release()

        cv2.destroyAllWindows()

        print("\nAOI system stopped.")


if __name__ == "__main__":

    main()