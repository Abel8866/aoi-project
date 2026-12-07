import csv
import time
from datetime import datetime
from pathlib import Path

import cv2
from ultralytics import YOLO

MODEL_PATH = "models/best.pt"
IMAGE_DIR = Path("test_images")
OUT_DIR = Path("output")
LOG_FILE = OUT_DIR / "inspection_log.csv"
CONF = 0.5

# Names of classes that count as defects. None = every detection is a defect.
# If your model has a "good"/"ok" class, list only the defect names here.
DEFECT_CLASSES = None


class FakeESP32:
    """Stands in for the real ESP32. Uses the same messages as the UART link."""

    def send(self, msg):
        print(f"[PC -> ESP32] {msg}")
        if msg == "TRIGGER":
            time.sleep(0.3)              # pretend the LEDs are settling
            reply = "LIGHT_READY"
        elif msg == "DONE":
            reply = "LIGHT_OFF"
        else:
            reply = "ERR"
        print(f"[ESP32 -> PC] {reply}")
        return reply


def main():
    OUT_DIR.mkdir(exist_ok=True)
    model = YOLO(MODEL_PATH)
    esp = FakeESP32()

    images = sorted(p for p in IMAGE_DIR.iterdir()
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not images:
        print("No images found in test_images/")
        return

    # Warm-up run so the first board's timing is not inflated
    model(cv2.imread(str(images[0])), verbose=False)

    new_log = not LOG_FILE.exists()
    with open(LOG_FILE, "a", newline="") as f:
        log = csv.writer(f)
        if new_log:
            log.writerow(["timestamp", "board_id", "result", "defect_class",
                          "confidence", "x1", "y1", "x2", "y2",
                          "inference_ms", "total_ms"])

        for i, img_path in enumerate(images, start=1):
            board_id = f"BOARD-{i:03d}"
            print(f"\n--- Inspecting {board_id} ({img_path.name}) ---")
            t0 = time.perf_counter()

            if esp.send("TRIGGER") != "LIGHT_READY":
                print("Lighting not ready, board skipped")
                continue

            frame = cv2.imread(str(img_path))      # pretend camera capture
            result = model(frame, conf=CONF, verbose=False)[0]
            esp.send("DONE")

            defects = []
            for box in result.boxes:
                name = model.names[int(box.cls)]
                if DEFECT_CLASSES is None or name in DEFECT_CLASSES:
                    x1, y1, x2, y2 = [int(v) for v in box.xyxy[0]]
                    defects.append((name, float(box.conf), x1, y1, x2, y2))

            verdict = "FAIL" if defects else "PASS"
            inference_ms = result.speed["inference"]
            total_ms = (time.perf_counter() - t0) * 1000
            stamp = datetime.now().isoformat(timespec="seconds")

            if defects:
                for name, conf, x1, y1, x2, y2 in defects:
                    log.writerow([stamp, board_id, verdict, name, f"{conf:.2f}",
                                  x1, y1, x2, y2,
                                  f"{inference_ms:.1f}", f"{total_ms:.1f}"])
            else:
                log.writerow([stamp, board_id, verdict, "", "", "", "", "", "",
                              f"{inference_ms:.1f}", f"{total_ms:.1f}"])
            f.flush()

            annotated = result.plot()
            colour = (0, 0, 255) if verdict == "FAIL" else (0, 170, 0)
            cv2.putText(annotated, f"{board_id}: {verdict}", (20, 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, colour, 3)
            cv2.imwrite(str(OUT_DIR / f"{board_id}_{verdict}.jpg"), annotated)

            print(f"{verdict} | {len(defects)} defect(s) | "
                  f"inference {inference_ms:.0f} ms | total {total_ms:.0f} ms")

            cv2.imshow("AOI Simulation", annotated)
            if cv2.waitKey(0) & 0xFF == ord("q"):   # any key = next, q = quit
                break

    cv2.destroyAllWindows()
    print(f"\nLog saved to {LOG_FILE}")


if __name__ == "__main__":
    main()