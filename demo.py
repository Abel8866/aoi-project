import csv
import time
from datetime import datetime
from pathlib import Path

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "best.pt"
DATASET = ROOT / "PCB Defect.v2i.yolov8"
IMG_DIR = DATASET / "test" / "images"
LBL_DIR = DATASET / "test" / "labels"
CLEAN_DIR = ROOT / "clean_images"
OUT = ROOT / "results_demo"
CONF = 0.25
PER_CLASS = 2     # demo boards chosen per defect class


def label_classes(img):
    """Class ids and total box count from the dataset's own label file."""
    f = LBL_DIR / (img.stem + ".txt")
    if not f.exists():
        return [], 0
    ids = [int(l.split()[0]) for l in f.read_text().splitlines() if l.strip()]
    return ids, len(ids)


def pick_demo_images():
    """Up to PER_CLASS test images for every class present, then clean photos."""
    chosen, per_class = [], {}
    for img in sorted(IMG_DIR.glob("*.jpg")):
        ids, _ = label_classes(img)
        for c in set(ids):
            if per_class.get(c, 0) < PER_CLASS and img not in chosen:
                chosen.append(img)
                per_class[c] = per_class.get(c, 0) + 1
    clean = []
    if CLEAN_DIR.exists():
        clean = sorted(p for p in CLEAN_DIR.iterdir()
                       if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    return chosen, clean


def controller(msg):
    """Simulated ESP32. Same messages as the real UART link will use."""
    print(f"  [PC -> ESP32] {msg}")
    time.sleep(0.3)
    reply = {"TRIGGER": "LIGHT_READY", "DONE": "LIGHT_OFF"}.get(msg, "ERR")
    print(f"  [ESP32 -> PC] {reply}")
    return reply


def main():
    OUT.mkdir(exist_ok=True)
    model = YOLO(str(MODEL_PATH))
    labelled, clean = pick_demo_images()
    boards = [(p, True) for p in labelled] + [(p, False) for p in clean]
    model.predict(str(boards[0][0]), verbose=False)   # warm-up

    rows, n_pass, n_fail, agree = [], 0, 0, 0
    inf_times, total_times = [], []

    for i, (img, has_labels) in enumerate(boards, start=1):
        board_id = f"PCB-{i:03d}"
        print(f"\n--- {board_id}: {img.name[:40]} ---")
        t0 = time.perf_counter()

        if controller("TRIGGER") != "LIGHT_READY":
            print("  Lighting not ready, board skipped")
            continue
        frame = cv2.imread(str(img))
        print("  [CAMERA] Image captured")
        print("  [AI] Inference running")
        res = model.predict(frame, conf=CONF, verbose=False)[0]
        controller("DONE")

        names = [model.names[int(b.cls[0])] for b in res.boxes]
        confs = [float(b.conf[0]) for b in res.boxes]
        verdict = "FAIL" if names else "PASS"
        total_ms = (time.perf_counter() - t0) * 1000
        inf_ms = res.speed["inference"]
        inf_times.append(inf_ms)
        total_times.append(total_ms)

        # Ground truth: labelled test images are defective; clean photos are good.
        expected = "FAIL" if has_labels else "PASS"
        agree += verdict == expected
        n_pass += verdict == "PASS"
        n_fail += verdict == "FAIL"
        real_n = label_classes(img)[1] if has_labels else 0

        print(f"  [RESULT] {verdict}  predicted={len(names)}  real={real_n}  "
              f"inference={inf_ms:.0f} ms  total={total_ms:.0f} ms")

        shown = res.plot()
        colour = (0, 0, 255) if verdict == "FAIL" else (0, 170, 0)
        cv2.putText(shown, f"{board_id}: {verdict}", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.3, colour, 3)
        cv2.imwrite(str(OUT / f"{board_id}_{verdict}.jpg"), shown)
        rows.append([datetime.now().isoformat(timespec="seconds"), board_id,
                     img.name, verdict, expected, len(names), real_n,
                     "; ".join(sorted(set(names))),
                     f"{max(confs, default=0):.3f}",
                     f"{inf_ms:.1f}", f"{total_ms:.1f}"])

        h, w = shown.shape[:2]
        if w > 1100:
            shown = cv2.resize(shown, (1100, int(h * 1100 / w)))
        cv2.imshow("AOI Simulation (any key = next, q = quit)", shown)
        if cv2.waitKey(0) & 0xFF == ord("q"):
            break

    cv2.destroyAllWindows()

    with open(OUT / "demo_log.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["timestamp", "board_id", "image", "verdict", "expected",
                    "predicted_defects", "real_defects", "classes",
                    "max_confidence", "inference_ms", "total_ms"])
        w.writerows(rows)

    n = len(rows)
    print("\n========== SUMMARY ==========")
    print(f"Boards inspected : {n}")
    print(f"PASS / FAIL      : {n_pass} / {n_fail}")
    print(f"Verdict correct  : {agree} of {n}")
    if n:
        print(f"Avg inference    : {sum(inf_times)/n:.0f} ms")
        print(f"Avg total/board  : {sum(total_times)/n:.0f} ms (includes 0.6 s simulated lighting)")
    print(f"Log and images   : {OUT}")


if __name__ == "__main__":
    main()