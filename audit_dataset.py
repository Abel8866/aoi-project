from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "PCB Defect.v2i.yolov8"

SPLITS = ["train", "valid", "test"]
CLASS_NAMES = [
    "Short_circuit",
    "damged",
    "lack_of_part",
    "miss_welding",
    "redundant",
    "slug",
    "spillover"
]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

for split in SPLITS:
    image_dir = DATASET / split / "images"
    label_dir = DATASET / split / "labels"

    print(f"\n========== {split.upper()} ==========")

    if not image_dir.exists() or not label_dir.exists():
        print("Missing image or label directory!")
        continue

    images = [
        p for p in image_dir.iterdir()
        if p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    class_counts = Counter()
    format_counts = Counter()
    invalid_rows = 0
    empty_label_files = 0
    missing_labels = 0

    for image in images:
        label = label_dir / f"{image.stem}.txt"

        if not label.exists():
            missing_labels += 1
            continue

        lines = [
            line.strip()
            for line in label.read_text().splitlines()
            if line.strip()
        ]

        if not lines:
            empty_label_files += 1

        for line in lines:
            parts = line.split()

            try:
                class_id = int(parts[0])
                values = [float(x) for x in parts[1:]]

                if class_id < 0 or class_id >= len(CLASS_NAMES):
                    invalid_rows += 1
                    continue

                if len(values) == 4:
                    format_counts["Detection (5 values)"] += 1
                elif len(values) > 4 and len(values) % 2 == 0:
                    format_counts["Possible segmentation"] += 1
                else:
                    invalid_rows += 1
                    continue

                class_counts[class_id] += 1

            except (ValueError, IndexError):
                invalid_rows += 1

    print("Images:", len(images))
    print("Images without label files:", missing_labels)
    print("Empty label files:", empty_label_files)
    print("Invalid annotation rows:", invalid_rows)

    print("\nAnnotation formats:")
    for name, count in format_counts.items():
        print(f"{name}: {count}")

    print("\nInstances per class:")
    for class_id, name in enumerate(CLASS_NAMES):
        print(f"{name}: {class_counts[class_id]}")

print("\nDataset audit completed.")