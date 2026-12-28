
from pathlib import Path
from collections import defaultdict

ROOT = Path("PCB Defect.v2i.yolov8")

splits = ["train", "valid", "test"]
source_groups = defaultdict(set)

for split in splits:
    image_dir = ROOT / split / "images"

    for image in image_dir.iterdir():
        if not image.is_file():
            continue

        # Remove Roboflow's generated suffix.
        source_name = image.stem.split(".rf.")[0]
        source_groups[source_name].add(split)

print("\n========== CROSS-SPLIT OVERLAP ==========")

overlaps = {
    name: locations
    for name, locations in source_groups.items()
    if len(locations) > 1
}

if not overlaps:
    print("No repeated source filenames found across splits.")
else:
    print(f"Repeated source filenames: {len(overlaps)}")

    for name, locations in sorted(overlaps.items()):
        print(f"{name}: {', '.join(sorted(locations))}")

print("\nOverlap check completed.")

