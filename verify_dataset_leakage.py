
from pathlib import Path
from collections import defaultdict, Counter
import hashlib

ROOT = Path("PCB Defect.v2i.yolov8")
SPLITS = ["train", "valid", "test"]

source_groups = defaultdict(list)
hash_groups = defaultdict(list)

def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()

for split in SPLITS:
    image_dir = ROOT / split / "images"

    for image in image_dir.iterdir():
        if not image.is_file():
            continue

        source_name = image.stem.split(".rf.")[0]

        source_groups[source_name].append((split, image.name))

        file_hash = sha256_file(image)
        hash_groups[file_hash].append((split, image.name))

# Source-name overlap
overlapping_sources = {
    name: files
    for name, files in source_groups.items()
    if len({split for split, _ in files}) > 1
}

print("\n========== SOURCE GROUP SUMMARY ==========")
print("Unique source groups:", len(source_groups))
print("Overlapping source groups:", len(overlapping_sources))

patterns = Counter(
    tuple(sorted({split for split, _ in files}))
    for files in overlapping_sources.values()
)

for pattern, count in sorted(patterns.items()):
    print(f"{' + '.join(pattern)}: {count}")

# Exact duplicate files across splits
exact_duplicates = {
    digest: files
    for digest, files in hash_groups.items()
    if len({split for split, _ in files}) > 1
}

print("\n========== EXACT FILE DUPLICATES ==========")
print("Exact duplicate groups:", len(exact_duplicates))

for digest, files in list(exact_duplicates.items())[:20]:
    print("\nSHA256:", digest[:16])
    for split, filename in files:
        print(f"  {split}: {filename}")

print("\nAudit completed.")
