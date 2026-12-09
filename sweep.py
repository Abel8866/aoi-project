from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
model = YOLO(str(ROOT / "models" / "best.pt"))
EXT = {".jpg", ".jpeg", ".png"}


def max_confs(folder):
    out = []
    for p in sorted(folder.iterdir()):
        if p.suffix.lower() in EXT:
            r = model.predict(str(p), conf=0.05, verbose=False)[0]
            out.append(max([float(b.conf[0]) for b in r.boxes], default=0.0))
    return out


clean = max_confs(ROOT / "clean_images")
test = max_confs(ROOT / "PCB Defect.v2i.yolov8" / "test" / "images")
print("Highest confidence on each clean photo:", [round(c, 2) for c in clean])
print(f"\n{'CONF':>5} {'clean false FAIL':>18} {'defective caught':>18}")
for t in [0.25, 0.35, 0.5, 0.6, 0.7]:
    fa = sum(c >= t for c in clean)
    hit = sum(c >= t for c in test)
    print(f"{t:>5} {fa:>8} of {len(clean):<8} {hit:>8} of {len(test)}")