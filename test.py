from ultralytics import YOLO

model = YOLO("models/best.pt")
print("CLASSES:", model.names)

test_file = "test_images/04PCBA-Mouse_bite_2_jpg.rf.50d172d90a6a5b27739d5130f925cc01.jpg"

results = model.predict(
    source=test_file,
    conf=0.001,     # lowest possible threshold, forces every box through
    save=True,
    verbose=True,
)

boxes = results[0].boxes
print(f"Raw box count: {len(boxes)}")

for box in boxes:
    class_id = int(box.cls[0].item())
    confidence = float(box.conf[0].item())
    print(f"  class={model.names[class_id]}  conf={confidence:.4f}")