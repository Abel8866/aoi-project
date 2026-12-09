from ultralytics import YOLO

model = YOLO("models/best.pt")

print("Model loaded successfully")
print("Classes:")
for class_id, class_name in model.names.items():
    print(f"{class_id}: {class_name}")
