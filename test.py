from ultralytics import YOLO

model = YOLO("yolov8n.pt")         # downloads a small pre-trained model
results = model("my_photo.jpg")    # run detection
results[0].show()                  # opens the image with boxes drawn
