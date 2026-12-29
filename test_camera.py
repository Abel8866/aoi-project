import cv2

for camera_index in range(5):
    camera = cv2.VideoCapture(camera_index)

    if camera.isOpened():
        print(f"Camera detected at index: {camera_index}")

        ret, frame = camera.read()

        if ret:
            print("Image captured successfully!")
            print("Image dimensions:", frame.shape)

        camera.release()

    else:
        print(f"No camera detected at index: {camera_index}")