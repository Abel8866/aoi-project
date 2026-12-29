import cv2

from src.camera.camera import Camera


def main():

    camera = Camera(
        camera_index=0,
        width=1280,
        height=720
    )

    try:

        camera.connect()

        while True:

            frame = camera.capture_frame()

            cv2.imshow("PCB AOI - Camera Acquisition", frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("s"):

                camera.save_image(frame)

            elif key == ord("q"):

                break

    except Exception as error:

        print("Error:", error)

    finally:

        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()