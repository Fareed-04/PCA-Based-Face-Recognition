"""
capture_images.py
─────────────────
Helper script to capture training images directly from your webcam.

Usage:
  python capture_images.py

It will ask for the person's name, then capture 20 photos
automatically, saving them to:
  dataset/<name>/img_001.jpg  …  img_020.jpg
"""

import os
import cv2
import time

DATASET_DIR  = "dataset"
NUM_IMAGES   = 20         # how many images to capture per person
DELAY_SEC    = 0.5        # seconds between captures
IMG_SIZE     = (100, 100)

FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def capture_for_person(person_name: str):
    save_dir = os.path.join(DATASET_DIR, person_name)
    os.makedirs(save_dir, exist_ok=True)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open webcam.")
        return

    print(f"\nCapturing {NUM_IMAGES} images for '{person_name}'.")
    print("Look at the camera.  Capturing will start in 3 seconds …")
    time.sleep(3)

    count = 0
    while count < NUM_IMAGES:
        ret, frame = cap.read()
        if not ret:
            break

        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = FACE_CASCADE.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
        )

        display = frame.copy()
        for (x, y, w, h) in faces:
            cv2.rectangle(display, (x, y), (x+w, y+h), (0, 200, 0), 2)

        status = f"Captured: {count}/{NUM_IMAGES}  |  Q = quit early"
        cv2.putText(display, status, (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 200, 0), 2)
        cv2.imshow("Capturing — press Q to stop early", display)

        if len(faces) > 0:
            x, y, w, h = faces[0]
            face_crop   = gray[y:y+h, x:x+w]
            face_crop   = cv2.resize(face_crop, IMG_SIZE)
            filename    = os.path.join(save_dir, f"img_{count+1:03d}.jpg")
            cv2.imwrite(filename, face_crop)
            count += 1
            print(f"  Saved {filename}")
            time.sleep(DELAY_SEC)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("Stopped early by user.")
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nDone. {count} images saved to '{save_dir}/'")


if __name__ == "__main__":
    print("=" * 45)
    print("  Webcam Image Capture Helper")
    print("=" * 45)

    while True:
        name = input("\nEnter person's name (or 'done' to quit): ").strip()
        if name.lower() == "done" or name == "":
            break
        capture_for_person(name)
