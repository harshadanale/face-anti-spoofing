"""
utils/test_face_detection.py
Diagnoses camera + face detector problems. Usage:
    python -m utils.test_face_detection        (uses settings.CAMERA_INDEX)
    python -m utils.test_face_detection 1      (try camera index 1)
"""

import sys
import time

import cv2

from config import settings
from detection.face_detection import FaceDetector


def main() -> int:
    index = int(sys.argv[1]) if len(sys.argv) > 1 else settings.CAMERA_INDEX
    capture = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not capture.isOpened():
        print(f"Camera index {index} could not be opened.")
        return 1

    capture.set(cv2.CAP_PROP_FRAME_WIDTH, settings.FRAME_WIDTH)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, settings.FRAME_HEIGHT)

    success, frame = False, None
    try:
        for _ in range(30):  # let auto-exposure settle before using a frame
            success, frame = capture.read()
            time.sleep(0.03)
    finally:
        capture.release()

    if not success or frame is None:
        print("Camera opened but returned no frame.")
        return 1

    settings.ensure_directories()
    output_path = settings.PLOTS_DIR / "camera_test.jpg"
    encoded, buffer = cv2.imencode(".jpg", frame)
    if encoded:
        buffer.tofile(str(output_path))

    print(f"Camera index {index} | frame {frame.shape[1]}x{frame.shape[0]} | "
          f"mean brightness {frame.mean():.1f} (0 = black, 255 = white)")

    for model_selection in (0, 1):
        for confidence in (0.6, 0.3):
            with FaceDetector(model_selection=model_selection, min_confidence=confidence) as detector:
                result = detector.detect_largest(frame)
            outcome = f"FOUND score={result.score:.2f} box={result.bbox}" if result else "no face"
            print(f"  model_selection={model_selection} min_confidence={confidence}: {outcome}")

    print(f"Saved test frame to: {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
