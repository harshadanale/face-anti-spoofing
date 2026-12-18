"""
detection/live_demo.py
OpenCV window demo (no browser needed).

    python -m detection.live_demo                 REAL/SPOOF detection, results saved to the database
    python -m detection.live_demo --detect-only   face detection only (works without a trained model)
    python -m detection.live_demo --no-log        do not write to the database

Press Q or ESC in the video window to quit.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
import uuid
from typing import List, Optional

import cv2

from config import settings
from database.database import DatabaseError, DetectionDatabase
from detection.anti_spoofing import AntiSpoofingDetector, draw_prediction
from detection.camera import CameraError, CameraStream
from detection.face_detection import FaceDetector

logger = logging.getLogger("face_anti_spoofing.live_demo")
WINDOW_NAME = "Face Anti-Spoofing  |  Q = quit"
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _put_status(frame, lines: List[str]) -> None:
    """Draw small status lines in the top-left corner (in place)."""
    for index, text in enumerate(lines):
        cv2.putText(frame, text, (10, 24 + 22 * index), FONT, 0.55, (0, 0, 0), 3)
        cv2.putText(frame, text, (10, 24 + 22 * index), FONT, 0.55, (255, 255, 255), 1)


def run_detect_only(camera: CameraStream) -> None:
    """Show face boxes only. No trained model required."""
    fps, previous = 0.0, time.time()
    with FaceDetector() as detector:
        while True:
            frame = camera.read()
            if frame is None:
                continue
            faces = detector.detect(frame)
            for face in faces:
                detector.draw(frame, face, f"face {face.score:.2f}", (0, 200, 0))

            now = time.time()
            fps = 0.9 * fps + 0.1 / max(now - previous, 1e-6)
            previous = now
            _put_status(frame, [f"Faces: {len(faces)}", f"FPS: {fps:4.1f}"])

            cv2.imshow(WINDOW_NAME, frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break


def run_anti_spoofing(camera: CameraStream, database: Optional[DetectionDatabase]) -> None:
    """Show REAL/SPOOF predictions and optionally log them to SQLite."""
    session_id = uuid.uuid4().hex[:8]
    counts = {"REAL": 0, "SPOOF": 0}
    last_logged, fps, previous = 0.0, 0.0, time.time()

    with AntiSpoofingDetector() as detector:
        while True:
            frame = camera.read()
            if frame is None:
                continue
            prediction = detector.analyze(frame)
            output = draw_prediction(frame, prediction)

            now = time.time()
            if prediction.label is not None and now - last_logged >= settings.DB_LOG_INTERVAL_SEC:
                counts[prediction.label] += 1
                last_logged = now
                if database is not None:
                    database.add_detection(prediction.label, prediction.p_real, prediction.confidence,
                                           source="opencv", session_id=session_id)

            fps = 0.9 * fps + 0.1 / max(now - previous, 1e-6)
            previous = now
            _put_status(output, [f"REAL logged: {counts['REAL']}   SPOOF logged: {counts['SPOOF']}",
                                 f"FPS: {fps:4.1f}"])

            cv2.imshow(WINDOW_NAME, output)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live webcam demo.")
    parser.add_argument("--detect-only", action="store_true", help="Face detection only (no model needed)")
    parser.add_argument("--no-log", action="store_true", help="Do not save detections to the database")
    parser.add_argument("--camera", type=int, default=settings.CAMERA_INDEX)
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    settings.setup_logging()

    try:
        database = None if (args.detect_only or args.no_log) else DetectionDatabase()
        with CameraStream(index=args.camera) as camera:
            logger.info("Camera running. Press Q or ESC in the video window to quit.")
            if args.detect_only:
                run_detect_only(camera)
            else:
                run_anti_spoofing(camera, database)
    except FileNotFoundError as error:      # no trained model yet
        logger.error("%s", error)
        return 1
    except (CameraError, DatabaseError, RuntimeError) as error:
        logger.error("%s", error)
        return 1
    except KeyboardInterrupt:
        logger.info("Stopped by user.")
    finally:
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
