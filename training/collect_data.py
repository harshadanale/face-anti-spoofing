"""
training/collect_data.py
Fallback data collection from your own webcam (use when public datasets are unavailable).

Saves raw frames to: dataset/raw/custom/<subject>/<real|spoof>/<session>_<attack>_<n>.jpg

Rules for a usable dataset:
  * --subject is the IDENTITY SHOWN IN THE FRAME. For a spoof, that is the person in the photo/screen.
  * You need at least 3 different subjects (people) for subject-independent splits.
  * Collect REAL and SPOOF for each subject. Vary lighting, distance and the spoof device.

Examples:
  python -m training.collect_data --subject alice --label real --count 150
  python -m training.collect_data --subject alice --label spoof --attack phone --count 150

Controls (click the video window first):  S = start/pause saving,  Q = quit
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
import time
from datetime import datetime
from typing import List, Optional

import cv2

from config import settings

logger = logging.getLogger("face_anti_spoofing.collect")
WINDOW_NAME = "Data Collection  |  S = start/pause   Q = quit"


def open_camera(index: int) -> cv2.VideoCapture:
    """Open the webcam (DirectShow backend on Windows opens faster and more reliably)."""
    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
    capture = cv2.VideoCapture(index, backend)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Could not open camera index {index}. Close other apps using the camera, "
                           f"or try --camera 1.")
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, settings.FRAME_WIDTH)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, settings.FRAME_HEIGHT)
    return capture


def collect(subject: str, label: str, count: int, attack: str, interval: float, camera_index: int) -> int:
    """Record up to `count` frames. Returns the number of frames saved."""
    safe_subject = re.sub(r"[^A-Za-z0-9_-]+", "-", subject).strip("-")
    safe_attack = re.sub(r"[^A-Za-z0-9_-]+", "-", attack).strip("-") or "none"
    if not safe_subject:
        raise ValueError("Subject name must contain letters or digits.")

    output_dir = settings.RAW_DATA_DIR / "custom" / safe_subject / label
    output_dir.mkdir(parents=True, exist_ok=True)
    session = datetime.now().strftime("%Y%m%d_%H%M%S")

    capture = open_camera(camera_index)
    saved, recording, last_save = 0, False, 0.0
    try:
        while saved < count:
            success, frame = capture.read()
            if not success or frame is None:
                raise RuntimeError("Failed to read a frame from the camera.")

            display = frame.copy()
            state = "RECORDING" if recording else "PAUSED (press S)"
            color = (0, 0, 255) if recording else (0, 200, 255)
            cv2.putText(display, f"{label.upper()} | {safe_subject} | {saved}/{count} | {state}",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
            cv2.imshow(WINDOW_NAME, display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                recording = not recording

            now = time.time()
            if recording and now - last_save >= interval:
                path = output_dir / f"{session}_{safe_attack}_{saved:04d}.jpg"
                encoded, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                if not encoded:
                    raise IOError("Could not encode frame.")
                buffer.tofile(str(path))  # saves the clean frame (without the text overlay)
                saved += 1
                last_save = now
    finally:
        capture.release()            # always release the camera
        cv2.destroyAllWindows()
    return saved


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect real/spoof frames from your webcam.")
    parser.add_argument("--subject", required=True, help="Identity shown in the frame (name or ID)")
    parser.add_argument("--label", required=True, choices=["real", "spoof"])
    parser.add_argument("--attack", default="none", help="Spoof type tag, e.g. print, phone, laptop (spoof only)")
    parser.add_argument("--count", type=int, default=150, help="Number of frames to save")
    parser.add_argument("--interval", type=float, default=0.25, help="Seconds between saved frames")
    parser.add_argument("--camera", type=int, default=settings.CAMERA_INDEX)
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    settings.setup_logging()
    attack = args.attack if args.label == "spoof" else "live"
    try:
        saved = collect(args.subject, args.label, args.count, attack, args.interval, args.camera)
    except (RuntimeError, ValueError, IOError) as error:
        logger.error("%s", error)
        return 1
    logger.info("Saved %d frame(s) for subject '%s' (%s).", saved, args.subject, args.label)
    return 0


if __name__ == "__main__":
    sys.exit(main())
