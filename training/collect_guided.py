"""
training/collect_guided.py
Guided data collection for ONE person in about 5 minutes. Run it once per person:

    python -m training.collect_guided --subject harshu

The program walks through 7 stages (3 REAL, 4 SPOOF). Each stage shows instructions on screen,
counts down, then records automatically. Only frames where a face is detected are saved.

Saves to: dataset/raw/custom/<subject>/<real|spoof>/<session>_s<stage>_<attack>_<n>.jpg
Keys (click the video window first):  SPACE = start stage now,  K = skip stage,  Q = quit
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from config import settings
from detection.face_detection import FaceDetector
from training.collect_data import open_camera

logger = logging.getLogger("face_anti_spoofing.guided")

WINDOW_NAME = "Guided collection  |  SPACE = start   K = skip   Q = quit"
FONT = cv2.FONT_HERSHEY_SIMPLEX
MIN_FACE_PX = 40          # same default as prepare_dataset --min-face
WARMUP_FRAMES = 20        # frames discarded while the camera adjusts exposure


@dataclass(frozen=True)
class Stage:
    """One recording step: what to do, and which class/attack it produces."""
    label: str                      # "real" or "spoof"
    attack: str                     # tag used in the file name
    title: str
    instructions: Tuple[str, ...]   # keep each line under ~50 characters


STAGES: Tuple[Stage, ...] = (
    Stage("real", "live", "REAL 1/3 - normal",
          ("Face the camera with a neutral face.", "Good light on your face, about 50 cm away.")),
    Stage("real", "live", "REAL 2/3 - distance and pose",
          ("Slowly move closer, then farther away.", "Turn your head a little left and right.")),
    Stage("real", "live", "REAL 3/3 - expression and light",
          ("Smile and talk naturally.", "If you can, turn toward a window or lamp.")),
    Stage("spoof", "phonephoto", "SPOOF 1/4 - phone PHOTO",
          ("Show YOUR photo on a phone (full brightness).", "Hold it in front of the webcam.",
           "Hide your real face behind the phone.")),
    Stage("spoof", "phonevideo", "SPOOF 2/4 - phone VIDEO",
          ("Play a video of YOUR face on the phone.", "Hold it in front of the webcam.",
           "Hide your real face behind the phone.")),
    Stage("spoof", "laptop", "SPOOF 3/4 - laptop/tablet/monitor",
          ("Show YOUR photo or video on a bigger screen.", "Face the screen toward the webcam.",
           "Hide your real face. (Press K to skip.)")),
    Stage("spoof", "print", "SPOOF 4/4 - printed photo (optional)",
          ("Hold a printed photo of YOUR face.", "Hide your real face behind it.",
           "No printout? Press K to skip.")),
)


def read_frame(capture: cv2.VideoCapture) -> np.ndarray:
    """Read one frame or raise a clear error."""
    success, frame = capture.read()
    if not success or frame is None:
        raise RuntimeError("Failed to read a frame from the camera.")
    return frame


def draw_overlay(frame: np.ndarray, stage: Stage, status: str,
                 status_color: Tuple[int, int, int], face_ok: bool) -> np.ndarray:
    """Return a mirrored preview with instructions drawn on it (the saved frame is never modified)."""
    display = cv2.flip(frame, 1)  # mirror so moving feels natural
    lines = [stage.title, *stage.instructions]
    banner_height = 14 + 24 * (len(lines) + 1)

    shade = display.copy()
    cv2.rectangle(shade, (0, 0), (display.shape[1], banner_height), (0, 0, 0), -1)
    display = cv2.addWeighted(shade, 0.6, display, 0.4, 0)

    y = 24
    for index, line in enumerate(lines):
        if index == 0:
            cv2.putText(display, line, (10, y), FONT, 0.7, (0, 255, 255), 2)
        else:
            cv2.putText(display, line, (10, y), FONT, 0.55, (255, 255, 255), 1)
        y += 24
    cv2.putText(display, status, (10, y), FONT, 0.6, status_color, 2)

    face_text = "FACE OK" if face_ok else "NO FACE FOUND - adjust"
    face_color = (0, 200, 0) if face_ok else (0, 0, 255)
    cv2.putText(display, face_text, (10, display.shape[0] - 12), FONT, 0.6, face_color, 2)
    return display


def run_stage(capture: cv2.VideoCapture, detector: FaceDetector, subject_dir: Path, session: str,
              stage_number: int, stage: Stage, count: int, interval: float, countdown: float) -> Optional[int]:
    """Run one stage. Returns frames saved, or None if the user pressed Q."""
    out_dir = subject_dir / stage.label
    out_dir.mkdir(parents=True, exist_ok=True)

    stage_start = time.time()
    recording = False
    record_start = 0.0
    last_save = 0.0
    saved = 0
    timeout = max(20.0, count * interval * 4)  # give up if no face is found for too long

    while True:
        frame = read_frame(capture)
        now = time.time()

        detection = detector.detect_largest(frame)
        face_ok = detection is not None and min(detection.width, detection.height) >= MIN_FACE_PX

        if recording:
            status = f"RECORDING  {saved}/{count}"
            status_color = (0, 0, 255)
        else:
            remaining = max(0.0, countdown - (now - stage_start))
            status = f"Get ready... starting in {remaining:0.0f}s  (SPACE = now, K = skip)"
            status_color = (0, 200, 255)

        cv2.imshow(WINDOW_NAME, draw_overlay(frame, stage, status, status_color, face_ok))
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            return None
        if key == ord("k"):
            return saved
        if not recording and (key == ord(" ") or now - stage_start >= countdown):
            recording = True
            record_start = now

        if recording:
            if face_ok and now - last_save >= interval:
                path = out_dir / f"{session}_s{stage_number:02d}_{stage.attack}_{saved:04d}.jpg"
                encoded, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                if not encoded:
                    raise IOError("Could not encode frame.")
                buffer.tofile(str(path))  # clean frame, without the overlay text
                saved += 1
                last_save = now
            if saved >= count or now - record_start > timeout:
                return saved


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Guided webcam data collection for one person.")
    parser.add_argument("--subject", required=True, help="Name of the person (e.g. harshu)")
    parser.add_argument("--stage-count", type=int, default=60, help="Frames to save per stage")
    parser.add_argument("--interval", type=float, default=0.4, help="Seconds between saved frames")
    parser.add_argument("--countdown", type=float, default=8.0, help="Seconds to get ready before each stage")
    parser.add_argument("--camera", type=int, default=settings.CAMERA_INDEX)
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    settings.setup_logging()

    safe_subject = re.sub(r"[^A-Za-z0-9_-]+", "-", args.subject).strip("-").lower()
    if not safe_subject:
        logger.error("Subject name must contain letters or digits.")
        return 1

    subject_dir = settings.RAW_DATA_DIR / "custom" / safe_subject
    session = datetime.now().strftime("%Y%m%d_%H%M%S")
    results: List[Tuple[Stage, int]] = []

    try:
        capture = open_camera(args.camera)
    except RuntimeError as error:
        logger.error("%s", error)
        return 1

    try:
        with FaceDetector(model_selection=1, min_confidence=0.5) as detector:
            for _ in range(WARMUP_FRAMES):
                read_frame(capture)
            for stage_number, stage in enumerate(STAGES, start=1):
                saved = run_stage(capture, detector, subject_dir, session, stage_number, stage,
                                  args.stage_count, args.interval, args.countdown)
                if saved is None:
                    logger.info("Stopped by user.")
                    break
                results.append((stage, saved))
    except (RuntimeError, IOError) as error:
        logger.error("%s", error)
        return 1
    finally:
        capture.release()          # always release the camera
        cv2.destroyAllWindows()

    total = {"real": 0, "spoof": 0}
    for stage, saved in results:
        total[stage.label] += saved
        note = "" if saved >= args.stage_count // 2 else "   <-- low, consider repeating this stage"
        logger.info("%-40s saved %3d / %d%s", stage.title, saved, args.stage_count, note)
    logger.info("Subject '%s': REAL=%d, SPOOF=%d frames in %s", safe_subject, total["real"], total["spoof"], subject_dir)
    if total["real"] == 0 or total["spoof"] == 0:
        logger.warning("Both REAL and SPOOF frames are needed for every person. Run again to complete them.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
