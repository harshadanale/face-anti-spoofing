"""
detection/face_detection.py
MediaPipe-based face detector used for dataset preparation and real-time inference.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple

# IMPORTANT (Windows): MediaPipe must be loaded BEFORE pandas/pyarrow. If pyarrow is loaded first, MediaPipe fails
# with "DLL load failed while importing _framework_bindings". Importing it here, at module import time, keeps the
# order safe as long as this module is imported before pandas (app.py does that first).
try:
    import mediapipe as mp
    _MEDIAPIPE_ERROR: Optional[BaseException] = None
except Exception as _error:  # noqa: BLE001 - reported when a detector is created
    mp = None
    _MEDIAPIPE_ERROR = _error

import cv2
import numpy as np

from config import settings

logger = logging.getLogger("face_anti_spoofing.detection")


@dataclass(frozen=True)
class FaceDetection:
    """A detected face: pixel box (x1, y1, x2, y2) clipped to the frame, plus confidence."""
    bbox: Tuple[int, int, int, int]
    score: float

    @property
    def width(self) -> int:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> int:
        return self.bbox[3] - self.bbox[1]

    @property
    def area(self) -> int:
        return self.width * self.height


class FaceDetector:
    """Thin wrapper around MediaPipe Face Detection."""

    def __init__(
        self,
        model_selection: int = settings.FACE_MODEL_SELECTION,
        min_confidence: float = settings.MIN_DETECTION_CONFIDENCE,
    ) -> None:
        if mp is None:
            hint = ""
            if "DLL" in str(_MEDIAPIPE_ERROR):
                hint = (" (a DLL error usually means pandas/pyarrow were loaded before MediaPipe, or the "
                        "Microsoft Visual C++ runtime is outdated: see the README troubleshooting table)")
            raise RuntimeError(f"Could not load MediaPipe: {_MEDIAPIPE_ERROR}{hint}") from _MEDIAPIPE_ERROR
        try:
            self._detector = mp.solutions.face_detection.FaceDetection(
                model_selection=model_selection,
                min_detection_confidence=min_confidence,
            )
        except Exception as error:  # noqa: BLE001
            raise RuntimeError(f"Could not initialise the MediaPipe face detector: {error}") from error

    def detect(self, frame_bgr: np.ndarray) -> List[FaceDetection]:
        """Return all faces in a BGR frame, largest first. Returns [] if none are found."""
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        height, width = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = self._detector.process(rgb)

        detections: List[FaceDetection] = []
        if not results.detections:
            return detections

        for item in results.detections:
            box = item.location_data.relative_bounding_box
            x1 = max(0, int(box.xmin * width))
            y1 = max(0, int(box.ymin * height))
            x2 = min(width, int((box.xmin + box.width) * width))
            y2 = min(height, int((box.ymin + box.height) * height))
            if x2 - x1 <= 0 or y2 - y1 <= 0:
                continue
            detections.append(FaceDetection((x1, y1, x2, y2), float(item.score[0])))

        detections.sort(key=lambda detection: detection.area, reverse=True)
        return detections

    def detect_largest(self, frame_bgr: np.ndarray) -> Optional[FaceDetection]:
        """Return the largest face in the frame, or None."""
        detections = self.detect(frame_bgr)
        return detections[0] if detections else None

    @staticmethod
    def draw(frame_bgr: np.ndarray, detection: FaceDetection, label: str, color: Tuple[int, int, int]) -> None:
        """Draw a labelled box on the frame in place."""
        x1, y1, x2, y2 = detection.bbox
        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame_bgr, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    def close(self) -> None:
        """Release MediaPipe resources."""
        try:
            self._detector.close()
        except Exception:  # noqa: BLE001
            logger.debug("Face detector was already closed.")

    def __enter__(self) -> "FaceDetector":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
