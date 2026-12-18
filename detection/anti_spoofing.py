"""
detection/anti_spoofing.py
REAL / SPOOF prediction for webcam frames and still images.

Pipeline: find the largest face -> crop it with the SAME code used for training -> CNN ->
average P(REAL) over the last few frames (reduces flicker) -> compare with the threshold.
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Optional, Tuple

import cv2
import numpy as np

from config import settings
from detection.face_detection import FaceDetector
from models.cnn_model import load_model, predict_real_probability
from preprocessing.image_preprocessing import frame_to_model_input

logger = logging.getLogger("face_anti_spoofing.inference")

# The training crops were made with MediaPipe's full-range model, so inference uses it too:
# face boxes (and therefore crops) then match what the CNN was trained on.
INFERENCE_FACE_MODEL = 1

COLOR_REAL = (0, 200, 0)       # BGR
COLOR_SPOOF = (0, 0, 230)
COLOR_NEUTRAL = (0, 200, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX


@dataclass(frozen=True)
class Prediction:
    """Result for one frame. `label` is None when no decision could be made (see `message`)."""
    face_found: bool
    label: Optional[str] = None
    p_real: Optional[float] = None        # smoothed probability that the face is real
    confidence: Optional[float] = None    # probability of the predicted label
    bbox: Optional[Tuple[int, int, int, int]] = None
    message: str = ""


class AntiSpoofingDetector:
    """Loads the trained CNN and classifies the largest face in each frame."""

    def __init__(
        self,
        model_path: Optional[Path] = None,
        device: Optional[str] = None,
        threshold: float = settings.REAL_THRESHOLD,
        smoothing_window: int = settings.SMOOTHING_WINDOW,
        face_detector: Optional[FaceDetector] = None,
    ) -> None:
        if not 0.0 < threshold < 1.0:
            raise ValueError("threshold must be between 0 and 1 (exclusive).")
        if smoothing_window < 1:
            raise ValueError("smoothing_window must be at least 1.")

        self.device = device or settings.get_device()
        self.model, self.metadata = load_model(Path(model_path or settings.MODEL_PATH), self.device)
        self.threshold = threshold
        self._history: Deque[float] = deque(maxlen=smoothing_window)
        self._owns_detector = face_detector is None
        self._face_detector = face_detector or FaceDetector(model_selection=INFERENCE_FACE_MODEL)

    def reset(self) -> None:
        """Forget previous frames (call when the scene changes)."""
        self._history.clear()

    def analyze(self, frame_bgr: np.ndarray, smooth: bool = True) -> Prediction:
        """Classify the largest face in a BGR frame. Use smooth=False for single still images."""
        if frame_bgr is None or frame_bgr.size == 0:
            return Prediction(face_found=False, message="Empty frame")

        detection = self._face_detector.detect_largest(frame_bgr)
        if detection is None:
            self._history.clear()
            return Prediction(face_found=False, message="No face detected")
        if min(detection.width, detection.height) < settings.MIN_FACE_SIZE_PX:
            self._history.clear()
            return Prediction(face_found=True, bbox=detection.bbox, message="Face too small - move closer")

        try:
            tensor, _ = frame_to_model_input(frame_bgr, detection.bbox)
            p_real = float(predict_real_probability(self.model, tensor, self.device)[0])
        except (ValueError, RuntimeError) as error:
            logger.error("Could not classify the face: %s", error)
            return Prediction(face_found=True, bbox=detection.bbox, message="Could not process the face")

        if smooth:
            self._history.append(p_real)
            p_used = float(np.mean(self._history))
        else:
            p_used = p_real

        is_real = p_used >= self.threshold
        label = settings.CLASS_NAMES[settings.LABEL_REAL if is_real else settings.LABEL_SPOOF]
        confidence = p_used if is_real else 1.0 - p_used
        return Prediction(True, label, p_used, confidence, detection.bbox, "OK")

    def close(self) -> None:
        """Release the face detector (only if this object created it)."""
        if self._owns_detector:
            self._face_detector.close()

    def __enter__(self) -> "AntiSpoofingDetector":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


def draw_prediction(frame_bgr: np.ndarray, prediction: Prediction) -> np.ndarray:
    """Return a copy of the frame with a coloured face box and a REAL/SPOOF label."""
    output = frame_bgr.copy()
    if prediction.bbox is None:
        cv2.putText(output, prediction.message or "No face detected", (10, 30), FONT, 0.7, COLOR_NEUTRAL, 2)
        return output

    x1, y1, x2, y2 = prediction.bbox
    if prediction.label is None:
        color, text = COLOR_NEUTRAL, prediction.message
    else:
        color = COLOR_REAL if prediction.label == settings.CLASS_NAMES[settings.LABEL_REAL] else COLOR_SPOOF
        text = f"{prediction.label} {prediction.confidence * 100:.0f}%"

    cv2.rectangle(output, (x1, y1), (x2, y2), color, 3)
    (text_width, text_height), _ = cv2.getTextSize(text, FONT, 0.8, 2)
    top = max(0, y1 - text_height - 14)
    cv2.rectangle(output, (x1, top), (x1 + text_width + 12, top + text_height + 12), color, -1)
    cv2.putText(output, text, (x1 + 6, top + text_height + 3), FONT, 0.8, (255, 255, 255), 2)
    return output


def decode_image_bytes(data: bytes) -> np.ndarray:
    """Decode uploaded image bytes into a BGR array. Raises ValueError for unreadable files."""
    array = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR) if array.size else None
    if image is None:
        raise ValueError("The file could not be read as an image (use JPG, PNG or BMP).")
    return image
