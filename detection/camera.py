"""
detection/camera.py
Webcam access with warm-up, clear error messages and guaranteed release.

    with CameraStream() as camera:
        frame = camera.read()      # BGR numpy array, or None if one read failed
"""

from __future__ import annotations

import logging
import sys
from typing import Optional

import cv2
import numpy as np

from config import settings

logger = logging.getLogger("face_anti_spoofing.camera")


class CameraError(RuntimeError):
    """Raised when the camera cannot be opened or stops delivering frames."""


class CameraStream:
    """Opens the webcam, discards the first dark frames, and always releases the device."""

    def __init__(
        self,
        index: Optional[int] = None,
        width: int = settings.FRAME_WIDTH,
        height: int = settings.FRAME_HEIGHT,
        warmup_frames: int = 20,
        max_read_failures: int = 30,
    ) -> None:
        self.index = settings.CAMERA_INDEX if index is None else index
        self.width = width
        self.height = height
        self.warmup_frames = warmup_frames
        self.max_read_failures = max_read_failures
        self._capture: Optional[cv2.VideoCapture] = None
        self._failures = 0

    @property
    def is_open(self) -> bool:
        return self._capture is not None and self._capture.isOpened()

    def open(self) -> None:
        """Open the camera. Raises CameraError with a helpful message on failure."""
        if self.is_open:
            return

        backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY  # faster/more reliable on Windows
        capture = cv2.VideoCapture(self.index, backend)
        if not capture.isOpened():
            capture.release()
            raise CameraError(
                f"Could not open camera {self.index}. Close other apps that use the camera "
                f"(Teams, Zoom, browser tabs), check the privacy shutter, or change CAMERA_INDEX "
                f"in config/settings.py."
            )

        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._capture = capture
        self._failures = 0

        # The first frames are often dark while auto-exposure settles: read and discard them.
        got_frame = False
        for _ in range(self.warmup_frames + 1):
            success, frame = capture.read()
            got_frame = bool(success and frame is not None)
        if not got_frame:
            self.release()
            raise CameraError("The camera opened but returned no frames. Try another camera index.")

        logger.info("Camera %d opened.", self.index)

    def read(self) -> Optional[np.ndarray]:
        """Return the next BGR frame, or None if this single read failed.
        Raises CameraError if reads keep failing (camera unplugged or taken by another app)."""
        if not self.is_open:
            raise CameraError("The camera is not open.")

        success, frame = self._capture.read()
        if not success or frame is None:
            self._failures += 1
            if self._failures >= self.max_read_failures:
                raise CameraError("The camera stopped delivering frames.")
            return None

        self._failures = 0
        return frame

    def release(self) -> None:
        """Release the camera. Safe to call more than once."""
        if self._capture is not None:
            try:
                self._capture.release()
            finally:
                self._capture = None
            logger.info("Camera %d released.", self.index)

    def __enter__(self) -> "CameraStream":
        self.open()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.release()

    def __del__(self) -> None:  # last-resort safety net
        try:
            self.release()
        except Exception:  # noqa: BLE001
            pass
