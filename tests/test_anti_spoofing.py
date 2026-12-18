"""Inference logic is tested with a fake face detector and controlled model outputs (no webcam needed)."""

import numpy as np
import pytest
import torch

from detection import anti_spoofing
from detection.anti_spoofing import AntiSpoofingDetector, Prediction, decode_image_bytes, draw_prediction
from detection.face_detection import FaceDetection
from models.cnn_model import build_model, save_checkpoint


class FakeFaceDetector:
    def __init__(self, box=(60, 60, 220, 220)):
        self.box = box
        self.closed = False

    def detect_largest(self, frame):
        return None if self.box is None else FaceDetection(self.box, 0.9)

    def close(self):
        self.closed = True


@pytest.fixture
def frame():
    return np.random.randint(0, 255, (300, 300, 3), np.uint8)


@pytest.fixture
def model_path(tmp_path):
    return save_checkpoint(build_model("cpu"), tmp_path / "model.pth")


def make_detector(model_path, probabilities, monkeypatch, **kwargs):
    values = iter(probabilities)
    monkeypatch.setattr(anti_spoofing, "predict_real_probability",
                        lambda model, tensor, device=None: torch.tensor([next(values)]))
    return AntiSpoofingDetector(model_path=model_path, device="cpu", face_detector=FakeFaceDetector(), **kwargs)


def test_real_and_spoof_labels_and_confidence(model_path, frame, monkeypatch):
    detector = make_detector(model_path, [0.9, 0.2], monkeypatch, smoothing_window=1)
    real = detector.analyze(frame)
    assert real.label == "REAL" and real.confidence == pytest.approx(0.9)
    spoof = detector.analyze(frame)
    assert spoof.label == "SPOOF" and spoof.confidence == pytest.approx(0.8)


def test_smoothing_averages_recent_frames(model_path, frame, monkeypatch):
    detector = make_detector(model_path, [1.0, 0.0, 0.5], monkeypatch, smoothing_window=3)
    detector.analyze(frame)
    detector.analyze(frame)
    third = detector.analyze(frame)
    assert third.p_real == pytest.approx(0.5)


def test_no_face_and_small_face_give_no_decision(model_path, frame, monkeypatch):
    detector = make_detector(model_path, [0.9] * 5, monkeypatch)
    detector._face_detector.box = None
    result = detector.analyze(frame)
    assert not result.face_found and result.label is None
    detector._face_detector.box = (10, 10, 40, 40)
    small = detector.analyze(frame)
    assert small.face_found and small.label is None and "small" in small.message.lower()


def test_losing_the_face_resets_smoothing(model_path, frame, monkeypatch):
    detector = make_detector(model_path, [1.0, 0.0], monkeypatch, smoothing_window=5)
    detector.analyze(frame)
    detector._face_detector.box = None
    detector.analyze(frame)
    detector._face_detector.box = (60, 60, 220, 220)
    assert detector.analyze(frame).p_real == pytest.approx(0.0)


def test_threshold_is_respected(model_path, frame, monkeypatch):
    detector = make_detector(model_path, [0.6], monkeypatch, threshold=0.8, smoothing_window=1)
    assert detector.analyze(frame).label == "SPOOF"


def test_invalid_settings_and_missing_model(tmp_path, model_path):
    with pytest.raises(ValueError):
        AntiSpoofingDetector(model_path=model_path, device="cpu", threshold=1.5, face_detector=FakeFaceDetector())
    with pytest.raises(FileNotFoundError):
        AntiSpoofingDetector(model_path=tmp_path / "missing.pth", device="cpu", face_detector=FakeFaceDetector())


def test_close_only_closes_detectors_it_owns(model_path):
    fake = FakeFaceDetector()
    detector = AntiSpoofingDetector(model_path=model_path, device="cpu", face_detector=fake)
    detector.close()
    assert fake.closed is False


def test_draw_prediction_does_not_modify_input(frame):
    original = frame.copy()
    for prediction in (Prediction(False, message="No face detected"),
                       Prediction(True, bbox=(10, 10, 100, 100), message="Face too small - move closer"),
                       Prediction(True, "REAL", 0.9, 0.9, (60, 60, 220, 220), "OK"),
                       Prediction(True, "SPOOF", 0.1, 0.9, (60, 60, 220, 220), "OK")):
        output = draw_prediction(frame, prediction)
        assert output.shape == frame.shape
    assert np.array_equal(frame, original)


def test_decode_image_bytes():
    import cv2
    ok, buffer = cv2.imencode(".png", np.zeros((20, 20, 3), np.uint8))
    assert decode_image_bytes(buffer.tobytes()).shape == (20, 20, 3)
    for bad in (b"", b"not an image"):
        with pytest.raises(ValueError):
            decode_image_bytes(bad)
