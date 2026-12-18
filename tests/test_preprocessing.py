import numpy as np
import pytest

from config import settings
from preprocessing.image_preprocessing import crop_face, face_bgr_to_tensor, frame_to_model_input, resize_face


def test_crop_stays_inside_frame_even_at_edges():
    frame = np.zeros((480, 640, 3), np.uint8)
    assert crop_face(frame, (0, 0, 50, 50)).size > 0
    assert crop_face(frame, (600, 440, 640, 480)).size > 0


def test_crop_adds_margin():
    frame = np.zeros((480, 640, 3), np.uint8)
    crop = crop_face(frame, (200, 200, 300, 300), margin=0.25)
    assert crop.shape[0] == pytest.approx(150, abs=2)


def test_resize_and_tensor_shape_and_range():
    face = np.random.randint(0, 255, (97, 120, 3), np.uint8)
    assert resize_face(face).shape == (settings.IMAGE_SIZE, settings.IMAGE_SIZE, 3)
    tensor = face_bgr_to_tensor(face)
    assert tuple(tensor.shape) == (1, 3, settings.IMAGE_SIZE, settings.IMAGE_SIZE)
    assert float(tensor.min()) >= -1.0001 and float(tensor.max()) <= 1.0001


def test_empty_face_is_rejected():
    with pytest.raises(ValueError):
        face_bgr_to_tensor(np.zeros((0, 0, 3), np.uint8))


def test_full_inference_preprocessing():
    frame = np.random.randint(0, 255, (480, 640, 3), np.uint8)
    tensor, face = frame_to_model_input(frame, (200, 150, 360, 310))
    assert tuple(tensor.shape) == (1, 3, settings.IMAGE_SIZE, settings.IMAGE_SIZE)
    assert face.shape == (settings.IMAGE_SIZE, settings.IMAGE_SIZE, 3)
