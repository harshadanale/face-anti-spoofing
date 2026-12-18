"""
preprocessing/image_preprocessing.py
Face cropping, resizing, tensor conversion and augmentation pipelines.
The SAME crop/resize functions are used for dataset preparation and live inference,
so the model sees identically processed faces in both cases.
"""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from config import settings


def crop_face(
    frame_bgr: np.ndarray,
    bbox: Tuple[int, int, int, int],
    margin: float = settings.FACE_CROP_MARGIN,
) -> np.ndarray:
    """Crop a square-ish region around the face, expanded by `margin` on each side.
    Extra context (hair, borders, screen edges) helps the model spot spoofs."""
    height, width = frame_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    center_x, center_y = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    half_side = max(x2 - x1, y2 - y1) * (1.0 + 2.0 * margin) / 2.0

    left = int(max(0, round(center_x - half_side)))
    top = int(max(0, round(center_y - half_side)))
    right = int(min(width, round(center_x + half_side)))
    bottom = int(min(height, round(center_y + half_side)))

    crop = frame_bgr[top:bottom, left:right]
    if crop.size == 0:
        raise ValueError("Face crop is empty (invalid bounding box).")
    return crop


def resize_face(face_bgr: np.ndarray, size: int = settings.IMAGE_SIZE) -> np.ndarray:
    """Resize a face crop to size x size pixels."""
    interpolation = cv2.INTER_AREA if max(face_bgr.shape[:2]) > size else cv2.INTER_LINEAR
    return cv2.resize(face_bgr, (size, size), interpolation=interpolation)


def get_train_transforms(size: int = settings.IMAGE_SIZE) -> transforms.Compose:
    """Training augmentation. Deliberately mild: heavy blur or compression would destroy
    the fine texture cues (moire patterns, print dots) the model needs."""
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.RandomResizedCrop(size, scale=(0.85, 1.0), ratio=(0.95, 1.05)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize(settings.NORMALIZE_MEAN, settings.NORMALIZE_STD),
    ])


def get_eval_transforms(size: int = settings.IMAGE_SIZE) -> transforms.Compose:
    """Deterministic transforms for validation, testing and inference."""
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(settings.NORMALIZE_MEAN, settings.NORMALIZE_STD),
    ])


def face_bgr_to_tensor(face_bgr: np.ndarray, size: int = settings.IMAGE_SIZE) -> torch.Tensor:
    """Convert a BGR face image to a normalised tensor of shape (1, 3, size, size)."""
    if face_bgr is None or face_bgr.size == 0:
        raise ValueError("Cannot preprocess an empty face image.")
    rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    tensor = get_eval_transforms(size)(Image.fromarray(rgb))
    return tensor.unsqueeze(0)


def frame_to_model_input(
    frame_bgr: np.ndarray,
    bbox: Tuple[int, int, int, int],
) -> Tuple[torch.Tensor, np.ndarray]:
    """Full inference preprocessing: crop -> resize -> tensor.
    Returns (model input tensor, processed face image for display/debugging)."""
    face = resize_face(crop_face(frame_bgr, bbox))
    return face_bgr_to_tensor(face), face
