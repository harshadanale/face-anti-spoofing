"""
models/cnn_model.py
CNN for face anti-spoofing (REAL vs SPOOF) plus checkpoint save/load helpers.

Architecture: 4 convolution blocks (32 -> 64 -> 128 -> 256 channels), each with two
3x3 convolutions + BatchNorm + ReLU and a 2x2 max-pool, followed by global average pooling and a
small classifier head with dropout. About 1.2 million parameters: small enough to train on a CPU
with a few thousand images, and fast enough for real-time webcam inference.

Self-test (builds the model, runs a dummy batch, checks save/load):
    python -m models.cnn_model
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
from torch import nn

from config import settings

logger = logging.getLogger("face_anti_spoofing.model")

BLOCK_WIDTHS = (32, 64, 128, 256)
HIDDEN_UNITS = 128


def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    """Two 3x3 conv layers (each with BatchNorm + ReLU) followed by 2x2 max-pooling."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2),
    )


class FaceAntiSpoofCNN(nn.Module):
    """Binary face anti-spoofing classifier. Output: raw logits of shape (batch, num_classes)."""

    def __init__(
        self,
        num_classes: int = settings.NUM_CLASSES,
        in_channels: int = settings.INPUT_CHANNELS,
        dropout: float = settings.DROPOUT_RATE,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.dropout_rate = dropout

        blocks = []
        previous = in_channels
        for width in BLOCK_WIDTHS:
            blocks.append(_conv_block(previous, width))
            previous = width
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)  # works for any input size >= 16x16
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(previous, HIDDEN_UNITS),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(HIDDEN_UNITS, num_classes),
        )
        self._initialise_weights()

    def _initialise_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4 or x.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected input of shape (batch, {self.in_channels}, H, W), got {tuple(x.shape)}."
            )
        return self.classifier(self.pool(self.features(x)))


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def build_model(device: Optional[str] = None) -> FaceAntiSpoofCNN:
    """Create a new (untrained) model on the given device (default: GPU if available)."""
    device = device or settings.get_device()
    return FaceAntiSpoofCNN().to(device)


def save_checkpoint(
    model: FaceAntiSpoofCNN,
    path: Path = settings.MODEL_PATH,
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save weights plus everything needed to rebuild and use the model later.
    `extra` may hold simple values (epoch, metrics, ...). The file is written atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    try:
        extra_plain = json.loads(json.dumps(extra or {}, default=float))  # keep only plain values
    except (TypeError, ValueError) as error:
        raise ValueError(f"`extra` must contain only numbers, strings, lists and dicts: {error}") from error

    checkpoint = {
        "model_state_dict": {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()},
        "num_classes": int(model.num_classes),
        "in_channels": int(model.in_channels),
        "dropout": float(model.dropout_rate),
        "image_size": int(settings.IMAGE_SIZE),
        "normalize_mean": [float(v) for v in settings.NORMALIZE_MEAN],
        "normalize_std": [float(v) for v in settings.NORMALIZE_STD],
        "class_names": {str(label): name for label, name in settings.CLASS_NAMES.items()},
        "extra": extra_plain,
    }

    temp_path = path.with_name(path.name + ".tmp")
    try:
        torch.save(checkpoint, temp_path)
        os.replace(temp_path, path)  # a crash mid-save can never corrupt an existing model file
    except Exception:
        if temp_path.exists():
            temp_path.unlink()
        raise
    logger.info("Model saved to %s", path)
    return path


def load_model(
    path: Path = settings.MODEL_PATH,
    device: Optional[str] = None,
) -> Tuple[FaceAntiSpoofCNN, Dict[str, Any]]:
    """Load a saved model in evaluation mode. Returns (model, metadata)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found: {path}. Train one first with: python -m training.train")
    device = device or settings.get_device()

    try:
        checkpoint = torch.load(path, map_location=device, weights_only=True)
    except Exception as error:  # noqa: BLE001
        raise RuntimeError(f"Could not read model file {path}: {error}") from error

    required = ("model_state_dict", "num_classes", "in_channels", "dropout")
    missing = [key for key in required if key not in checkpoint]
    if missing:
        raise RuntimeError(f"Model file {path} is missing fields: {missing}")

    model = FaceAntiSpoofCNN(
        num_classes=checkpoint["num_classes"],
        in_channels=checkpoint["in_channels"],
        dropout=checkpoint["dropout"],
    )
    try:
        model.load_state_dict(checkpoint["model_state_dict"])
    except RuntimeError as error:
        raise RuntimeError(f"Model file {path} does not match the current architecture: {error}") from error

    model.to(device)
    model.eval()
    metadata = {key: value for key, value in checkpoint.items() if key != "model_state_dict"}
    return model, metadata


@torch.no_grad()
def predict_real_probability(model: nn.Module, batch: torch.Tensor, device: Optional[str] = None) -> torch.Tensor:
    """Return P(REAL) for every image in the batch as a CPU tensor of shape (N,)."""
    model.eval()
    target_device = device or next(model.parameters()).device
    logits = model(batch.to(target_device))
    return torch.softmax(logits, dim=1)[:, settings.LABEL_REAL].cpu()


def main() -> None:
    """Self-test: architecture, forward pass, probabilities, and save/load round trip."""
    settings.setup_logging()
    device = settings.get_device()
    model = build_model(device)
    size = settings.IMAGE_SIZE

    logger.info("Device: %s | trainable parameters: %s", device, f"{count_parameters(model):,}")

    dummy = torch.randn(4, settings.INPUT_CHANNELS, size, size, device=device)
    model.train()
    logits = model(dummy)
    expected = (4, settings.NUM_CLASSES)
    if tuple(logits.shape) != expected:
        raise RuntimeError(f"Unexpected output shape {tuple(logits.shape)}, expected {expected}")
    logger.info("Forward pass OK: input %s -> output %s", tuple(dummy.shape), tuple(logits.shape))

    probabilities = predict_real_probability(model, dummy)
    if not bool(((probabilities >= 0) & (probabilities <= 1)).all()):
        raise RuntimeError("P(REAL) values are outside [0, 1].")
    logger.info("P(REAL) for 4 random inputs: %s", [round(float(p), 3) for p in probabilities])

    with tempfile.TemporaryDirectory() as folder:  # never touches your real trained_model.pth
        check_path = Path(folder) / "selftest.pth"
        save_checkpoint(model, check_path, {"note": "selftest", "epoch": 0})
        loaded, metadata = load_model(check_path, device)
        model.eval()
        with torch.no_grad():
            same = torch.allclose(model(dummy), loaded(dummy), atol=1e-6)
        if not same:
            raise RuntimeError("Loaded model gives different outputs from the saved model.")
        logger.info("Save/load round trip OK (metadata keys: %s)", sorted(metadata))

    logger.info("Model self-test passed.")


if __name__ == "__main__":
    main()
