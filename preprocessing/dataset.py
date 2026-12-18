"""
preprocessing/dataset.py
PyTorch Dataset and DataLoader helpers for the processed face dataset.
Run `python -m preprocessing.dataset` to verify the data and save an augmentation preview.
"""

from __future__ import annotations

import logging
import math
import random
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from config import settings
from preprocessing.image_preprocessing import get_eval_transforms, get_train_transforms

logger = logging.getLogger("face_anti_spoofing.dataset")


class FaceAntiSpoofDataset(Dataset):
    """Loads dataset/processed/<split>/<real|spoof>/*.jpg and returns (image tensor, label)."""

    def __init__(
        self,
        split: str,
        transform: Optional[Callable] = None,
        root: Path = settings.PROCESSED_DATA_DIR,
    ) -> None:
        if split not in settings.SPLITS:
            raise ValueError(f"Unknown split '{split}'. Expected one of {settings.SPLITS}.")
        split_dir = Path(root) / split
        if not split_dir.is_dir():
            raise FileNotFoundError(
                f"Split folder not found: {split_dir}. Run 'python -m preprocessing.prepare_dataset' first."
            )

        self.transform = transform
        self.samples: List[Tuple[Path, int]] = []
        for label, folder in settings.CLASS_FOLDERS.items():
            class_dir = split_dir / folder
            if not class_dir.is_dir():
                continue
            for path in sorted(class_dir.iterdir()):
                if path.suffix.lower() in settings.SUPPORTED_IMAGE_EXTENSIONS:
                    self.samples.append((path, label))

        if not self.samples:
            raise ValueError(f"No images found in {split_dir}.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        path, label = self.samples[index]
        try:
            with Image.open(path) as image:
                image = image.convert("RGB")
        except Exception as error:  # noqa: BLE001
            raise RuntimeError(f"Failed to load image {path}: {error}") from error
        if self.transform is not None:
            image = self.transform(image)
        return image, label

    def class_counts(self) -> Dict[int, int]:
        counts = {label: 0 for label in settings.CLASS_NAMES}
        for _, label in self.samples:
            counts[label] += 1
        return counts

    def class_weights(self) -> torch.Tensor:
        """Inverse-frequency weights (index = label) to counter REAL/SPOOF imbalance in the loss."""
        counts = self.class_counts()
        total = sum(counts.values())
        weights = [total / (settings.NUM_CLASSES * max(counts[label], 1)) for label in sorted(counts)]
        return torch.tensor(weights, dtype=torch.float32)


def get_dataloaders(
    batch_size: int = settings.BATCH_SIZE,
    num_workers: int = settings.NUM_WORKERS,
    root: Path = settings.PROCESSED_DATA_DIR,
) -> Dict[str, DataLoader]:
    """Build train/val/test DataLoaders (augmentation on train only)."""
    datasets = {
        "train": FaceAntiSpoofDataset("train", get_train_transforms(), root),
        "val": FaceAntiSpoofDataset("val", get_eval_transforms(), root),
        "test": FaceAntiSpoofDataset("test", get_eval_transforms(), root),
    }
    pin_memory = torch.cuda.is_available()
    loaders: Dict[str, DataLoader] = {}
    for split, dataset in datasets.items():
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=(split == "train" and len(dataset) > batch_size),  # avoids 1-sample BatchNorm batches
        )
    return loaders


def save_sample_grid(dataset: FaceAntiSpoofDataset, output_path: Path, count: int = 16) -> None:
    """Save a grid of (augmented) samples with labels, for visual sanity checking."""
    import matplotlib
    matplotlib.use("Agg")  # headless backend: no window needed
    import matplotlib.pyplot as plt

    count = min(count, len(dataset))
    indices = random.Random(settings.RANDOM_SEED).sample(range(len(dataset)), count)
    columns = 4
    rows = math.ceil(count / columns)

    mean = torch.tensor(settings.NORMALIZE_MEAN).view(3, 1, 1)
    std = torch.tensor(settings.NORMALIZE_STD).view(3, 1, 1)

    figure, axes = plt.subplots(rows, columns, figsize=(2.6 * columns, 2.8 * rows))
    axes = np.array(axes).reshape(-1)
    for axis in axes:
        axis.axis("off")
    for axis, index in zip(axes, indices):
        tensor, label = dataset[index]
        image = (tensor * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
        axis.imshow(image)
        axis.set_title(settings.CLASS_NAMES[label], color="green" if label == settings.LABEL_REAL else "red")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(output_path, dpi=120)
    plt.close(figure)


def main() -> None:
    """Print dataset statistics, load one batch, and save a preview image."""
    settings.setup_logging()
    try:
        loaders = get_dataloaders()
    except (FileNotFoundError, ValueError) as error:
        logger.error("%s", error)
        return

    for split, loader in loaders.items():
        counts = loader.dataset.class_counts()
        logger.info("%-5s | total=%-6d | REAL=%-6d | SPOOF=%-6d",
                    split, len(loader.dataset), counts[settings.LABEL_REAL], counts[settings.LABEL_SPOOF])

    images, labels = next(iter(loaders["train"]))
    logger.info("One training batch: images=%s, labels=%s", tuple(images.shape), tuple(labels.shape))
    logger.info("Class weights (SPOOF, REAL): %s", loaders["train"].dataset.class_weights().tolist())

    preview_path = settings.PLOTS_DIR / "sample_batch.png"
    save_sample_grid(loaders["train"].dataset, preview_path)
    logger.info("Augmentation preview saved to %s", preview_path)


if __name__ == "__main__":
    main()
