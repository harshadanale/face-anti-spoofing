"""
config/settings.py
Central configuration for the Face Anti-Spoofing project.
Every other module imports its paths, constants and hyperparameters from here.
"""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_DIR = PROJECT_ROOT / "dataset"
RAW_DATA_DIR = DATASET_DIR / "raw"              # downloaded dataset files (never committed)
PROCESSED_DATA_DIR = DATASET_DIR / "processed"  # cropped faces: <split>/<real|spoof>/*.jpg

MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "trained_model.pth"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
PLOTS_DIR = OUTPUTS_DIR / "plots"
REPORTS_DIR = OUTPUTS_DIR / "reports"

LOGS_DIR = PROJECT_ROOT / "logs"
LOG_FILE = LOGS_DIR / "app.log"

DATABASE_DIR = PROJECT_ROOT / "database"
DATABASE_PATH = DATABASE_DIR / "anti_spoofing.db"

ASSETS_DIR = PROJECT_ROOT / "assets"

# --------------------------------------------------------------------------- #
# Classes (REAL = 1, SPOOF = 0). Folder names must match CLASS_FOLDERS.
# --------------------------------------------------------------------------- #
LABEL_SPOOF = 0
LABEL_REAL = 1
CLASS_NAMES = {LABEL_SPOOF: "SPOOF", LABEL_REAL: "REAL"}
CLASS_FOLDERS = {LABEL_SPOOF: "spoof", LABEL_REAL: "real"}
NUM_CLASSES = 2

# --------------------------------------------------------------------------- #
# Dataset preparation
# --------------------------------------------------------------------------- #
SPLITS = ("train", "val", "test")
SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}  # split by SUBJECT, not by image
SUPPORTED_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")
SUPPORTED_VIDEO_EXTENSIONS = (".avi", ".mp4", ".mov", ".mkv")
MAX_FRAMES_PER_VIDEO = 10  # frames sampled from each video-based dataset clip

# --------------------------------------------------------------------------- #
# Image preprocessing
# --------------------------------------------------------------------------- #
IMAGE_SIZE = 128            # square face crop fed to the CNN
INPUT_CHANNELS = 3
NORMALIZE_MEAN = (0.5, 0.5, 0.5)
NORMALIZE_STD = (0.5, 0.5, 0.5)

# --------------------------------------------------------------------------- #
# Training hyperparameters
# --------------------------------------------------------------------------- #
RANDOM_SEED = 42
BATCH_SIZE = 32
NUM_EPOCHS = 25
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
EARLY_STOPPING_PATIENCE = 6
NUM_WORKERS = 0             # 0 is the safest DataLoader setting on Windows
DROPOUT_RATE = 0.4

# --------------------------------------------------------------------------- #
# Face detection (MediaPipe)
# --------------------------------------------------------------------------- #
FACE_MODEL_SELECTION = 0                 # 0 = short range (<2 m, webcam), 1 = full range
MIN_DETECTION_CONFIDENCE = 0.6
FACE_CROP_MARGIN = 0.25                  # extra context around the face box (fraction of box size)
MIN_FACE_SIZE_PX = 80                    # ignore faces smaller than this (too little detail)

# --------------------------------------------------------------------------- #
# Real-time inference
# --------------------------------------------------------------------------- #
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
REAL_THRESHOLD = 0.5                     # P(REAL) >= threshold -> REAL
SMOOTHING_WINDOW = 5                     # frames averaged to reduce prediction flicker
DB_LOG_INTERVAL_SEC = 1.0                # minimum seconds between database writes

# --------------------------------------------------------------------------- #
# User interface
# --------------------------------------------------------------------------- #
APP_TITLE = "Face Anti-Spoofing System"
APP_ICON = ":shield:"
HISTORY_DISPLAY_LIMIT = 100

# --------------------------------------------------------------------------- #
# Helper functions
# --------------------------------------------------------------------------- #
def ensure_directories() -> None:
    """Create every output/data directory the project writes to."""
    for directory in (
        RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, PLOTS_DIR,
        REPORTS_DIR, LOGS_DIR, DATABASE_DIR, ASSETS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def get_device() -> str:
    """Return 'cuda' if a GPU is available, otherwise 'cpu' (PyTorch imported lazily)."""
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure console + rotating file logging once and return the root project logger."""
    ensure_directories()
    logger = logging.getLogger("face_anti_spoofing")
    if logger.handlers:  # already configured (Streamlit reruns the script often)
        return logger

    logger.setLevel(level)
    formatter = logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    file_handler = RotatingFileHandler(LOG_FILE, maxBytes=1_000_000, backupCount=3, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    logger.propagate = False
    return logger
