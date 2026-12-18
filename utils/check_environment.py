"""
utils/check_environment.py
Verifies that all required libraries import correctly and prints their versions.
Run from the project root:  python -m utils.check_environment
"""

import importlib
import sys

from config import settings

# (display name, import name)
REQUIRED_PACKAGES = [
    ("NumPy", "numpy"),
    ("OpenCV", "cv2"),
    ("MediaPipe", "mediapipe"),
    ("PyTorch", "torch"),
    ("TorchVision", "torchvision"),
    ("scikit-learn", "sklearn"),
    ("pandas", "pandas"),
    ("Matplotlib", "matplotlib"),
    ("Streamlit", "streamlit"),
    ("PyArrow", "pyarrow"),
    ("Pillow", "PIL"),
    ("tqdm", "tqdm"),
    ("pytest", "pytest"),
]


def main() -> int:
    """Print package versions and project paths. Returns a non-zero exit code on failure."""
    print(f"Python: {sys.version.split()[0]}")
    failed = []

    for display_name, module_name in REQUIRED_PACKAGES:
        try:
            module = importlib.import_module(module_name)
            version = getattr(module, "__version__", "unknown")
            print(f"[OK]     {display_name:<13} {version}")
        except Exception as error:  # noqa: BLE001 - report any import problem
            failed.append(display_name)
            print(f"[FAILED] {display_name:<13} {error}")

    settings.ensure_directories()
    print(f"\nProject root : {settings.PROJECT_ROOT}")
    print(f"Compute device: {settings.get_device()}")

    if failed:
        print(f"\nMissing or broken packages: {', '.join(failed)}")
        return 1

    print("\nEnvironment check passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
