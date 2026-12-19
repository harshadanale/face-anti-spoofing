"""Guards the Windows import-order rule: MediaPipe must load before pandas/pyarrow (see README troubleshooting)."""

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_app_imports_mediapipe_module_before_pandas():
    source = (ROOT / "app.py").read_text(encoding="utf-8")
    preload = re.search(r"^import detection\.face_detection", source, re.MULTILINE)
    pandas = re.search(r"^import pandas", source, re.MULTILINE)
    assert preload and pandas and preload.start() < pandas.start()


def test_face_detection_module_does_not_pull_in_pandas():
    code = ("import sys, detection.face_detection; "
            "assert 'pandas' not in sys.modules and 'pyarrow' not in sys.modules")
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-500:]
