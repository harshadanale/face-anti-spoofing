"""
utils/diagnose_mediapipe.py
Finds out which combination of libraries makes the MediaPipe face detector fail to start.
Every scenario runs in its own fresh Python process. Run from the project root:
    python -m utils.diagnose_mediapipe
"""

import subprocess
import sys

INIT = "import mediapipe as mp; d = mp.solutions.face_detection.FaceDetection(model_selection=1); d.close()"
THREAD = (
    "import torch, threading\n"
    "result = []\n"
    "def work():\n"
    "    try:\n"
    "        import mediapipe as mp\n"
    "        mp.solutions.face_detection.FaceDetection(model_selection=1).close()\n"
    "        result.append('ok')\n"
    "    except Exception as error:\n"
    "        result.append(repr(error))\n"
    "t = threading.Thread(target=work)\n"
    "t.start()\n"
    "t.join()\n"
    "assert result == ['ok'], result\n"
)

SCENARIOS = [
    ("mediapipe alone", INIT),
    ("torch, then mediapipe", "import torch; " + INIT),
    ("pyarrow, then mediapipe", "import pyarrow; " + INIT),
    ("pandas + matplotlib, then mediapipe", "import pandas, matplotlib; " + INIT),
    ("streamlit + pyarrow + pandas + torch, then mediapipe", "import streamlit, pyarrow, pandas, torch; " + INIT),
    ("torch, then mediapipe inside a worker thread", THREAD),
    ("mediapipe first, then torch", INIT + "; import torch"),
]


def main() -> int:
    print(f"Python {sys.version.split()[0]} | {sys.executable}\n")
    failures = 0
    for name, code in SCENARIOS:
        process = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        if process.returncode == 0:
            print(f"[OK]     {name}")
        else:
            failures += 1
            lines = process.stderr.strip().splitlines() or ["(no error text)"]
            print(f"[FAILED] {name}\n           {lines[-1][:160]}")
    print(f"\n{failures} scenario(s) failed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
