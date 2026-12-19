# Real-Time Face Anti-Spoofing and Liveness Detection

A webcam application that decides whether the face in front of the camera is a **live person (REAL)** or a
**presentation attack (SPOOF)** such as a photo, a printout, a phone/laptop screen or a replayed video.
A CNN trained with PyTorch does the classification; a Streamlit dashboard shows live results, history and
evaluation metrics.

> **Status: educational / portfolio project.** It has not been security-tested and must not be used to protect
> anything of value. See [Limitations](#limitations).

## Features

- Real-time webcam detection with REAL / SPOOF result and confidence score
- MediaPipe face detection, identical face cropping for training and inference
- CNN trained from scratch (PyTorch) with augmentation, class weighting, early stopping and best-model saving
- Subject-independent train / validation / test splits (no person appears in two splits)
- Evaluation: accuracy, precision, recall, F1, confusion matrix, **APCER, BPCER, ACER**, ROC-AUC
- SQLite detection history with statistics and CSV export
- Streamlit dashboard: home, live camera, image test, history, model performance
- Guided data-collection tool for building your own dataset
- Automated test suite (pytest) and clear error messages (camera, model, database)

## Technologies

Python 3.12 · OpenCV · NumPy · MediaPipe · PyTorch (CNN) · scikit-learn · Streamlit · SQLite · Matplotlib · pandas

## Architecture

```
 Webcam / uploaded image
          |
          v
 detection/camera.py ---------> frames (BGR)
          |
          v
 detection/face_detection.py --> largest face box (MediaPipe)
          |
          v
 preprocessing/image_preprocessing.py --> square crop + resize 128x128 + normalise
          |
          v
 models/cnn_model.py ----------> P(REAL)   (4 conv blocks -> global pooling -> classifier)
          |
          v
 detection/anti_spoofing.py ---> smoothed over 5 frames, threshold 0.5 -> REAL / SPOOF + confidence
          |
          +--> database/database.py (SQLite history)
          +--> app.py (Streamlit dashboard)  |  detection/live_demo.py (OpenCV window)
```

```
Face_Anti_Spoofing/
├── app.py                      Streamlit dashboard
├── requirements.txt
├── config/settings.py          all paths and hyperparameters
├── dataset/raw | processed     downloaded data | cropped faces (git-ignored)
├── models/cnn_model.py         architecture, save/load; trained_model.pth after training
├── preprocessing/              cropping, transforms, dataset preparation, PyTorch dataset
├── training/                   train.py, collect_data.py, collect_guided.py
├── detection/                  camera, face detection, anti-spoofing, live demo
├── database/database.py        SQLite layer
├── utils/                      metrics, environment check
├── tests/                      pytest suite
├── outputs/plots | reports     curves, confusion matrix, evaluation_report.json
└── assets/screenshots/         images for this README
```

## Installation (Windows PowerShell, VS Code terminal)

Use Python 3.10, 3.11 or 3.12 (64-bit). Run everything from the project folder.

```powershell
python -m venv venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m utils.check_environment
```

`check_environment` must end with "Environment check passed". Then run the tests:

```powershell
python -m pytest -q
```

## Quick start: from nothing to a working app

1. **Get data** (see [Dataset information](#dataset-information)). To collect your own, run once per person:
   ```powershell
   python -m training.collect_guided --subject alice
   ```
   Put a photo and a short video of that person on a phone first. You need **at least 5 people**
   (3 is the absolute minimum the scripts accept).
2. **Prepare the dataset** (face detection, cropping, subject-independent split):
   ```powershell
   python -m preprocessing.prepare_dataset --source dataset\raw\custom --preset generic --scan-only
   python -m preprocessing.prepare_dataset --source dataset\raw\custom --preset generic --max-per-subject-class 1000 --clean
   python -m preprocessing.dataset
   ```
3. **Train and evaluate**:
   ```powershell
   python -m training.train
   ```
4. **Run the app**:
   ```powershell
   streamlit run app.py
   ```
   If Streamlit asks for an email, press Enter. The dashboard opens in your browser.

## Dataset information

Public datasets (access conditions checked in December 2026; always re-read the official terms yourself):

| Dataset | Notes |
|---|---|
| [CelebA-Spoof](https://github.com/ZhangYuanhan-AI/CelebA-Spoof) | 625,537 images, 10,177 subjects. Google Drive / Baidu download. Non-commercial research use only; no redistribution. Live images are still photos, not webcam captures. Preset: `celeba_spoof`. |
| [SiW](https://cvlab.cse.msu.edu/siw-spoof-in-the-wild-database.html) | Requires a signed license agreement with Michigan State University, submitted with a faculty advisor's details. Preset: `siw`. |
| [OULU-NPU](https://sites.google.com/site/oulunpudatabase) | Print and replay attacks, 55 subjects. Access terms: see the official page. Preset: `oulu_npu`. |
| CASIA-FASD | 50 subjects, 12 videos each. A working official download could not be confirmed; check the CASIA CBSR website. Preset: `casia_fasd`. |

Datasets must not be redistributed or committed to Git. The `.gitignore` already excludes `dataset/raw` and `dataset/processed`.

**Own data (fallback):** `training.collect_guided` records REAL and SPOOF frames per person. Quality rules:
the on-screen identity of a spoof must be that same person; vary lighting and distance; use at least 5 people.

**Privacy:** face images are biometric data. Collect them only with each person's consent, do not publish them,
and delete them when no longer needed.

Folder layouts are inferred automatically; run `--scan-only` first and check that labels and subject counts look right.

## Training and evaluation

`python -m training.train` options: `--epochs`, `--batch-size`, `--lr`, `--patience`, `--output`.
It keeps the epoch with the lowest validation loss, then evaluates on the test split and writes:

- `models/trained_model.pth`: best model
- `outputs/plots/training_curves.png` and `outputs/plots/confusion_matrix_test.png`
- `outputs/reports/evaluation_report.json`: all metrics, settings and reliability warnings

| Metric | Meaning |
|---|---|
| APCER | share of SPOOF samples wrongly accepted as REAL (the dangerous error) |
| BPCER | share of REAL samples wrongly rejected as SPOOF |
| ACER | (APCER + BPCER) / 2 |

The program prints a reliability warning when the validation or test split contains fewer than two people.
Numbers from such runs are a pipeline check, not a performance estimate.

## Running the application

| Page | What it does |
|---|---|
| Home | totals, real vs spoof chart, activity per hour, average confidence, latest detections |
| Live Camera | webcam stream with REAL/SPOOF box, confidence, per-session counts |
| Image Test | classify an uploaded photo (no webcam needed) |
| History | filter, download CSV, clear |
| Model Performance | metrics, confusion matrix and training curves from the last training run |

OpenCV window instead of the browser:

```powershell
python -m detection.live_demo               # anti-spoofing, saves to the database
python -m detection.live_demo --detect-only # face detection only (no model needed)
```

Press Q or ESC to quit. The camera is always released on exit.

## Screenshots

Add your own screenshots to `assets/screenshots/` after running the app, then they will display here:

| Page | File |
|---|---|
| Home dashboard | `assets/screenshots/home.png` |
| Live detection (REAL) | `assets/screenshots/live_real.png` |
| Live detection (SPOOF) | `assets/screenshots/live_spoof.png` |
| Model performance | `assets/screenshots/performance.png` |

```markdown
![Home dashboard](assets/screenshots/home.png)
![Live detection](assets/screenshots/live_real.png)
```

## Troubleshooting

| Problem | Fix |
|---|---|
| `Could not open camera` | Close Teams/Zoom/browser tabs using the camera; check the privacy shutter; try `CAMERA_INDEX = 1` in `config/settings.py` |
| Dark first frames / "no face" | Normal for the first second; the camera class discards warm-up frames |
| `No trained model found` | Run `python -m training.train` first |
| `pyarrow requires NumPy 2.0` | `pip install pyarrow==17.0.0` |
| `DLL load failed while importing _framework_bindings` (MediaPipe) | MediaPipe must load before pandas/pyarrow: `app.py` and `detection/face_detection.py` already do this, so keep those imports first. Also update the Microsoft Visual C++ runtime (`winget install -e --id Microsoft.VCRedist.2015+.x64`). Diagnose with `python -m utils.diagnose_mediapipe` |
| `pip` cannot find a package version | Use Python 3.10-3.12 (64-bit); not 3.13 or newer |
| Poor accuracy | Almost always too little data: collect more people, lighting and attack types |

## Limitations

- Trained on a small dataset, the model learns the specific cameras, rooms and screens it saw, and will fail on
  others. Accuracy on a handful of people says little about real-world performance.
- Only 2D presentation attacks were considered (photo, print, screen, replay). 3D masks, deepfakes,
  injection attacks and adversarial examples are out of scope.
- One face per frame (the largest) is analysed. Lighting and distance extremes degrade results.
- Not security-audited. Do not use it for authentication or access control.

## Future improvements

- Train on a large public dataset (CelebA-Spoof) and fine-tune on webcam data
- Add depth/temporal cues (rPPG blink or pulse signals, multi-frame models) and a lightweight pretrained backbone
- Cross-dataset evaluation (train on one dataset, test on another) to measure generalisation
- Export to ONNX for faster CPU inference; package with Docker
- Multi-face tracking and an alert/webhook for repeated spoof attempts

## License and data ethics

Choose a license for your code (for example MIT) before publishing. Dataset licenses are separate and usually
forbid redistribution and commercial use.
