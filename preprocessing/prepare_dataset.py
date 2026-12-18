"""
preprocessing/prepare_dataset.py
Converts a raw anti-spoofing dataset (images or videos) into cropped face images:
    dataset/processed/<train|val|test>/<real|spoof>/*.jpg

Key properties:
  * Splits are made by SUBJECT, so no person appears in more than one split (no data leakage).
  * Faces are detected with MediaPipe and cropped with the same functions used at inference time.
  * Use --scan-only first to confirm labels/subjects are inferred correctly for your folder layout.

Examples (PowerShell, from the project root):
  python -m preprocessing.prepare_dataset --source dataset\\raw\\CelebA_Spoof --preset celeba_spoof --scan-only
  python -m preprocessing.prepare_dataset --source dataset\\raw\\CelebA_Spoof --preset celeba_spoof --clean
  python -m preprocessing.prepare_dataset --source dataset\\raw\\custom --preset generic --clean
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
import shutil
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm

from config import settings
from detection.face_detection import FaceDetector
from preprocessing.image_preprocessing import crop_face, resize_face

logger = logging.getLogger("face_anti_spoofing.prepare")

SPLIT_TOKENS = {"train", "test", "val", "valid", "validation", "dev"}
REAL_TOKENS = {"real", "live", "genuine", "bonafide"}
SPOOF_TOKENS = {"spoof", "fake", "attack", "attacks"}
CASIA_REAL_VIDEOS = {"1", "2", "hr_1"}
CASIA_SPOOF_VIDEOS = {"3", "4", "5", "6", "7", "8", "hr_2", "hr_3", "hr_4"}

# A parser maps a path (relative to --source) to (label, subject). None means "skip this file".
ParseResult = Tuple[Optional[int], Optional[str]]
Parser = Callable[[Path], ParseResult]


@dataclass(frozen=True)
class Sample:
    """One source file (image or video) with its label and split group."""
    path: Path
    label: int
    subject: str
    group: str          # what the train/val/test split is made on (subject, or folder in few-subject mode)
    is_video: bool


# --------------------------------------------------------------------------- #
# Label / subject parsers
# --------------------------------------------------------------------------- #
def _tokens(name: str) -> set:
    """Split a folder name such as 'Live_Faces' into lowercase letter tokens {'live', 'faces'}."""
    return {token for token in re.split(r"[^a-z]+", name.lower()) if token}


def _label_from_dirs(rel: Path) -> Optional[int]:
    """Infer REAL/SPOOF from folder names; None if missing or contradictory."""
    tokens: set = set()
    for part in rel.parent.parts:
        tokens |= _tokens(part)
    is_real, is_spoof = bool(tokens & REAL_TOKENS), bool(tokens & SPOOF_TOKENS)
    if is_real == is_spoof:
        return None
    return settings.LABEL_REAL if is_real else settings.LABEL_SPOOF


def _first_numeric_dir(rel: Path) -> Optional[str]:
    for part in rel.parent.parts:
        if part.isdigit():
            return part
    return None


def parse_numeric_subject_layout(rel: Path) -> ParseResult:
    """CelebA-Spoof / SiW style: .../<subject id>/live|spoof/file or .../live|spoof/<subject id>/file."""
    return _label_from_dirs(rel), _first_numeric_dir(rel)


def parse_casia_fasd(rel: Path) -> ParseResult:
    """CASIA-FASD: <train|test>_release/<subject>/<video>.avi. Videos 1, 2, HR_1 are genuine."""
    stem = rel.stem.lower()
    if stem in CASIA_REAL_VIDEOS:
        label = settings.LABEL_REAL
    elif stem in CASIA_SPOOF_VIDEOS:
        label = settings.LABEL_SPOOF
    else:
        return None, None
    numeric = _first_numeric_dir(rel)
    if numeric is None:
        return None, None
    top = rel.parts[0] if len(rel.parts) > 2 else "root"
    return label, f"{top}_{numeric}"  # train and test folders reuse subject numbers


def parse_oulu_npu(rel: Path) -> ParseResult:
    """OULU-NPU: Phone_Session_User_File.avi. File 1 = real, 2-5 = print/replay attacks."""
    fields = rel.stem.split("_")
    if len(fields) != 4 or not all(field.isdigit() for field in fields):
        return None, None
    file_id = int(fields[3])
    if file_id == 1:
        return settings.LABEL_REAL, fields[2]
    if 2 <= file_id <= 5:
        return settings.LABEL_SPOOF, fields[2]
    return None, None


def parse_generic(rel: Path) -> ParseResult:
    """Layout: <subject>/<real|spoof>/file (used by the self-collected dataset)."""
    label = _label_from_dirs(rel)
    for part in rel.parent.parts:
        part_tokens = _tokens(part)
        if part.lower() in SPLIT_TOKENS or part_tokens & (REAL_TOKENS | SPOOF_TOKENS):
            continue
        return label, part
    return label, None


PRESETS: Dict[str, Parser] = {
    "celeba_spoof": parse_numeric_subject_layout,
    "siw": parse_numeric_subject_layout,
    "casia_fasd": parse_casia_fasd,
    "oulu_npu": parse_oulu_npu,
    "generic": parse_generic,
}


# --------------------------------------------------------------------------- #
# Scanning, capping and splitting
# --------------------------------------------------------------------------- #
def scan_samples(source: Path, parser: Parser, group_by_dir: bool) -> Tuple[List[Sample], int]:
    """Walk the source folder and return (labelled samples, number of unlabelled files)."""
    samples: List[Sample] = []
    unlabeled = 0
    for path in sorted(source.rglob("*")):
        if not path.is_file():
            continue
        extension = path.suffix.lower()
        if extension in settings.SUPPORTED_IMAGE_EXTENSIONS:
            is_video = False
        elif extension in settings.SUPPORTED_VIDEO_EXTENSIONS:
            is_video = True
        else:
            continue

        rel = path.relative_to(source)
        label, subject = parser(rel)
        if label is None or subject is None:
            unlabeled += 1
            continue
        group = rel.parent.as_posix() if group_by_dir else subject
        samples.append(Sample(path, label, subject, group, is_video))
    return samples, unlabeled


def print_scan_summary(samples: List[Sample], unlabeled: int, source: Path) -> None:
    """Show what was inferred so the user can verify it before processing."""
    real = sum(1 for sample in samples if sample.label == settings.LABEL_REAL)
    spoof = len(samples) - real
    logger.info("Source folder      : %s", source)
    logger.info("Labelled files     : %d (real=%d, spoof=%d)", len(samples), real, spoof)
    logger.info("Unlabelled/skipped : %d", unlabeled)
    logger.info("Distinct subjects  : %d", len({sample.subject for sample in samples}))
    logger.info("Distinct groups    : %d", len({sample.group for sample in samples}))

    examples = [s for s in samples if s.label == settings.LABEL_REAL][:3] + \
               [s for s in samples if s.label == settings.LABEL_SPOOF][:3]
    for sample in examples:
        logger.info("  e.g. %-5s subject=%-14s %s",
                    settings.CLASS_NAMES[sample.label], sample.subject, sample.path.relative_to(source))


def cap_samples(samples: List[Sample], cap: int, seed: int) -> List[Sample]:
    """Keep at most `cap` files per (group, class). Limits size and stops a few subjects dominating."""
    rng = random.Random(seed)
    buckets: Dict[Tuple[str, int], List[Sample]] = defaultdict(list)
    for sample in samples:
        buckets[(sample.group, sample.label)].append(sample)

    kept: List[Sample] = []
    for key in sorted(buckets):
        items = buckets[key]
        if len(items) > cap:
            items = rng.sample(items, cap)
        kept.extend(items)
    return kept


def split_groups(groups: List[str], seed: int) -> Dict[str, str]:
    """Assign each group (subject) to exactly one of train/val/test."""
    ordered = sorted(groups)
    random.Random(seed).shuffle(ordered)
    total = len(ordered)

    n_val = max(1, round(total * settings.SPLIT_RATIOS["val"]))
    n_test = max(1, round(total * settings.SPLIT_RATIOS["test"]))
    n_train = total - n_val - n_test
    if n_train < 1:
        raise ValueError(f"Need at least 3 subjects/groups for train/val/test splits (found {total}).")

    mapping: Dict[str, str] = {}
    for index, group in enumerate(ordered):
        if index < n_train:
            mapping[group] = "train"
        elif index < n_train + n_val:
            mapping[group] = "val"
        else:
            mapping[group] = "test"
    return mapping


# --------------------------------------------------------------------------- #
# Frame extraction and saving
# --------------------------------------------------------------------------- #
def extract_frames(sample: Sample, frames_per_video: int) -> List[np.ndarray]:
    """Return BGR frames: the image itself, or evenly spaced frames from a video."""
    if not sample.is_video:
        data = np.fromfile(str(sample.path), dtype=np.uint8)  # works with non-ASCII Windows paths
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        return [image] if image is not None else []

    capture = cv2.VideoCapture(str(sample.path))
    if not capture.isOpened():
        return []
    try:
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            return []
        indices = np.linspace(0, total - 1, num=min(frames_per_video, total), dtype=int)
        frames: List[np.ndarray] = []
        for index in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            success, frame = capture.read()
            if success and frame is not None:
                frames.append(frame)
        return frames
    finally:
        capture.release()


def save_image(path: Path, image: np.ndarray, quality: int = 95) -> None:
    """Save a JPEG (encode + tofile avoids cv2.imwrite problems with non-ASCII paths on Windows)."""
    success, buffer = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not success:
        raise IOError(f"Could not encode image for {path}")
    buffer.tofile(str(path))


def processed_has_data() -> bool:
    return any(p.is_file() and p.name != ".gitkeep" for p in settings.PROCESSED_DATA_DIR.rglob("*"))


def build_dataset(
    samples: List[Sample],
    split_map: Dict[str, str],
    min_face: int,
    frames_per_video: int,
) -> Dict[str, object]:
    """Detect, crop and save faces. Returns statistics for the report."""
    counts: Dict[str, Dict[str, int]] = {s: defaultdict(int) for s in settings.SPLITS}
    no_face = read_errors = 0

    with FaceDetector(model_selection=1) as detector:  # full-range model handles small/large faces
        for index, sample in enumerate(tqdm(samples, desc="Processing", unit="file")):
            split = split_map[sample.group]
            try:
                frames = extract_frames(sample, frames_per_video)
            except Exception as error:  # noqa: BLE001
                logger.warning("Could not read %s: %s", sample.path, error)
                read_errors += 1
                continue
            if not frames:
                read_errors += 1
                continue

            out_dir = settings.PROCESSED_DATA_DIR / split / settings.CLASS_FOLDERS[sample.label]
            out_dir.mkdir(parents=True, exist_ok=True)
            safe_name = re.sub(r"[^A-Za-z0-9_-]+", "-", sample.group)

            for frame_number, frame in enumerate(frames):
                detection = detector.detect_largest(frame)
                if detection is None or min(detection.width, detection.height) < min_face:
                    no_face += 1
                    continue
                try:
                    face = resize_face(crop_face(frame, detection.bbox))
                    save_image(out_dir / f"{safe_name}_{index:07d}_{frame_number:02d}.jpg", face)
                except Exception as error:  # noqa: BLE001
                    logger.warning("Could not save face from %s: %s", sample.path, error)
                    read_errors += 1
                    continue
                counts[split][settings.CLASS_FOLDERS[sample.label]] += 1

    return {"counts": {s: dict(c) for s, c in counts.items()}, "no_face": no_face, "read_errors": read_errors}


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #
def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare a face anti-spoofing dataset (subject-independent splits).")
    parser.add_argument("--source", required=True, help="Dataset root folder (e.g. dataset\\raw\\CelebA_Spoof)")
    parser.add_argument("--preset", choices=sorted(PRESETS), default="generic", help="Folder/filename convention")
    parser.add_argument("--seed", type=int, default=settings.RANDOM_SEED)
    parser.add_argument("--max-per-subject-class", type=int, default=20,
                        help="Max files kept per subject per class (limits dataset size)")
    parser.add_argument("--frames-per-video", type=int, default=settings.MAX_FRAMES_PER_VIDEO)
    parser.add_argument("--min-face", type=int, default=40, help="Skip faces smaller than this many pixels")
    parser.add_argument("--scan-only", action="store_true", help="Only report inferred labels/subjects")
    parser.add_argument("--clean", action="store_true", help="Delete existing processed train/val/test folders first")
    parser.add_argument("--allow-few-subjects", action="store_true",
                        help="Split by folder instead of subject when you have < 3 subjects (LEAKS identities)")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    settings.setup_logging()

    source = Path(args.source).resolve()
    if not source.is_dir():
        logger.error("Source folder not found: %s", source)
        return 1

    logger.info("Scanning (preset=%s)... this can take a while for large datasets.", args.preset)
    samples, unlabeled = scan_samples(source, PRESETS[args.preset], args.allow_few_subjects)
    print_scan_summary(samples, unlabeled, source)
    if args.scan_only:
        return 0

    if not samples:
        logger.error("No labelled files found. Check --source points at the dataset root and --preset is correct.")
        return 1
    if len({sample.label for sample in samples}) < 2:
        logger.error("Only one class (real or spoof) was found. Both classes are required.")
        return 1

    samples = cap_samples(samples, args.max_per_subject_class, args.seed)
    groups = sorted({sample.group for sample in samples})
    if len(groups) < 3:
        logger.error("Found %d subject(s). At least 3 are needed for subject-independent splits. "
                     "Collect more people, or pass --allow-few-subjects (results will be over-optimistic).",
                     len(groups))
        return 1
    if args.allow_few_subjects:
        logger.warning("Splitting by folder: the same person can appear in train and test. "
                       "Do NOT report these results as subject-independent.")

    try:
        split_map = split_groups(groups, args.seed)
    except ValueError as error:
        logger.error("%s", error)
        return 1

    if args.clean:
        for split in settings.SPLITS:
            shutil.rmtree(settings.PROCESSED_DATA_DIR / split, ignore_errors=True)
    elif processed_has_data():
        logger.error("dataset/processed already contains data. Re-run with --clean to avoid mixing splits.")
        return 1

    stats = build_dataset(samples, split_map, args.min_face, args.frames_per_video)

    groups_by_split = {s: sorted(g for g, sp in split_map.items() if sp == s) for s in settings.SPLITS}
    overlap = (set(groups_by_split["train"]) & set(groups_by_split["val"])) | \
              (set(groups_by_split["train"]) & set(groups_by_split["test"])) | \
              (set(groups_by_split["val"]) & set(groups_by_split["test"]))
    if overlap:
        logger.error("Split overlap detected: %s", sorted(overlap))
        return 1

    report = {
        "source": str(source), "preset": args.preset, "seed": args.seed,
        "max_per_subject_class": args.max_per_subject_class,
        "subject_independent": not args.allow_few_subjects,
        "groups_per_split": groups_by_split, **stats,
    }
    settings.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = settings.REPORTS_DIR / "dataset_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    for split in settings.SPLITS:
        logger.info("%-5s | subjects/groups=%-4d | %s", split, len(groups_by_split[split]), stats["counts"][split])
    logger.info("No face found: %d | read/save errors: %d", stats["no_face"], stats["read_errors"])
    logger.info("Report saved to %s", report_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
