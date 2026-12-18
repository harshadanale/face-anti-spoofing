"""
utils/metrics.py
Evaluation metrics for face anti-spoofing, plus plotting helpers.

Convention (ISO/IEC 30107-3 style):
  * SPOOF = attack presentation, REAL = bona fide presentation.
  * APCER = fraction of SPOOF samples wrongly accepted as REAL.
  * BPCER = fraction of REAL samples wrongly rejected as SPOOF.
  * ACER  = (APCER + BPCER) / 2.
A metric that cannot be computed (e.g. no SPOOF samples in the set) is returned as None.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score

from config import settings

CLASS_ORDER = [settings.LABEL_SPOOF, settings.LABEL_REAL]  # confusion-matrix row/column order


def _ratio(numerator: float, denominator: float) -> Optional[float]:
    return float(numerator) / float(denominator) if denominator else None


def compute_metrics(
    y_true: Sequence[int],
    p_real: Sequence[float],
    threshold: float = settings.REAL_THRESHOLD,
) -> Dict[str, object]:
    """Compute all metrics from true labels and P(REAL) scores at a given decision threshold."""
    y_true = np.asarray(y_true).astype(int)
    p_real = np.asarray(p_real, dtype=float)
    if y_true.size == 0 or y_true.shape != p_real.shape:
        raise ValueError("y_true and p_real must be non-empty and have the same length.")

    y_pred = np.where(p_real >= threshold, settings.LABEL_REAL, settings.LABEL_SPOOF)
    matrix = confusion_matrix(y_true, y_pred, labels=CLASS_ORDER)  # rows = actual, columns = predicted

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=CLASS_ORDER, zero_division=0
    )
    present = support > 0  # average only over classes that exist in this set

    apcer = _ratio(matrix[0, 1], matrix[0].sum())   # spoof accepted as real
    bpcer = _ratio(matrix[1, 0], matrix[1].sum())   # real rejected as spoof
    acer = (apcer + bpcer) / 2.0 if apcer is not None and bpcer is not None else None
    auc = float(roc_auc_score(y_true, p_real)) if len(np.unique(y_true)) == 2 else None

    per_class = {}
    for index, label in enumerate(CLASS_ORDER):
        per_class[settings.CLASS_NAMES[label]] = {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }

    return {
        "threshold": float(threshold),
        "samples": int(y_true.size),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision[present].mean()),
        "recall_macro": float(recall[present].mean()),
        "f1_macro": float(f1[present].mean()),
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_labels": [settings.CLASS_NAMES[label] for label in CLASS_ORDER],
        "apcer": apcer,
        "bpcer": bpcer,
        "acer": acer,
        "roc_auc": auc,
    }


def select_threshold(y_true: Sequence[int], p_real: Sequence[float]) -> Optional[float]:
    """Pick the P(REAL) threshold with the lowest ACER (ties: closest to 0.5).
    Use VALIDATION data only. Returns None if the set lacks REAL or SPOOF samples."""
    y_true = np.asarray(y_true).astype(int)
    p_real = np.asarray(p_real, dtype=float)
    if len(np.unique(y_true)) < 2:
        return None

    best_threshold, best_key = None, None
    for threshold in np.round(np.arange(0.05, 0.951, 0.01), 2):
        accepted = p_real >= threshold
        apcer = float(np.mean(accepted[y_true == settings.LABEL_SPOOF]))
        bpcer = float(np.mean(~accepted[y_true == settings.LABEL_REAL]))
        key = ((apcer + bpcer) / 2.0, abs(float(threshold) - 0.5))
        if best_key is None or key < best_key:
            best_threshold, best_key = float(threshold), key
    return best_threshold


def _percent(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value * 100:6.2f}%"


def format_metrics(metrics: Dict[str, object]) -> str:
    """Readable multi-line summary of a compute_metrics() result."""
    matrix = metrics["confusion_matrix"]
    labels = metrics["confusion_matrix_labels"]
    lines = [
        f"threshold={metrics['threshold']:.2f} | samples={metrics['samples']}",
        f"accuracy={_percent(metrics['accuracy'])}  precision(macro)={_percent(metrics['precision_macro'])}  "
        f"recall(macro)={_percent(metrics['recall_macro'])}  F1(macro)={_percent(metrics['f1_macro'])}",
        f"APCER={_percent(metrics['apcer'])}  BPCER={_percent(metrics['bpcer'])}  "
        f"ACER={_percent(metrics['acer'])}  ROC-AUC={'n/a' if metrics['roc_auc'] is None else round(metrics['roc_auc'], 4)}",
        f"confusion matrix (rows = actual, columns = predicted) {labels}: {matrix}",
    ]
    return "\n".join(lines)


def plot_confusion_matrix(matrix: Sequence[Sequence[int]], output_path: Path, title: str = "Confusion matrix") -> None:
    """Save a confusion-matrix heatmap as PNG."""
    import matplotlib
    matplotlib.use("Agg")  # headless backend: no window needed
    import matplotlib.pyplot as plt

    values = np.asarray(matrix)
    labels = [settings.CLASS_NAMES[label] for label in CLASS_ORDER]

    figure, axis = plt.subplots(figsize=(4.4, 3.9))
    image = axis.imshow(values, cmap="Blues")
    axis.set_xticks(range(len(labels)))
    axis.set_yticks(range(len(labels)))
    axis.set_xticklabels(labels)
    axis.set_yticklabels(labels)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("Actual")
    axis.set_title(title)
    middle = values.max() / 2.0
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            axis.text(column, row, str(values[row, column]), ha="center", va="center", fontsize=14,
                      color="white" if values[row, column] > middle else "black")
    figure.colorbar(image, ax=axis, fraction=0.046)
    figure.tight_layout()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def plot_training_history(history: Dict[str, list], output_path: Path) -> None:
    """Save loss and accuracy curves (train vs validation) as PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = range(1, len(history["train_loss"]) + 1)
    figure, (loss_axis, accuracy_axis) = plt.subplots(1, 2, figsize=(10, 3.8))

    loss_axis.plot(epochs, history["train_loss"], label="train")
    loss_axis.plot(epochs, history["val_loss"], label="validation")
    loss_axis.set_title("Loss")
    loss_axis.set_xlabel("Epoch")
    loss_axis.legend()

    accuracy_axis.plot(epochs, history["train_acc"], label="train")
    accuracy_axis.plot(epochs, history["val_acc"], label="validation")
    accuracy_axis.set_title("Accuracy")
    accuracy_axis.set_xlabel("Epoch")
    accuracy_axis.set_ylim(0, 1.02)
    accuracy_axis.legend()

    figure.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
