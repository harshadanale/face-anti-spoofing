"""
training/train.py
Trains the anti-spoofing CNN, validates every epoch, keeps the best model (lowest validation loss),
then evaluates it on the held-out test split and writes plots and a JSON report.

Run from the project root:
    python -m training.train
    python -m training.train --epochs 2        (quick pipeline check)

Outputs:
    models/trained_model.pth               best model
    outputs/plots/training_curves.png      loss/accuracy per epoch
    outputs/plots/confusion_matrix_test.png
    outputs/reports/evaluation_report.json all metrics, settings and warnings
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import settings
from models.cnn_model import build_model, count_parameters, save_checkpoint
from preprocessing.dataset import get_dataloaders
from utils import metrics as metric_utils

logger = logging.getLogger("face_anti_spoofing.train")


def set_seed(seed: int) -> None:
    """Make runs repeatable (as far as PyTorch allows)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module,
                    optimizer: torch.optim.Optimizer, device: str, epoch: int, total_epochs: int):
    """One pass over the training data. Returns (average loss, accuracy)."""
    model.train()
    running_loss, correct, seen = 0.0, 0, 0
    progress = tqdm(loader, desc=f"Epoch {epoch}/{total_epochs} [train]", leave=False, unit="batch")
    for images, labels in progress:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        if not math.isfinite(loss.item()):
            raise RuntimeError("Training loss became NaN/inf. Try a lower --lr.")
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        running_loss += loss.item() * batch_size
        correct += (logits.argmax(dim=1) == labels).sum().item()
        seen += batch_size
        progress.set_postfix(loss=f"{running_loss / seen:.4f}")
    return running_loss / seen, correct / seen


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: str) -> Dict[str, object]:
    """Run the model on a split. Returns loss, true labels and P(REAL) for every sample."""
    model.eval()
    total_loss, seen = 0.0, 0
    labels_all: List[np.ndarray] = []
    probabilities_all: List[np.ndarray] = []
    for images, labels in loader:
        logits = model(images.to(device))
        loss = criterion(logits, labels.to(device))
        total_loss += loss.item() * labels.size(0)
        seen += labels.size(0)
        probabilities_all.append(torch.softmax(logits, dim=1)[:, settings.LABEL_REAL].cpu().numpy())
        labels_all.append(labels.numpy())
    return {
        "loss": total_loss / seen,
        "y_true": np.concatenate(labels_all),
        "p_real": np.concatenate(probabilities_all),
    }


def accuracy_at_default_threshold(evaluation: Dict[str, object]) -> float:
    predictions = np.where(evaluation["p_real"] >= settings.REAL_THRESHOLD, settings.LABEL_REAL, settings.LABEL_SPOOF)
    return float(np.mean(predictions == evaluation["y_true"]))


def load_dataset_report() -> Optional[dict]:
    """Read the report written by prepare_dataset (None if missing or unreadable)."""
    path = settings.REPORTS_DIR / "dataset_report.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def reliability_warnings(report: Optional[dict]) -> List[str]:
    """Plain-language reasons the final numbers may not be trustworthy."""
    if report is None:
        return ["dataset_report.json not found: cannot confirm the splits are subject-independent."]
    warnings: List[str] = []
    if not report.get("subject_independent", False):
        warnings.append("Splits are NOT subject-independent: the same person may appear in train and test, "
                        "so results are over-optimistic.")
    groups = report.get("groups_per_split", {})
    for split in ("val", "test"):
        count = len(groups.get(split, []))
        if count < 2:
            warnings.append(f"The {split} split contains only {count} subject(s): treat its numbers as a "
                            f"pipeline check, not as a performance estimate.")
    return warnings


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate the face anti-spoofing CNN.")
    parser.add_argument("--epochs", type=int, default=settings.NUM_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=settings.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=settings.LEARNING_RATE)
    parser.add_argument("--patience", type=int, default=settings.EARLY_STOPPING_PATIENCE,
                        help="Stop after this many epochs without validation-loss improvement")
    parser.add_argument("--num-workers", type=int, default=settings.NUM_WORKERS)
    parser.add_argument("--seed", type=int, default=settings.RANDOM_SEED)
    parser.add_argument("--output", type=Path, default=settings.MODEL_PATH, help="Where to save the best model")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    settings.setup_logging()
    set_seed(args.seed)
    device = settings.get_device()

    try:
        loaders = get_dataloaders(batch_size=args.batch_size, num_workers=args.num_workers)
    except (FileNotFoundError, ValueError) as error:
        logger.error("%s", error)
        return 1

    train_dataset = loaders["train"].dataset
    dataset_report = load_dataset_report()
    warnings = reliability_warnings(dataset_report)
    for message in warnings:
        logger.warning(message)

    model = build_model(device)
    class_weights = train_dataset.class_weights().to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)  # counters REAL/SPOOF imbalance
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=settings.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    logger.info("Device: %s | parameters: %s | train/val/test images: %d/%d/%d",
                device, f"{count_parameters(model):,}", len(train_dataset),
                len(loaders["val"].dataset), len(loaders["test"].dataset))
    logger.info("Class weights (SPOOF, REAL): %s", [round(w, 3) for w in class_weights.tolist()])

    history: Dict[str, list] = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "lr": []}
    best = {"val_loss": float("inf"), "epoch": 0, "state": None}
    stale_epochs = 0
    started = time.time()

    try:
        for epoch in range(1, args.epochs + 1):
            epoch_start = time.time()
            train_loss, train_acc = train_one_epoch(model, loaders["train"], criterion, optimizer,
                                                    device, epoch, args.epochs)
            validation = evaluate(model, loaders["val"], criterion, device)
            val_acc = accuracy_at_default_threshold(validation)
            scheduler.step(validation["loss"])

            history["train_loss"].append(train_loss)
            history["val_loss"].append(validation["loss"])
            history["train_acc"].append(train_acc)
            history["val_acc"].append(val_acc)
            history["lr"].append(optimizer.param_groups[0]["lr"])
            logger.info("Epoch %2d/%d | train loss %.4f acc %.3f | val loss %.4f acc %.3f | lr %.1e | %.0fs",
                        epoch, args.epochs, train_loss, train_acc, validation["loss"], val_acc,
                        optimizer.param_groups[0]["lr"], time.time() - epoch_start)

            if validation["loss"] < best["val_loss"] - 1e-4:
                best.update(val_loss=validation["loss"], epoch=epoch, state=copy.deepcopy(model.state_dict()))
                stale_epochs = 0
                save_checkpoint(model, args.output, {"epoch": epoch, "val_loss": validation["loss"],
                                                     "val_accuracy": val_acc})
            else:
                stale_epochs += 1
                if stale_epochs >= args.patience:
                    logger.info("Early stopping: no improvement for %d epochs.", args.patience)
                    break
    except KeyboardInterrupt:
        logger.warning("Training interrupted by user. Evaluating the best model so far.")
    except RuntimeError as error:
        logger.error("Training stopped: %s", error)

    if best["state"] is None:
        logger.error("No epoch finished, so there is no model to evaluate.")
        return 1

    # ---- Final evaluation with the best weights --------------------------------------------
    model.load_state_dict(best["state"])
    evaluations = {"val": evaluate(model, loaders["val"], criterion, device),
                   "test": evaluate(model, loaders["test"], criterion, device)}
    tuned_threshold = metric_utils.select_threshold(evaluations["val"]["y_true"], evaluations["val"]["p_real"])

    results: Dict[str, Dict[str, dict]] = {}
    for split, evaluation in evaluations.items():
        results[split] = {"default_threshold": metric_utils.compute_metrics(
            evaluation["y_true"], evaluation["p_real"], settings.REAL_THRESHOLD)}
        if tuned_threshold is not None:
            results[split]["validation_tuned_threshold"] = metric_utils.compute_metrics(
                evaluation["y_true"], evaluation["p_real"], tuned_threshold)

    test_default = results["test"]["default_threshold"]
    save_checkpoint(model, args.output, {
        "best_epoch": best["epoch"], "val_loss": best["val_loss"],
        "default_real_threshold": settings.REAL_THRESHOLD, "tuned_real_threshold": tuned_threshold,
        "test_accuracy": test_default["accuracy"], "test_acer": test_default["acer"],
    })

    metric_utils.plot_training_history(history, settings.PLOTS_DIR / "training_curves.png")
    metric_utils.plot_confusion_matrix(test_default["confusion_matrix"],
                                       settings.PLOTS_DIR / "confusion_matrix_test.png",
                                       f"Test set (threshold {settings.REAL_THRESHOLD:.2f})")

    report = {
        "device": device, "epochs_run": len(history["train_loss"]), "best_epoch": best["epoch"],
        "training_seconds": round(time.time() - started, 1),
        "settings": {"epochs": args.epochs, "batch_size": args.batch_size, "learning_rate": args.lr,
                     "patience": args.patience, "seed": args.seed, "image_size": settings.IMAGE_SIZE,
                     "weight_decay": settings.WEIGHT_DECAY, "dropout": settings.DROPOUT_RATE},
        "tuned_real_threshold": tuned_threshold,
        "dataset_groups": (dataset_report or {}).get("groups_per_split"),
        "warnings": warnings,
        "history": history,
        "results": results,
    }
    settings.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = settings.REPORTS_DIR / "evaluation_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    logger.info("==== TEST RESULTS (threshold %.2f) ====\n%s", settings.REAL_THRESHOLD,
                metric_utils.format_metrics(test_default))
    if tuned_threshold is not None:
        logger.info("==== TEST RESULTS (threshold %.2f, tuned on validation) ====\n%s", tuned_threshold,
                    metric_utils.format_metrics(results["test"]["validation_tuned_threshold"]))
    for message in warnings:
        logger.warning("RELIABILITY: %s", message)
    logger.info("Best model: epoch %d -> %s | report: %s", best["epoch"], args.output, report_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
