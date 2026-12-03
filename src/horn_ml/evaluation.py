"""Metrics, latency timing, and plots for binary horn detection."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np


def calculate_metrics(y_true: np.ndarray, probabilities: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=np.int32).reshape(-1)
    scores = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    y_pred = (scores >= threshold).astype(np.int32)

    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0

    class_metrics: dict[str, dict[str, float]] = {}
    for label, name in ((0, "not-horn"), (1, "horn")):
        class_tp = int(np.sum((y_true == label) & (y_pred == label)))
        class_fp = int(np.sum((y_true != label) & (y_pred == label)))
        class_fn = int(np.sum((y_true == label) & (y_pred != label)))
        p = class_tp / (class_tp + class_fp) if class_tp + class_fp else 0.0
        r = class_tp / (class_tp + class_fn) if class_tp + class_fn else 0.0
        class_metrics[name] = {
            "precision": p,
            "recall": r,
            "f1": (2 * p * r / (p + r)) if p + r else 0.0,
            "support": int(np.sum(y_true == label)),
        }

    return {
        "sample_count": int(y_true.size),
        "threshold": float(threshold),
        "accuracy": float((tp + tn) / y_true.size) if y_true.size else 0.0,
        "precision_horn": float(precision),
        "recall_horn": float(recall),
        "f1_horn": float(f1),
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "confusion_matrix_labels": ["not-horn", "horn"],
        "per_class": class_metrics,
    }


def timed_predictions(model, features: np.ndarray, warmup_count: int = 3) -> tuple[np.ndarray, dict[str, float]]:
    """Predict per clip and report single-clip model-call latency."""
    for _ in range(min(warmup_count, len(features))):
        model(features[_ : _ + 1], training=False)

    predictions: list[float] = []
    durations_ms: list[float] = []
    for item in features:
        start = time.perf_counter()
        result = model(item[np.newaxis, ...], training=False)
        durations_ms.append((time.perf_counter() - start) * 1000.0)
        predictions.append(float(np.asarray(result).reshape(-1)[0]))
    timings = np.asarray(durations_ms, dtype=np.float64)
    return np.asarray(predictions, dtype=np.float32), {
        "mean_ms_per_clip": float(np.mean(timings)) if timings.size else 0.0,
        "median_ms_per_clip": float(np.median(timings)) if timings.size else 0.0,
        "p95_ms_per_clip": float(np.percentile(timings, 95)) if timings.size else 0.0,
        "timed_clip_count": int(timings.size),
        "measurement": "host-side model call; excludes WAV loading and preprocessing",
    }


def save_evaluation_artifacts(
    results: dict[str, Any],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_json: Path,
    output_plot: Path,
) -> None:
    import json
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    matrix = np.asarray(results["confusion_matrix"], dtype=np.int32)
    figure, axis = plt.subplots(figsize=(5.2, 4.4))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set_xticks([0, 1], labels=["not-horn", "horn"])
    axis.set_yticks([0, 1], labels=["not-horn", "horn"])
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("True label")
    axis.set_title("Confusion matrix")
    for row in range(2):
        for column in range(2):
            axis.text(column, row, str(matrix[row, column]), ha="center", va="center")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    output_plot.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_plot, dpi=160)
    plt.close(figure)


def save_training_plot(history: dict[str, list[float]], output_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(6.2, 4.2))
    for metric, label in (("loss", "training loss"), ("val_loss", "validation loss")):
        if metric in history:
            axis.plot(history[metric], label=label)
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Binary cross-entropy")
    axis.set_title("Training and validation loss")
    axis.legend()
    axis.grid(alpha=0.25)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
