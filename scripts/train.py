#!/usr/bin/env python3
"""Train the 1D-CNN using only the training CSV and a stratified validation split."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from horn_ml.audio import prepare_waveform, waveform_fingerprint  # noqa: E402
from horn_ml.evaluation import (  # noqa: E402
    calculate_metrics,
    save_evaluation_artifacts,
    save_training_plot,
    timed_predictions,
)
from horn_ml.manifest import (  # noqa: E402
    ID_TO_LABEL,
    canonical_recording_id,
    read_manifest,
    resolve_audio_files,
)
from horn_ml.model import build_model  # noqa: E402


def make_group_ids(records, fingerprints: list[str] | None = None) -> list[str]:
    """Group filename aliases and, when supplied, identical prepared waveforms."""
    parents = list(range(len(records)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parents[max(left_root, right_root)] = min(left_root, right_root)

    first_by_key: dict[str, int] = {}
    for index, record in enumerate(records):
        keys = ["name:" + canonical_recording_id(record.file)]
        if fingerprints is not None:
            keys.append("wave:" + fingerprints[index])
        for key in keys:
            if key in first_by_key:
                union(index, first_by_key[key])
            else:
                first_by_key[key] = index
    return [f"group:{find(index)}" for index in range(len(records))]


def stratified_indices(
    labels: np.ndarray,
    records,
    validation_fraction: float,
    seed: int,
    group_ids: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Stratify by label and keep likely or confirmed duplicate groups together."""
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation fraction must be between zero and one")
    rng = np.random.default_rng(seed)
    group_ids = group_ids or make_group_ids(records)
    labels_by_group: dict[str, set[int]] = defaultdict(set)
    for index, group_id in enumerate(group_ids):
        labels_by_group[group_id].add(int(labels[index]))
    conflicting = [group_id for group_id, values in labels_by_group.items() if len(values) > 1]
    if conflicting:
        raise ValueError(
            "same filename/audio group has conflicting labels; resolve before splitting: "
            + ", ".join(conflicting[:5])
        )
    fit_parts: list[np.ndarray] = []
    validation_parts: list[np.ndarray] = []
    for label in np.unique(labels):
        groups: dict[str, list[int]] = {}
        for index, record in enumerate(records):
            if labels[index] == label:
                groups.setdefault(group_ids[index], []).append(index)
        if len(groups) < 2:
            raise ValueError(f"class {label} needs at least two filename groups for a split")
        group_items = list(groups.items())
        rng.shuffle(group_items)
        row_count = sum(len(indices) for _, indices in group_items)
        target_validation_count = int(round(row_count * validation_fraction))

        # Choose a near-target subset of whole filename groups with a small
        # subset-sum table, so obvious suffix variants cannot cross the split.
        all_group_count = sum(len(indices) for _, indices in group_items)
        reachable: dict[int, tuple[str, ...]] = {0: ()}
        for group_id, indices in group_items:
            for total, selected in list(reachable.items()):
                new_total = total + len(indices)
                if new_total < all_group_count and new_total not in reachable:
                    reachable[new_total] = selected + (group_id,)
        possible = [count for count in reachable if count > 0]
        if not possible:
            raise ValueError(f"class {label} cannot be split while keeping groups intact")
        selected_count = min(
            possible,
            key=lambda count: (abs(count - target_validation_count), count > target_validation_count),
        )
        selected_groups = set(reachable[selected_count])
        for group_id, indices in group_items:
            (validation_parts if group_id in selected_groups else fit_parts).append(
                np.asarray(indices, dtype=np.int64)
            )
    fit = np.concatenate(fit_parts)
    validation = np.concatenate(validation_parts)
    rng.shuffle(fit)
    rng.shuffle(validation)
    return fit, validation


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", type=Path, default=ROOT / "hornbase_train.csv")
    parser.add_argument("--audio-dir", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--reports-dir", type=Path, default=ROOT / "reports")
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample-rate", type=int, default=16_000)
    parser.add_argument("--clip-duration", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    status_path = args.reports_dir / "training_status.json"
    try:
        records = read_manifest(args.train_csv)
        duplicate_names = [name for name, count in Counter(row.file for row in records).items() if count > 1]
        if duplicate_names:
            raise ValueError(f"training CSV contains duplicate file names: {duplicate_names[:5]}")
        labels = np.asarray([row.label for row in records], dtype=np.int32)
        fit_indices, validation_indices = stratified_indices(
            labels, records, args.validation_fraction, args.seed
        )
        split_info = {
            "seed": args.seed,
            "validation_fraction": args.validation_fraction,
            "train_count": int(len(fit_indices)),
            "validation_count": int(len(validation_indices)),
            "train_files": [records[index].file for index in fit_indices],
            "validation_files": [records[index].file for index in validation_indices],
            "train_label_counts": dict(Counter(ID_TO_LABEL[int(labels[index])] for index in fit_indices)),
            "validation_label_counts": dict(
                Counter(ID_TO_LABEL[int(labels[index])] for index in validation_indices)
            ),
            "grouping": "terminal underscore variants grouped; exact waveform check pending",
        }
        args.reports_dir.mkdir(parents=True, exist_ok=True)
        planned_split_path = args.reports_dir / "planned_training_split.json"
        planned_split_path.write_text(
            json.dumps({**split_info, "model_training_completed": False}, indent=2) + "\n",
            encoding="utf-8",
        )
        preprocessing_config = {
            "input_representation": "raw_mono_pcm_waveform",
            "sample_rate_hz": args.sample_rate,
            "clip_duration_seconds": args.clip_duration,
            "sample_count": int(round(args.sample_rate * args.clip_duration)),
            "channels": 1,
            "resampling": "linear interpolation",
            "short_clip_handling": "zero-pad at end",
            "long_clip_handling": "center-crop",
            "amplitude_handling": "PCM full-scale conversion; no per-clip peak normalization",
            "threshold": 0.5,
            "labels": {str(key): value for key, value in ID_TO_LABEL.items()},
        }
        planned_config_path = args.reports_dir / "planned_preprocessing.json"
        planned_config_path.write_text(
            json.dumps(
                {**preprocessing_config, "status": "planned; no model trained"}, indent=2
            )
            + "\n",
            encoding="utf-8",
        )

        audio_paths, ambiguous = resolve_audio_files(records, args.audio_dir)
        missing = [row.file for row, path in zip(records, audio_paths) if path is None and row.file not in ambiguous]
        if ambiguous or missing:
            status = {
                "status": "blocked_missing_audio",
                "training_csv": str(args.train_csv),
                "audio_dir": str(args.audio_dir),
                "manifest_rows": len(records),
                "audio_files_found": len(records) - len(missing) - len(ambiguous),
                "missing_audio_count": len(missing),
                "ambiguous_audio_count": len(ambiguous),
                "missing_examples": missing[:10],
                "ambiguous_examples": ambiguous,
                "planned_split_path": str(planned_split_path),
                "planned_preprocessing_path": str(planned_config_path),
                "train_count": int(len(fit_indices)),
                "validation_count": int(len(validation_indices)),
                "train_label_counts": split_info["train_label_counts"],
                "validation_label_counts": split_info["validation_label_counts"],
                "model_trained": False,
            }
            args.reports_dir.mkdir(parents=True, exist_ok=True)
            status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
            print(
                f"Cannot train: {len(missing)} referenced training WAV file(s) are missing "
                f"and {len(ambiguous)} filename(s) are ambiguous."
            )
            for name in missing[:5]:
                print(f"  missing: {name}")
            print(f"Status saved to: {status_path}")
            return 2

        features = np.stack(
            [
                prepare_waveform(path, args.sample_rate, args.clip_duration)
                for path in audio_paths
                if path is not None
            ],
            axis=0,
        )
        if features.shape[0] != len(records):
            raise RuntimeError("not all rows produced a waveform")

        content_fingerprints = [waveform_fingerprint(waveform) for waveform in features]
        group_ids = make_group_ids(records, content_fingerprints)
        fit_indices, validation_indices = stratified_indices(
            labels, records, args.validation_fraction, args.seed, group_ids
        )
        split_info = {
            "seed": args.seed,
            "validation_fraction": args.validation_fraction,
            "train_count": int(len(fit_indices)),
            "validation_count": int(len(validation_indices)),
            "train_files": [records[index].file for index in fit_indices],
            "validation_files": [records[index].file for index in validation_indices],
            "train_label_counts": dict(Counter(ID_TO_LABEL[int(labels[index])] for index in fit_indices)),
            "validation_label_counts": dict(
                Counter(ID_TO_LABEL[int(labels[index])] for index in validation_indices)
            ),
            "grouping": "terminal underscore aliases and identical prepared waveforms",
            "audio_content_checked": True,
        }
        planned_split_path.write_text(
            json.dumps({**split_info, "model_training_completed": False}, indent=2) + "\n",
            encoding="utf-8",
        )

        import tensorflow as tf

        tf.keras.utils.set_random_seed(args.seed)
        tf.config.experimental.enable_op_determinism()
        x_fit, y_fit = features[fit_indices], labels[fit_indices]
        x_validation, y_validation = features[validation_indices], labels[validation_indices]
        class_counts = Counter(int(label) for label in y_fit)
        class_weights = {
            label: len(y_fit) / (len(class_counts) * count)
            for label, count in class_counts.items()
        }

        model = build_model(features.shape[1])
        args.output_dir.mkdir(parents=True, exist_ok=True)
        args.reports_dir.mkdir(parents=True, exist_ok=True)
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=10, restore_best_weights=True, verbose=1
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5, verbose=1
            ),
        ]
        history = model.fit(
            x_fit,
            y_fit,
            validation_data=(x_validation, y_validation),
            epochs=args.epochs,
            batch_size=args.batch_size,
            class_weight=class_weights,
            callbacks=callbacks,
            shuffle=True,
            verbose=2,
        )

        model_path = args.output_dir / "horn_classifier.keras"
        model.save(model_path)
        history_values = {key: [float(value) for value in values] for key, values in history.history.items()}
        (args.output_dir / "training_history.json").write_text(
            json.dumps(history_values, indent=2) + "\n", encoding="utf-8"
        )
        save_training_plot(history_values, args.reports_dir / "training_loss.png")

        preprocessing_config["sample_count"] = int(features.shape[1])
        (args.output_dir / "preprocessing.json").write_text(
            json.dumps(preprocessing_config, indent=2) + "\n", encoding="utf-8"
        )
        (args.output_dir / "training_split.json").write_text(
            json.dumps(split_info, indent=2) + "\n", encoding="utf-8"
        )

        val_probabilities, timing = timed_predictions(model, x_validation)
        validation_metrics = calculate_metrics(y_validation, val_probabilities)
        validation_metrics["inference_time"] = timing
        validation_metrics["data_split"] = "stratified validation split from training CSV"
        save_evaluation_artifacts(
            validation_metrics,
            y_validation,
            (val_probabilities >= 0.5).astype(np.int32),
            args.output_dir / "metrics_validation.json",
            args.reports_dir / "confusion_matrix_validation.png",
        )
        status = {
            "status": "trained",
            "model_path": str(model_path),
            "train_count": len(fit_indices),
            "validation_count": len(validation_indices),
            "best_validation_loss": float(min(history_values["val_loss"])),
            "best_validation_accuracy": float(max(history_values.get("val_accuracy", [0.0]))),
            "class_weights": {ID_TO_LABEL[key]: value for key, value in class_weights.items()},
            "test_data_used": False,
        }
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        print(f"Saved model: {model_path}")
        print(f"Validation metrics: {args.output_dir / 'metrics_validation.json'}")
        return 0
    except Exception as error:
        args.reports_dir.mkdir(parents=True, exist_ok=True)
        status_path.write_text(
            json.dumps({"status": "failed", "error": str(error), "model_trained": False}, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Training failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
