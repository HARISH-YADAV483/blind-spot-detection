#!/usr/bin/env python3
"""Evaluate a saved model on the recorded validation split or the held-out test set."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from horn_ml.audio import prepare_waveform, waveform_fingerprint  # noqa: E402
from horn_ml.evaluation import calculate_metrics, save_evaluation_artifacts, timed_predictions  # noqa: E402
from horn_ml.manifest import read_manifest, resolve_audio_files  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--train-csv", type=Path, default=ROOT / "hornbase_train.csv")
    parser.add_argument("--test-csv", type=Path, default=ROOT / "hornbase_test.csv")
    parser.add_argument("--audio-dir", type=Path, default=ROOT)
    parser.add_argument("--model", type=Path, default=ROOT / "artifacts" / "horn_classifier.keras")
    parser.add_argument("--config", type=Path, default=ROOT / "artifacts" / "preprocessing.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--reports-dir", type=Path, default=ROOT / "reports")
    args = parser.parse_args()

    if not args.model.is_file() or not args.config.is_file():
        raise SystemExit("Model/config not found. Run scripts/train.py successfully first.")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.split == "validation":
        split_path = args.output_dir / "training_split.json"
        split_info = json.loads(split_path.read_text(encoding="utf-8"))
        validation_names = set(split_info["validation_files"])
        all_records = read_manifest(args.train_csv)
        records = [record for record in all_records if record.file in validation_names]
        if len(records) != len(validation_names):
            raise SystemExit("Saved validation split does not match the current training manifest.")
    else:
        records = read_manifest(args.test_csv)

    paths, ambiguous = resolve_audio_files(records, args.audio_dir)
    missing = [row.file for row, path in zip(records, paths) if path is None]
    if missing or ambiguous:
        examples = ", ".join(missing[:5])
        raise SystemExit(
            f"Cannot evaluate: {len(missing)} audio file(s) missing and "
            f"{len(ambiguous)} ambiguous. Missing examples: {examples}"
        )

    features_list = [
        prepare_waveform(path, config["sample_rate_hz"], config["clip_duration_seconds"])
        for path in paths
        if path is not None
    ]
    if args.split == "test":
        # This comparison is a leakage guard only: test labels and scores are
        # not used to train, tune, or select the model.
        train_records = read_manifest(args.train_csv)
        train_paths, train_ambiguous = resolve_audio_files(train_records, args.audio_dir)
        train_missing = [row.file for row, path in zip(train_records, train_paths) if path is None]
        if train_missing or train_ambiguous:
            raise SystemExit(
                "Cannot verify train/test audio separation: "
                f"{len(train_missing)} training audio file(s) missing, "
                f"{len(train_ambiguous)} ambiguous."
            )
        train_fingerprints: dict[str, list[str]] = {}
        for record, path in zip(train_records, train_paths):
            if path is not None:
                waveform = prepare_waveform(
                    path, config["sample_rate_hz"], config["clip_duration_seconds"]
                )
                train_fingerprints.setdefault(waveform_fingerprint(waveform), []).append(record.file)
        overlaps = [
            {"test_file": record.file, "training_file": train_fingerprints[fingerprint]}
            for record, waveform in zip(records, features_list)
            if (fingerprint := waveform_fingerprint(waveform)) in train_fingerprints
        ]
        if overlaps:
            raise SystemExit(
                "Test evaluation stopped: prepared test waveforms exactly match training "
                f"waveforms in {len(overlaps)} row(s). Resolve duplicate content before "
                "using the held-out test set. Examples: "
                + json.dumps(overlaps[:5])
            )
    features = np.stack(features_list, axis=0)
    import tensorflow as tf

    model = tf.keras.models.load_model(args.model)
    probabilities, timing = timed_predictions(model, features)
    labels = np.asarray([row.label for row in records], dtype=np.int32)
    results = calculate_metrics(labels, probabilities, config.get("threshold", 0.5))
    results["inference_time"] = timing
    results["data_split"] = (
        "held-out test CSV; do not use these results to select or tune the model"
        if args.split == "test"
        else "stratified validation split from training CSV"
    )
    save_evaluation_artifacts(
        results,
        labels,
        (probabilities >= config.get("threshold", 0.5)).astype(np.int32),
        args.output_dir / f"metrics_{args.split}.json",
        args.reports_dir / f"confusion_matrix_{args.split}.png",
    )
    print(json.dumps(results, indent=2))
    print(f"Saved metrics: {args.output_dir / f'metrics_{args.split}.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
