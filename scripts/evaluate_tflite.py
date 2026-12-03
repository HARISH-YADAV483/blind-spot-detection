#!/usr/bin/env python3
"""Evaluate the exported int8 TFLite model on validation or held-out test audio."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from horn_ml.audio import prepare_waveform, waveform_fingerprint  # noqa: E402
from horn_ml.evaluation import calculate_metrics, save_evaluation_artifacts  # noqa: E402
from horn_ml.manifest import read_manifest, resolve_audio_files  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--train-csv", type=Path, default=ROOT / "hornbase_train.csv")
    parser.add_argument("--test-csv", type=Path, default=ROOT / "hornbase_test.csv")
    parser.add_argument("--audio-dir", type=Path, default=ROOT / "audio")
    parser.add_argument("--model", type=Path, default=ROOT / "artifacts" / "horn_classifier_int8.tflite")
    parser.add_argument("--config", type=Path, default=ROOT / "artifacts" / "preprocessing.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--reports-dir", type=Path, default=ROOT / "reports")
    args = parser.parse_args()

    if not args.model.is_file() or not args.config.is_file():
        raise SystemExit("TFLite model/config not found. Train and export the model first.")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.split == "validation":
        split_info = json.loads((args.output_dir / "training_split.json").read_text(encoding="utf-8"))
        validation_names = set(split_info["validation_files"])
        records = [row for row in read_manifest(args.train_csv) if row.file in validation_names]
        if len(records) != len(validation_names):
            raise SystemExit("Saved validation split does not match the current training manifest.")
    else:
        records = read_manifest(args.test_csv)

    paths, ambiguous = resolve_audio_files(records, args.audio_dir)
    missing = [row.file for row, path in zip(records, paths) if path is None]
    if missing or ambiguous:
        raise SystemExit(
            f"Cannot evaluate TFLite model: {len(missing)} audio file(s) missing, "
            f"{len(ambiguous)} ambiguous."
        )
    features = [
        prepare_waveform(path, config["sample_rate_hz"], config["clip_duration_seconds"])
        for path in paths
        if path is not None
    ]

    if args.split == "test":
        # Compare model inputs only; test labels and scores are not used for tuning.
        train_records = read_manifest(args.train_csv)
        train_paths, train_ambiguous = resolve_audio_files(train_records, args.audio_dir)
        train_missing = [row.file for row, path in zip(train_records, train_paths) if path is None]
        if train_missing or train_ambiguous:
            raise SystemExit(
                "Cannot verify train/test audio separation: "
                f"{len(train_missing)} training files missing, {len(train_ambiguous)} ambiguous."
            )
        train_fingerprints: dict[str, list[str]] = {}
        for row, path in zip(train_records, train_paths):
            if path is not None:
                waveform = prepare_waveform(
                    path, config["sample_rate_hz"], config["clip_duration_seconds"]
                )
                train_fingerprints.setdefault(waveform_fingerprint(waveform), []).append(row.file)
        overlaps = [
            {"test_file": row.file, "training_files": train_fingerprints[fingerprint]}
            for row, waveform in zip(records, features)
            if (fingerprint := waveform_fingerprint(waveform)) in train_fingerprints
        ]
        if overlaps:
            raise SystemExit(
                "Test evaluation stopped: prepared test waveforms exactly match training "
                f"waveforms in {len(overlaps)} row(s). Examples: " + json.dumps(overlaps[:5])
            )

    import tensorflow as tf

    interpreter = tf.lite.Interpreter(model_path=str(args.model))
    interpreter.allocate_tensors()
    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]
    input_scale, input_zero = input_detail["quantization"]
    output_scale, output_zero = output_detail["quantization"]
    if input_detail["dtype"] != np.int8 or output_detail["dtype"] != np.int8:
        raise SystemExit("Expected a fully quantized int8 TFLite model.")
    if input_scale == 0 or output_scale == 0:
        raise SystemExit("TFLite tensor quantization parameters are missing.")

    qmin, qmax = np.iinfo(np.int8).min, np.iinfo(np.int8).max
    quantized = [
        np.clip(np.rint(waveform / input_scale + input_zero), qmin, qmax)
        .astype(np.int8)[np.newaxis, ...]
        for waveform in features
    ]
    for sample in quantized[: min(3, len(quantized))]:
        interpreter.set_tensor(input_detail["index"], sample)
        interpreter.invoke()

    probabilities: list[float] = []
    timings_ms: list[float] = []
    for sample in quantized:
        start = time.perf_counter()
        interpreter.set_tensor(input_detail["index"], sample)
        interpreter.invoke()
        quantized_output = interpreter.get_tensor(output_detail["index"])
        timings_ms.append((time.perf_counter() - start) * 1000.0)
        probability = (float(quantized_output.reshape(-1)[0]) - output_zero) * output_scale
        probabilities.append(float(np.clip(probability, 0.0, 1.0)))

    labels = np.asarray([row.label for row in records], dtype=np.int32)
    scores = np.asarray(probabilities, dtype=np.float32)
    results = calculate_metrics(labels, scores, config.get("threshold", 0.5))
    timings = np.asarray(timings_ms, dtype=np.float64)
    results["inference_time"] = {
        "mean_ms_per_clip": float(np.mean(timings)),
        "median_ms_per_clip": float(np.median(timings)),
        "p95_ms_per_clip": float(np.percentile(timings, 95)),
        "timed_clip_count": int(timings.size),
        "measurement": "host TFLite CPU invoke plus tensor copy; excludes WAV loading and quantization",
    }
    results["model_format"] = "fully quantized int8 TFLite"
    results["data_split"] = (
        "held-out test CSV; do not use these results to select or tune the model"
        if args.split == "test"
        else "stratified validation split from training CSV"
    )
    save_evaluation_artifacts(
        results,
        labels,
        (scores >= config.get("threshold", 0.5)).astype(np.int32),
        args.output_dir / f"metrics_{args.split}_int8.json",
        args.reports_dir / f"confusion_matrix_{args.split}_int8.png",
    )
    print(json.dumps(results, indent=2))
    print(f"Saved metrics: {args.output_dir / f'metrics_{args.split}_int8.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
