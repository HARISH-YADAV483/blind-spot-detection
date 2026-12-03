#!/usr/bin/env python3
"""Export a full-integer int8 TFLite model using training-only calibration audio."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from horn_ml.audio import prepare_waveform  # noqa: E402
from horn_ml.manifest import read_manifest, resolve_audio_files  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", type=Path, default=ROOT / "hornbase_train.csv")
    parser.add_argument("--audio-dir", type=Path, default=ROOT)
    parser.add_argument("--model", type=Path, default=ROOT / "artifacts" / "horn_classifier.keras")
    parser.add_argument("--config", type=Path, default=ROOT / "artifacts" / "preprocessing.json")
    parser.add_argument("--split-info", type=Path, default=ROOT / "artifacts" / "training_split.json")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "horn_classifier_int8.tflite")
    parser.add_argument("--calibration-samples", type=int, default=100)
    args = parser.parse_args()

    for required in (args.model, args.config, args.split_info):
        if not required.is_file():
            raise SystemExit(f"Required training artifact not found: {required}")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    split_info = json.loads(args.split_info.read_text(encoding="utf-8"))
    fit_names = set(split_info["train_files"])
    records = [row for row in read_manifest(args.train_csv) if row.file in fit_names]
    if len(records) != len(fit_names):
        raise SystemExit("Training split does not match the current training manifest.")
    if not records:
        raise SystemExit("No training rows available for TFLite representative calibration.")
    records = records[: max(1, args.calibration_samples)]
    paths, ambiguous = resolve_audio_files(records, args.audio_dir)
    missing = [row.file for row, path in zip(records, paths) if path is None]
    if missing or ambiguous:
        raise SystemExit(f"Calibration audio unavailable: {len(missing)} missing, {len(ambiguous)} ambiguous")
    representatives = [
        prepare_waveform(path, config["sample_rate_hz"], config["clip_duration_seconds"])
        for path in paths
        if path is not None
    ]

    import tensorflow as tf

    model = tf.keras.models.load_model(args.model)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]

    def representative_dataset():
        for waveform in representatives:
            yield [waveform[np.newaxis, ...].astype(np.float32)]

    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    model_content = converter.convert()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(model_content)

    interpreter = tf.lite.Interpreter(model_content=model_content)
    interpreter.allocate_tensors()
    details = {
        "model_path": str(args.output),
        "size_bytes": len(model_content),
        "input": interpreter.get_input_details()[0],
        "output": interpreter.get_output_details()[0],
        "representative_training_samples": len(representatives),
        "calibration_source": "training partition only; excludes validation and test rows",
        "deployment_note": "Confirm operator support, arena memory, latency, and accuracy on the target ESP32-S3 before deployment.",
    }
    for key in ("input", "output"):
        tensor = details[key]
        details[key] = {
            "name": tensor["name"],
            "shape": tensor["shape"].tolist(),
            "dtype": str(tensor["dtype"]),
            "quantization": [float(tensor["quantization"][0]), int(tensor["quantization"][1])],
        }
    report = args.output.with_suffix(".json")
    report.write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.output} ({len(model_content)} bytes)")
    print(f"Export details: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
