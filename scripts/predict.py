#!/usr/bin/env python3
"""Predict Horn / Not Horn for a single PCM WAV file."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from horn_ml.audio import prepare_waveform  # noqa: E402
from horn_ml.manifest import ID_TO_LABEL  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, help="path to an uncompressed PCM WAV file")
    parser.add_argument("--model", type=Path, default=ROOT / "artifacts" / "horn_classifier.keras")
    parser.add_argument("--config", type=Path, default=ROOT / "artifacts" / "preprocessing.json")
    args = parser.parse_args()

    if not args.audio.is_file():
        raise SystemExit(f"Audio file not found: {args.audio}")
    if not args.model.is_file() or not args.config.is_file():
        raise SystemExit("Model/config not found. Run scripts/train.py successfully first.")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    waveform = prepare_waveform(args.audio, config["sample_rate_hz"], config["clip_duration_seconds"])

    import tensorflow as tf

    model = tf.keras.models.load_model(args.model)
    probability = float(np.asarray(model(waveform[np.newaxis, ...], training=False)).reshape(-1)[0])
    label_id = int(probability >= config.get("threshold", 0.5))
    print(json.dumps({
        "file": str(args.audio),
        "prediction": ID_TO_LABEL[label_id],
        "horn_probability": probability,
        "threshold": config.get("threshold", 0.5),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
