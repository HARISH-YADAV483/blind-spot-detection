#!/usr/bin/env python3
"""Inspect both CSV manifests and check whether referenced WAVs are available."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from horn_ml.manifest import canonical_recording_id, manifest_summary, read_manifest  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", type=Path, default=ROOT / "hornbase_train.csv")
    parser.add_argument("--test-csv", type=Path, default=ROOT / "hornbase_test.csv")
    parser.add_argument("--audio-dir", type=Path, default=ROOT)
    parser.add_argument("--report", type=Path, default=ROOT / "reports" / "dataset_audit.json")
    args = parser.parse_args()

    train = read_manifest(args.train_csv)
    test = read_manifest(args.test_csv)
    train_summary = manifest_summary(args.train_csv, args.audio_dir)
    test_summary = manifest_summary(args.test_csv, args.audio_dir)
    train_names = {record.file for record in train}
    test_names = {record.file for record in test}
    train_by_id = defaultdict(list)
    test_by_id = defaultdict(list)
    for row in train:
        train_by_id[canonical_recording_id(row.file)].append(row)
    for row in test:
        test_by_id[canonical_recording_id(row.file)].append(row)
    shared_ids = sorted(train_by_id.keys() & test_by_id.keys())
    report = {
        "dataset_format": "CSV manifests referencing external audio files",
        "audio_representation_in_csv": False,
        "train": train_summary,
        "test": test_summary,
        "exact_filename_overlap_train_test": sorted(train_names & test_names),
        "exact_filename_overlap_count": len(train_names & test_names),
        "potential_shared_recording_ids": [
            {
                "id": key,
                "train_files": sorted(row.file for row in train_by_id[key]),
                "test_files": sorted(row.file for row in test_by_id[key]),
                "labels_match": {
                    train_row.label == test_row.label
                    for train_row in train_by_id[key]
                    for test_row in test_by_id[key]
                } == {True},
            }
            for key in shared_ids
        ],
        "potential_shared_recording_id_count": len(shared_ids),
        "notes": [
            "CSV rows contain filenames and labels; they do not contain waveforms or pre-extracted acoustic features.",
            "The test manifest is inspected for data quality only. It is not used by the training script.",
            "A terminal underscore is ignored for the potential shared-recording check and train/validation grouping; this naming similarity does not prove the WAV contents are identical.",
        ],
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"Training rows: {train_summary['row_count']}")
    print(f"Training labels: {train_summary['label_counts']}")
    print(f"Test rows: {test_summary['row_count']}")
    print(f"Test labels: {test_summary['label_counts']}")
    print(f"Train/test exact filename overlap: {len(train_names & test_names)}")
    print(f"Potential train/test base-name matches (underscore variant): {len(shared_ids)}")
    print(
        "Audio files found: "
        f"train {train_summary['audio_files_found']}/{train_summary['row_count']}, "
        f"test {test_summary['audio_files_found']}/{test_summary['row_count']}"
    )
    print(f"Audit saved to: {args.report}")
    if train_summary["audio_files_missing"] or test_summary["audio_files_missing"]:
        print("Audio is required to train or evaluate a waveform model.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
