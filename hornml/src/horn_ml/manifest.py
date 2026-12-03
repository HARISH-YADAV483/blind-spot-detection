"""Read and validate the CSV manifests without treating filenames as audio."""

from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any


REQUIRED_COLUMNS = ("file", "class", "class number")
LABEL_TO_ID = {"not-horn": 0, "horn": 1}
ID_TO_LABEL = {value: key for key, value in LABEL_TO_ID.items()}


@dataclass(frozen=True)
class ManifestRow:
    file: str
    label: int
    label_name: str


def _validate_relative_file(value: str, row_number: int) -> str:
    name = value.strip().replace("\\", "/")
    path = Path(name)
    if not name or path.is_absolute() or ".." in path.parts:
        raise ValueError(f"row {row_number}: invalid relative audio path {value!r}")
    return name


def canonical_recording_id(file_name: str) -> str:
    """Return a conservative filename grouping key for a terminal '_' variant."""
    path = Path(file_name.replace("\\", "/"))
    return (path.stem.rstrip("_") + path.suffix).casefold()


def read_manifest(csv_path: Path) -> list[ManifestRow]:
    """Load a manifest and check that its text and numeric labels agree."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"manifest not found: {csv_path}")

    records: list[ManifestRow] = []
    with csv_path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        columns = tuple(reader.fieldnames or ())
        missing_columns = [column for column in REQUIRED_COLUMNS if column not in columns]
        if missing_columns:
            raise ValueError(
                f"{csv_path}: missing required column(s): {', '.join(missing_columns)}"
            )

        for row_number, raw in enumerate(reader, start=2):
            values = {key: (raw.get(key) or "").strip() for key in REQUIRED_COLUMNS}
            missing_values = [key for key, value in values.items() if not value]
            if missing_values:
                raise ValueError(
                    f"{csv_path}: row {row_number} has empty value(s): "
                    f"{', '.join(missing_values)}"
                )

            label_name = values["class"].lower()
            if label_name not in LABEL_TO_ID:
                raise ValueError(
                    f"{csv_path}: row {row_number} has unknown class {values['class']!r}; "
                    f"expected one of {sorted(LABEL_TO_ID)}"
                )
            try:
                numeric_label = int(values["class number"])
            except ValueError as error:
                raise ValueError(
                    f"{csv_path}: row {row_number} has non-integer class number "
                    f"{values['class number']!r}"
                ) from error

            label = LABEL_TO_ID[label_name]
            if numeric_label != label:
                raise ValueError(
                    f"{csv_path}: row {row_number} class {label_name!r} conflicts with "
                    f"class number {numeric_label}"
                )
            file_name = _validate_relative_file(values["file"], row_number)
            records.append(ManifestRow(file_name, label, label_name))

    if not records:
        raise ValueError(f"{csv_path}: manifest contains no data rows")
    return records


def resolve_audio_files(records: list[ManifestRow], audio_root: Path) -> tuple[list[Path | None], dict[str, list[str]]]:
    """Resolve manifest paths and basenames below an audio root.

    Direct relative paths take precedence. A basename fallback permits audio to
    be stored in class subfolders while retaining the supplied CSV filenames.
    Ambiguous basenames are reported instead of choosing an arbitrary file.
    """
    root = audio_root.expanduser().resolve()
    by_name: dict[str, list[Path]] = {}
    if root.is_dir():
        for path in root.rglob("*"):
            if path.is_file():
                by_name.setdefault(path.name.casefold(), []).append(path.resolve())

    resolved: list[Path | None] = []
    ambiguous: dict[str, list[str]] = {}
    for record in records:
        direct = (root / record.file).resolve()
        if direct.is_file() and direct.is_relative_to(root):
            resolved.append(direct)
            continue
        matches = by_name.get(Path(record.file).name.casefold(), [])
        if len(matches) == 1:
            resolved.append(matches[0])
        elif len(matches) > 1:
            resolved.append(None)
            ambiguous[record.file] = [str(path) for path in matches]
        else:
            resolved.append(None)
    return resolved, ambiguous


def manifest_summary(csv_path: Path, audio_root: Path) -> dict[str, Any]:
    """Summarize schema, labels, duplicates, and audio availability."""
    records = read_manifest(csv_path)
    resolved, ambiguous = resolve_audio_files(records, audio_root)
    counts = Counter(record.label_name for record in records)
    row_values = [(record.file, record.label_name, record.label) for record in records]
    file_counts = Counter(record.file for record in records)
    recording_counts = Counter(canonical_recording_id(record.file) for record in records)
    return {
        "path": str(csv_path),
        "row_count": len(records),
        "columns": list(REQUIRED_COLUMNS),
        "label_counts": dict(sorted(counts.items())),
        "missing_csv_values": 0,
        "missing_csv_values_by_column": {column: 0 for column in REQUIRED_COLUMNS},
        "label_mapping_consistent": True,
        "exact_duplicate_rows": len(row_values) - len(set(row_values)),
        "duplicate_file_entries": sum(count - 1 for count in file_counts.values() if count > 1),
        "terminal_underscore_alias_groups": sum(count > 1 for count in recording_counts.values()),
        "rows_in_terminal_underscore_alias_groups": sum(
            count for count in recording_counts.values() if count > 1
        ),
        "audio_files_found": sum(path is not None for path in resolved),
        "audio_files_missing": sum(
            path is None and record.file not in ambiguous
            for record, path in zip(records, resolved)
        ),
        "audio_rows_ambiguous": sum(record.file in ambiguous for record in records),
        "ambiguous_audio_names": ambiguous,
        "audio_root": str(audio_root),
    }
