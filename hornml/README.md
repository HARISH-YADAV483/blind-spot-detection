# Vehicle horn detection

This project contains a Python pipeline for binary **Horn / Not Horn** detection from WAV audio. The supplied CSV files are manifests, not audio: each row has a filename and two label columns. A raw-waveform 1D-CNN is implemented for when the referenced audio files are available. The pipeline never treats a filename as an acoustic feature.

## Dataset inspection

The supplied files were inspected in this workspace:

| File | Rows | `horn` | `not-horn` | Empty fields | Exact duplicate rows |
|---|---:|---:|---:|---:|---:|
| `hornbase_train.csv` | 756 | 378 | 378 | 0 | 0 |
| `hornbase_test.csv` | 324 | 162 | 162 | 0 | 0 |

Both files have the columns `file`, `class`, and `class number`. The text labels agree with the numeric labels (`horn` = 1, `not-horn` = 0). Exact filename overlap between the manifests is 0.

The folder currently has no referenced `.wav` files. The audit therefore finds 0/756 training audio files and 0/324 test audio files. Model training and performance evaluation cannot produce valid results until the audio is supplied.

There are also 93 train/test filename pairs that match after removing a terminal underscore (for example, `C_10_A_L_.wav` and `C_10_A_L.wav`); their labels agree. This is a possible related-recording or duplicate-content signal, not proof that the WAV contents are identical. The audit report preserves the pairs. Once WAVs are present, training groups identical prepared waveforms so they cannot cross the training/validation split, and test evaluation stops if any prepared test waveform exactly matches a training waveform.

Run the audit again after copying the audio:

```bash
python scripts/audit_dataset.py --audio-dir audio
```

The resolver searches recursively under `audio/` by the CSV filename. You can also put the WAVs directly in the project folder and use `--audio-dir .`.

## Install

The current workspace interpreter is Python 3.14. This project was run with a project-local Python 3.11 environment because the TensorFlow 2.21 macOS ARM wheel is available for that runtime. See the [TensorFlow installation guide](https://www.tensorflow.org/install/pip) for current platform details.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The included WAV reader supports uncompressed PCM WAV files with 8-, 16-, 24-, or 32-bit samples. Compressed WAV and other audio containers are not accepted implicitly.

## Dataset layout

Keep the CSV manifests at the project root and place audio under `audio/` (subfolders are allowed):

```text
horn ml/
├── hornbase_train.csv
├── hornbase_test.csv
└── audio/
    ├── C_10_A_L.wav
    └── ...
```

Each `file` value must resolve to one audio file. `class` must be `horn` or `not-horn`; `class number` must be 1 or 0 respectively. The training script reads only `hornbase_train.csv`. The test manifest is used only when the explicit final test evaluation command is run.

## Preprocessing and model

The model consumes raw mono waveform samples, so the audio files provide the representation the CSVs do not. The default configuration converts PCM to float amplitude, averages channels to mono, resamples to 16 kHz, and uses a fixed one-second window. Short audio is zero-padded at the end; long audio is center-cropped. Per-clip peak normalization is not applied. These choices are recorded in `artifacts/preprocessing.json` after training and can be changed through command-line options.

The compact 1D-CNN uses strided convolutions and pooling to limit its activation size. Training uses a stratified 80:20 split from the 756 training rows, with terminal-underscore filename variants grouped together to avoid splitting likely aliases across training and validation. Class weights are computed from the fitting partition. The test CSV is not loaded by training or used for tuning.

The one-second window and model are starting deployment settings, not verified properties of the missing recordings. Inspect the actual sample durations and validate the preprocessing using the training/validation data before freezing a model. The int8 export is provided for ESP32-S3/TensorFlow Lite Micro exploration; target memory, operator support, accuracy, and latency still need to be measured on the actual board.

## Commands

Run a dataset audit:

```bash
python scripts/audit_dataset.py --audio-dir audio
```

Train using only the training CSV. The default is a 20% stratified validation split and seed 42:

```bash
python scripts/train.py --audio-dir audio
```

Optional training settings:

```bash
python scripts/train.py \
  --audio-dir audio \
  --validation-fraction 0.2 \
  --seed 42 \
  --sample-rate 16000 \
  --clip-duration 1.0 \
  --epochs 60 \
  --batch-size 32
```

Evaluate the saved validation split during development:

```bash
python scripts/evaluate.py --split validation --audio-dir audio
```

After preprocessing and model choices are final, evaluate the held-out 324-row test set once. Do not use this result to choose epochs, thresholds, or preprocessing:

```bash
python scripts/evaluate.py --split test --audio-dir audio
```

Predict one WAV file:

```bash
python scripts/predict.py audio/C_10_A_L.wav
```

Export a fully quantized int8 TFLite model. Calibration uses samples from the fitting portion of the training CSV only:

```bash
python scripts/export_tflite.py --audio-dir audio
```

Evaluate the int8 TFLite model on validation or the held-out test set:

```bash
python scripts/evaluate_tflite.py --split validation --audio-dir audio
python scripts/evaluate_tflite.py --split test --audio-dir audio
```

## Outputs

After a successful training run:

- `artifacts/horn_classifier.keras` — trained Keras model.
- `artifacts/preprocessing.json` — model input and preprocessing configuration.
- `artifacts/training_split.json` — exact training/validation filenames and counts.
- `reports/planned_training_split.json` — repeatable split plan; written from the training manifest even when audio is unavailable.
- `reports/planned_preprocessing.json` — default input preparation choices, marked as a plan until a model is trained.
- `artifacts/training_history.json` — epoch history.
- `artifacts/metrics_validation.json` — validation accuracy, Horn precision/recall/F1, confusion matrix, and per-clip inference timing.
- `reports/training_loss.png` and `reports/confusion_matrix_validation.png` — plots.
- `artifacts/metrics_test.json` and `reports/confusion_matrix_test.png` — created only by the explicit test evaluation command.
- `artifacts/metrics_validation_int8.json` / `metrics_test_int8.json` and matching plots — INT8 TFLite evaluation.
- `artifacts/horn_classifier_int8.tflite` — created by the export command, with a companion `.json` describing tensor quantization.
- `reports/model_results.csv` — compact table in the requested result format.

`reports/dataset_audit.json` records the input data audit, and `reports/training_status.json` records the latest training run. The included host inference measurements are not ESP32-S3 hardware measurements.
