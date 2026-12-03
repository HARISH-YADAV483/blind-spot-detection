"""PCM WAV decoding and deterministic raw-waveform preparation."""

from __future__ import annotations

import hashlib
import wave
from pathlib import Path

import numpy as np


def read_pcm_wav(path: Path) -> tuple[np.ndarray, int]:
    """Read uncompressed 8/16/24/32-bit PCM WAV as mono float32 in [-1, 1]."""
    try:
        with wave.open(str(path), "rb") as wav:
            channels = wav.getnchannels()
            sample_width = wav.getsampwidth()
            sample_rate = wav.getframerate()
            frame_count = wav.getnframes()
            compression = wav.getcomptype()
            raw = wav.readframes(frame_count)
    except (wave.Error, EOFError) as error:
        raise ValueError(f"cannot decode WAV {path}: {error}") from error

    if compression != "NONE":
        raise ValueError(f"{path}: only uncompressed PCM WAV is supported")
    if channels < 1 or sample_rate < 1 or frame_count < 1:
        raise ValueError(f"{path}: WAV has invalid channel, rate, or frame count")

    if sample_width == 1:
        samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sample_width == 2:
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sample_width == 3:
        octets = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        integers = octets[:, 0] | (octets[:, 1] << 8) | (octets[:, 2] << 16)
        integers = np.where(integers & 0x800000, integers - 0x1000000, integers)
        samples = integers.astype(np.float32) / 8388608.0
    elif sample_width == 4:
        samples = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"{path}: unsupported PCM sample width {sample_width} bytes")

    if samples.size != frame_count * channels:
        raise ValueError(f"{path}: incomplete or malformed PCM data")
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return samples.astype(np.float32, copy=False), sample_rate


def prepare_waveform(
    path: Path,
    target_sample_rate: int = 16_000,
    clip_duration_seconds: float = 1.0,
) -> np.ndarray:
    """Return a fixed-size raw waveform shaped (samples, 1).

    Channels are averaged to mono; resampling is linear interpolation; short
    clips are zero-padded at the end; long clips are center-cropped. Values keep
    their recorded amplitude and are not peak-normalized.
    """
    if target_sample_rate <= 0 or clip_duration_seconds <= 0:
        raise ValueError("sample rate and clip duration must be positive")
    samples, source_rate = read_pcm_wav(path)

    if source_rate != target_sample_rate:
        target_length = max(1, round(samples.size * target_sample_rate / source_rate))
        source_positions = np.arange(samples.size, dtype=np.float64) / source_rate
        target_positions = np.arange(target_length, dtype=np.float64) / target_sample_rate
        samples = np.interp(target_positions, source_positions, samples).astype(np.float32)

    fixed_length = int(round(target_sample_rate * clip_duration_seconds))
    if fixed_length < 1:
        raise ValueError("clip duration is shorter than one sample")
    if samples.size > fixed_length:
        start = (samples.size - fixed_length) // 2
        samples = samples[start : start + fixed_length]
    elif samples.size < fixed_length:
        samples = np.pad(samples, (0, fixed_length - samples.size))

    return samples.reshape(fixed_length, 1).astype(np.float32, copy=False)


def waveform_fingerprint(waveform: np.ndarray) -> str:
    """Hash the exact prepared model input for duplicate/leakage checks."""
    canonical = np.ascontiguousarray(waveform, dtype="<f4")
    return hashlib.sha256(canonical.tobytes()).hexdigest()
