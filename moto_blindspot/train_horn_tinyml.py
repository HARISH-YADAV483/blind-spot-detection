import glob
import math
import os
import numpy as np
import tensorflow as tf
from scipy.io import wavfile
from scipy.signal import butter, resample_poly, sosfilt

FS = 16000
WIN_LEN = 16000
HOP_LEN = 4000
CLASSES = ["wind", "engine", "horn"]
DATASET_DIR = r"D:\moto_blindspot\dataset"
OUT_TFLITE = r"D:\moto_blindspot\horn_1dcnn_int8.tflite"
OUT_HEADER = r"D:\moto_blindspot\horn_model_data.h"


def bandpass_filter(sig, fs=FS):
    sos = butter(4, [350, 3500], btype="bandpass", fs=fs, output="sos")
    return sosfilt(sos, sig).astype(np.float32)


def load_wav_16k(path):
    sr, data = wavfile.read(path)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if data.dtype == np.int16:
        data = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        data = data.astype(np.float32) / 2147483648.0
    else:
        data = data.astype(np.float32)

    if sr != FS:
        g = math.gcd(sr, FS)
        data = resample_poly(data, FS // g, sr // g).astype(np.float32)
    return bandpass_filter(data, FS)


def extract_mfcc(window):
    stft = tf.signal.stft(window, frame_length=512, frame_step=256, fft_length=512)
    mag = tf.abs(stft)
    mel_weights = tf.signal.linear_to_mel_weight_matrix(
        num_mel_bins=32,
        num_spectrogram_bins=257,
        sample_rate=FS,
        lower_edge_hertz=350.0,
        upper_edge_hertz=3500.0,
    )
    mel_spec = tf.matmul(tf.square(mag), mel_weights)
    log_mel = tf.math.log(mel_spec + 1e-6)
    mfcc = tf.signal.mfccs_from_log_mel_spectrograms(log_mel)[..., :13]
    return mfcc.numpy().astype(np.float32)


def build_dataset():
    splits = {"train": ([], []), "val": ([], []), "test": ([], [])}

    for label_idx, cls in enumerate(CLASSES):
        files = sorted(glob.glob(os.path.join(DATASET_DIR, cls, "*.wav")))
        if not files:
            raise FileNotFoundError(f"No WAV files found in {os.path.join(DATASET_DIR, cls)}")

        n = len(files)
        n_train = max(1, int(0.70 * n))
        n_val = max(1, int(0.15 * n))
        file_groups = {
            "train": files[:n_train],
            "val": files[n_train:n_train + n_val],
            "test": files[n_train + n_val:] or files[-1:],
        }

        for split_name, file_list in file_groups.items():
            for fpath in file_list:
                sig = load_wav_16k(fpath)
                for start in range(0, len(sig) - WIN_LEN + 1, HOP_LEN):
                    mfcc = extract_mfcc(sig[start:start + WIN_LEN])
                    splits[split_name][0].append(mfcc)
                    splits[split_name][1].append(label_idx)

    return {k: (np.array(v[0]), np.array(v[1], dtype=np.int32)) for k, v in splits.items()}


def build_1d_cnn(input_shape):
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=input_shape),
        tf.keras.layers.Conv1D(16, kernel_size=3, padding="same", activation="relu"),
        tf.keras.layers.MaxPooling1D(pool_size=2),
        tf.keras.layers.Conv1D(32, kernel_size=3, padding="same", activation="relu"),
        tf.keras.layers.GlobalAveragePooling1D(),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(len(CLASSES), activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def export_int8_header(model, x_rep):
    def rep_gen():
        for i in range(min(200, len(x_rep))):
            yield [x_rep[i:i + 1]]

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = rep_gen
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    tflite_bytes = converter.convert()

    with open(OUT_TFLITE, "wb") as f:
        f.write(tflite_bytes)

    with open(OUT_HEADER, "w") as f:
        f.write("#pragma once\n#include <stdint.h>\n\n")
        f.write(f"const unsigned int horn_model_len = {len(tflite_bytes)};\n")
        f.write("alignas(16) const uint8_t horn_model_data[] = {\n  ")
        hex_vals = [f"0x{b:02x}" for b in tflite_bytes]
        for idx, h in enumerate(hex_vals):
            f.write(h + (", " if idx < len(hex_vals) - 1 else ""))
            if (idx + 1) % 16 == 0:
                f.write("\n  ")
        f.write("\n};\n")


def main():
    data = build_dataset()
    x_train, y_train = data["train"]
    x_val, y_val = data["val"]
    x_test, y_test = data["test"]

    model = build_1d_cnn(x_train.shape[1:])
    model.fit(x_train, y_train, validation_data=(x_val, y_val), epochs=25, batch_size=32)

    _, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test Accuracy: {test_acc * 100.0:.2f}%")

    export_int8_header(model, x_train)
    print(f"Exported INT8 model to {OUT_HEADER}")


if __name__ == "__main__":
    main()