"""Small 1D-CNN suitable for later full-integer TFLite conversion."""

from __future__ import annotations


def build_model(sample_count: int):
    """Build a compact raw-waveform binary classifier (TensorFlow required)."""
    import tensorflow as tf

    inputs = tf.keras.Input(shape=(sample_count, 1), name="waveform")
    x = tf.keras.layers.Conv1D(8, 11, strides=4, padding="same", activation="relu")(inputs)
    x = tf.keras.layers.MaxPooling1D(pool_size=2)(x)
    x = tf.keras.layers.Conv1D(16, 7, strides=2, padding="same", activation="relu")(x)
    x = tf.keras.layers.MaxPooling1D(pool_size=2)(x)
    x = tf.keras.layers.Conv1D(24, 5, padding="same", activation="relu")(x)
    x = tf.keras.layers.GlobalAveragePooling1D()(x)
    x = tf.keras.layers.Dense(16, activation="relu")(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="horn_probability")(x)
    model = tf.keras.Model(inputs, outputs, name="horn_1d_cnn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=[tf.keras.metrics.BinaryAccuracy(name="accuracy")],
    )
    return model
