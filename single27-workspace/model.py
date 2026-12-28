"""The frozen 17,561-parameter single27 Keras model and scoring helpers."""

import numpy as np
import tensorflow as tf

from settings import BATCH, CLASSES, PARAMETERS, SEED, WINDOW


def build_model():
    tf.keras.utils.set_random_seed(SEED)
    layers = tf.keras.layers
    glorot = tf.keras.initializers.GlorotUniform

    inputs = layers.Input((WINDOW, 1), name="pcg")
    x = layers.Conv1D(16, 27, strides=2, padding="same", activation="tanh",
                      kernel_initializer=glorot(SEED + 1), name="first_k27")(inputs)
    x = layers.MaxPooling1D(2, name="pool1")(x)
    x = layers.Conv1D(12, 15, padding="same", activation="tanh",
                      kernel_initializer=glorot(SEED + 10), name="conv2")(x)
    x = layers.MaxPooling1D(4, name="pool2")(x)
    x = layers.Conv1D(8, 21, padding="same", activation="tanh",
                      kernel_initializer=glorot(SEED + 11), name="conv3")(x)
    x = layers.MaxPooling1D(4, name="pool3")(x)
    x = layers.Flatten(name="flatten")(x)
    x = layers.Dense(48, activation="tanh", kernel_initializer=glorot(SEED + 12), name="fc")(x)
    outputs = layers.Dense(len(CLASSES), activation="softmax",
                           kernel_initializer=glorot(SEED + 13), name="out")(x)
    model = tf.keras.Model(inputs, outputs, name="single27")
    if model.count_params() != PARAMETERS:
        raise RuntimeError("single27 parameter count changed")
    return model


def predictor(model):
    @tf.function(input_signature=[tf.TensorSpec((None, WINDOW, 1), tf.float32)])
    def forward(x):
        return model(x, training=False)

    def predict(windows):
        probabilities = np.concatenate([forward(windows[i:i + BATCH, :, None]).numpy()
                                        for i in range(0, len(windows), BATCH)])
        if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-5):
            raise RuntimeError("Invalid single27 probabilities")
        return probabilities

    return predict


def metrics(labels, scores):
    size = len(CLASSES)
    matrix = np.zeros((size, size), dtype=int)
    np.add.at(matrix, (labels, scores.argmax(axis=1)), 1)
    correct = matrix.diagonal()
    counts = matrix.sum(axis=1)
    denominator = counts + matrix.sum(axis=0)
    f1 = np.divide(2 * correct, denominator, out=np.zeros(size), where=denominator > 0)
    recall = np.divide(correct, counts, out=np.zeros(size), where=counts > 0)
    return {"accuracy": float(correct.sum() / len(labels)), "macro_f1": float(f1.mean()),
            "recall": dict(zip(CLASSES, recall.tolist(), strict=True)), "confusion": matrix.tolist()}
