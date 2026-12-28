"""Train and evaluate single27 on the fixed seed 42, fold 0 recordings."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "4")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")

import numpy as np
import tensorflow as tf

from model import build_model, metrics, predictor
from preprocess import load_inputs, normalize, split_indices
from settings import BATCH, CLASSES, CONDITIONS, EPOCHS, FOLD, LEARNING_RATE, NOISE_MAX, SEED, WINDOW


def batches(data, fit, epochs):
    one_hot = np.eye(len(CLASSES), dtype=np.float32)[data["labels"]]
    for epoch in range(epochs):
        order = np.random.default_rng(np.random.SeedSequence([SEED, epoch, 101])).permutation(fit)
        for batch, start in enumerate(range(0, len(order), BATCH)):
            ids = order[start:start + BATCH]
            crop_rng = np.random.default_rng(np.random.SeedSequence([SEED, epoch, batch, 303]))
            offset = crop_rng.integers(0, data["span"][ids] + 1)
            windows = normalize(data["raw"][ids[:, None], offset[:, None] + np.arange(WINDOW)])
            noise_rng = np.random.default_rng(np.random.SeedSequence([SEED, epoch, batch, 202]))
            sigma = np.float32(noise_rng.uniform(0, NOISE_MAX))
            noise = noise_rng.standard_normal(windows.shape, dtype=np.float32)
            yield (windows + sigma * noise)[..., None], one_hot[ids]


def train(inputs, output, epochs):
    if output.exists():
        raise FileExistsError(output)
    tf.config.experimental.enable_tensor_float_32_execution(False)
    tf.config.experimental.enable_op_determinism()
    for device in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(device, True)
    data = load_inputs(inputs)
    split = split_indices()
    fit, monitor, test = (split[group] for group in ("fit", "monitor", "test"))
    labels = data["labels"]
    steps = (len(fit) + BATCH - 1) // BATCH
    signature = (tf.TensorSpec((None, WINDOW, 1), tf.float32),
                 tf.TensorSpec((None, len(CLASSES)), tf.float32))
    dataset = tf.data.Dataset.from_generator(lambda: batches(data, fit, epochs), output_signature=signature)
    options = tf.data.Options()
    options.threading.private_threadpool_size = 2
    options.deterministic = True
    dataset = dataset.apply(tf.data.experimental.assert_cardinality(steps * epochs)).with_options(options).prefetch(1)

    model = build_model()
    model.compile(optimizer=tf.keras.optimizers.Adam(LEARNING_RATE), loss="categorical_crossentropy", jit_compile=False)
    predict = predictor(model)
    history = []

    def monitor_epoch(batch, logs):
        if (batch + 1) % steps == 0:
            row = metrics(labels[monitor], predict(data["clean"][monitor]))
            epoch = len(history) + 1
            history.append({"epoch": epoch, "running_loss": float(logs["loss"]), "monitor_macro_f1": row["macro_f1"]})
            print(f'Epoch {epoch}/{epochs}  monitor Macro F1 {row["macro_f1"]:.2%}', flush=True)

    model.fit(dataset, epochs=1, shuffle=False, verbose=0,
              callbacks=[tf.keras.callbacks.LambdaCallback(on_train_batch_end=monitor_epoch)])
    updates = int(model.optimizer.iterations.numpy())
    if updates != steps * epochs or len(history) != epochs:
        raise RuntimeError("Incomplete single27 training run")
    scores = np.stack([predict(data[name][test]) for name in CONDITIONS])
    test_metrics = {name: metrics(labels[test], values) for name, values in zip(CONDITIONS, scores, strict=True)}
    report = {"seed": SEED, "fold": FOLD, "class_order": CLASSES, "epochs": epochs, "updates": updates,
              "fit_monitor_test": [len(fit), len(monitor), len(test)], "parameters": model.count_params(),
              "history": history, "test": test_metrics}

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "training"
        stage.mkdir()
        checkpoint = stage / "single27.keras"
        model.save(checkpoint)
        reloaded = tf.keras.models.load_model(checkpoint, compile=False)
        np.testing.assert_allclose(predictor(reloaded)(data["clean"][test]), scores[0], rtol=0, atol=1e-6)
        (stage / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        stage.rename(output)
    print(f'Clean test Macro F1 {test_metrics["clean"]["macro_f1"]:.2%} → {output}')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path, help="new directory for the checkpoint and metrics")
    parser.add_argument("--smoke", action="store_true", help="run two epochs to check the pipeline")
    args = parser.parse_args()
    train(args.inputs, args.output, 2 if args.smoke else EPOCHS)
