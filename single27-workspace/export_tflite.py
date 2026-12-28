"""Calibrate single27 on the fit split and export an ESP32-compatible INT8 model."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")

import numpy as np
from scipy.signal import firwin
import tensorflow as tf
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

from model import build_model, metrics, predictor
from preprocess import load_inputs, normalize, split_indices
from settings import CLASSES, FOLD, MODEL_HZ, ROOT, SEED, SOURCE_HZ, WINDOW

OPS = {"CONV_2D", "FULLY_CONNECTED", "MAX_POOL_2D", "RESHAPE", "SOFTMAX", "TANH"}


def convert(model, fit):
    @tf.function(input_signature=[tf.TensorSpec((1, WINDOW, 1), tf.float32, name="pcg")])
    def forward(x):
        return model(x, training=False)

    def representative():
        for window in fit:
            yield [window[None, :, None]]

    graph = convert_variables_to_constants_v2(forward.get_concrete_function())
    converter = tf.lite.TFLiteConverter.from_concrete_functions([graph])
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    return converter.convert()


def board_windows():
    pcm = np.fromfile(ROOT / "esp32/main/sample.pcm", dtype="<i2").astype(np.int64)
    ratio = SOURCE_HZ // MODEL_HZ
    taps = np.rint((1 << 30) * firwin(161, 1 / ratio, window=("kaiser", 5.0))).astype(np.int64)
    samples = np.resize(pcm, 10 * SOURCE_HZ + len(taps) // 2)
    filtered = np.convolve(samples, taps, mode="full")[len(taps) // 2::ratio].astype(np.float64)
    return normalize(np.stack([filtered[i * MODEL_HZ:i * MODEL_HZ + WINDOW] for i in range(9)]))


def input_digest(codes):
    value = 2166136261
    for byte in codes.tobytes():
        value = ((value ^ byte) * 16777619) & 0xffffffff
    return f"{value:08x}"


def architecture(model):
    # Keras uses process-local IDs when serializing shared dtype policies.
    def without_ids(item):
        item.pop("shared_object_id", None)
        return item

    return json.loads(json.dumps(model.get_config()), object_hook=without_ids)


def export(inputs, checkpoint, output):
    if output.exists():
        raise FileExistsError(output)
    data = load_inputs(inputs)
    split = split_indices()
    fit, test = split["fit"], split["test"]
    model = tf.keras.models.load_model(checkpoint, compile=False)
    if architecture(model) != architecture(build_model()):
        raise ValueError("Checkpoint does not match the frozen single27 model definition")
    binary = convert(model, data["clean"][fit])

    resolver = tf.lite.experimental.OpResolverType.BUILTIN_REF
    runtime = tf.lite.Interpreter(model_content=binary, num_threads=1, experimental_op_resolver_type=resolver)
    runtime.allocate_tensors()
    source, dest = runtime.get_input_details()[0], runtime.get_output_details()[0]
    scale, zero = source["quantization"]
    ops = {op["op_name"] for op in runtime._get_ops_details()}
    if (tuple(source["shape"]) != (1, WINDOW, 1) or tuple(dest["shape"]) != (1, len(CLASSES))
            or source["dtype"] != np.int8 or dest["dtype"] != np.int8 or scale <= 0
            or dest["quantization"] != (1 / 256, -128) or not ops <= OPS):
        raise ValueError("Converted model is incompatible with the ESP32 firmware")

    def invoke(window):
        codes = (np.rint(window / scale) + zero).clip(-128, 127).astype(np.int8)
        runtime.set_tensor(source["index"], codes[None, :, None])
        runtime.invoke()
        return codes, runtime.get_tensor(dest["index"])[0]

    expected = predictor(model)(data["clean"][test])
    quantized = np.stack([invoke(window)[1] for window in data["clean"][test]])
    labels = data["labels"][test]
    fp32, int8 = metrics(labels, expected), metrics(labels, quantized)
    before = np.diag(fp32["confusion"])
    after = np.diag(int8["confusion"])
    if int8["macro_f1"] < fp32["macro_f1"] - 0.02 or np.any(after < before - 1):
        raise ValueError("INT8 failed the holdout gate: Macro F1 loss > 2 pp or more than one lost hit in a class")

    golden = []
    for second, window in enumerate(board_windows(), start=2):
        codes, scores = invoke(window)
        golden.append({"end": second * SOURCE_HZ, "input_hash": input_digest(codes),
                       "reference_kernel_output": scores.tolist()})
    agreement = int(np.count_nonzero(expected.argmax(axis=1) == quantized.argmax(axis=1)))
    report = {"seed": SEED, "fold": FOLD, "tflite_bytes": len(binary), "class_order": CLASSES,
              "input_quantization": source["quantization"], "output_quantization": dest["quantization"],
              "keras_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
              "tflite_sha256": hashlib.sha256(binary).hexdigest(), "tensorflow": tf.__version__,
              "calibration_windows": len(fit), "holdout_windows": len(test), "holdout_agreement": agreement,
              "fp32": fp32, "int8": int8, "ops": sorted(ops), "golden": golden}

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "export"
        stage.mkdir()
        (stage / "single27.tflite").write_bytes(binary)
        (stage / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        stage.rename(output)
    print(f'{len(binary):,} bytes, {agreement}/{len(test)} matching classes, INT8 Macro F1 {int8["macro_f1"]:.2%} → {output}')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path, help="new directory for the TFLite model and verification report")
    args = parser.parse_args()
    export(args.inputs, args.checkpoint, args.output)
