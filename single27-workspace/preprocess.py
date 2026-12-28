"""Turn the frozen Yaseen WAV cohort into 1 kHz single27 training and test inputs."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile
import wave

import numpy as np
from scipy.signal import resample_poly

from settings import CLASSES, CONDITIONS, MODEL_HZ, RECORDINGS, SOURCE_HZ, WINDOW


def read_pcm(path):
    with wave.open(str(path), "rb") as audio:
        if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (SOURCE_HZ, 1, 2):
            raise ValueError(f"{path}: expected 8 kHz mono 16-bit PCM")
        frames = audio.getnframes()
        pcm = audio.readframes(frames)
    if not frames or len(pcm) != 2 * frames:
        raise ValueError(f"{path}: empty or truncated WAV")
    return np.frombuffer(pcm, dtype="<i2").astype(np.float64) / 32768.0


def normalize(windows):
    low = windows.min(axis=-1, keepdims=True)
    width = windows.max(axis=-1, keepdims=True) - low
    scaled = np.divide(windows - low, width, out=np.full_like(windows, 0.5), where=width > 0)
    return (scaled * 2 - 1).astype(np.float32)


def snr7_noise(windows, noise):
    power = np.mean(windows.astype(np.float64) ** 2, axis=1, keepdims=True)
    return noise * np.sqrt(power / np.mean(noise ** 2, axis=1, keepdims=True)) * 10.0 ** (-7.0 / 20.0)


def prepare(wav_root):
    ids = np.array([row["recording_id"] for row in RECORDINGS])
    labels = np.array([CLASSES.index(row["class"]) for row in RECORDINGS])
    for label in CLASSES:
        actual = {path.stem for path in (wav_root / label).glob("*.wav")}
        if actual != set(ids[labels == CLASSES.index(label)]):
            raise ValueError(f"{wav_root / label}: WAV inventory differs from the frozen Yaseen split")
    signals = [resample_poly(read_pcm(wav_root / row["class"] / f'{row["recording_id"]}.wav'),
                             1, SOURCE_HZ // MODEL_HZ) for row in RECORDINGS]
    raw = np.zeros((len(signals), max(WINDOW, max(map(len, signals)))), dtype=np.float64)
    span = np.array([max(0, len(signal) - WINDOW) for signal in signals])
    rng = np.random.default_rng(1234)
    start = np.array([rng.integers(0, end + 1) if end else 0 for end in span])
    for row, signal in zip(raw, signals, strict=True):
        row[:len(signal)] = signal

    clean = normalize(raw[:, :WINDOW])
    randstart = normalize(raw[np.arange(len(raw))[:, None], start[:, None] + np.arange(WINDOW)])
    noise = np.random.default_rng(2026111501).standard_normal(clean.shape).astype(np.float32).astype(np.float64)
    # The two archived conditions cast at different points in the summation.
    snr7 = clean + snr7_noise(clean, noise).astype(np.float32)
    randstart_snr7 = (randstart + snr7_noise(randstart, noise)).astype(np.float32)
    time = np.arange(WINDOW) / MODEL_HZ
    harmonic = sum(np.sin(2 * np.pi * 50.0 * k * time) / k for k in (1, 2, 3))
    return dict(raw=raw, span=span, recording_ids=ids, labels=labels, clean=clean, randstart=randstart,
                snr7=snr7, randstart_snr7=randstart_snr7,
                hum=clean + (0.05 * harmonic).astype(np.float32))


def split_indices():
    return {group: np.array(sorted((i for i, row in enumerate(RECORDINGS) if row["split"] == group),
                                   key=lambda i: int(RECORDINGS[i]["order"])))
            for group in ("fit", "monitor", "test")}


def load_inputs(path):
    with np.load(path, allow_pickle=False) as file:
        data = {key: file[key] for key in ("raw", "span", "recording_ids", "labels", *CONDITIONS)}
    ids = [row["recording_id"] for row in RECORDINGS]
    labels = [CLASSES.index(row["class"]) for row in RECORDINGS]
    if not (np.array_equal(data["recording_ids"], ids) and np.array_equal(data["labels"], labels)):
        raise ValueError("Input rows do not match reference/split.csv")
    raw, span = data["raw"], data["span"]
    if (raw.ndim != 2 or raw.shape[0] != len(ids) or not np.isfinite(raw).all()
            or span.shape != (len(ids),) or span.dtype.kind not in "iu"
            or np.any(span < 0) or np.any(span + WINDOW > raw.shape[1])):
        raise ValueError("Invalid raw signals or crop bounds")
    for key in CONDITIONS:
        windows = data[key]
        if windows.shape != (len(ids), WINDOW) or windows.dtype != np.float32 or not np.isfinite(windows).all():
            raise ValueError(f"Invalid model inputs for {key}")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav_root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = prepare(args.wav_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, suffix=".npz", delete=False) as file:
        temp = Path(file.name)
    try:
        np.savez_compressed(temp, **data)
        temp.replace(args.output)
    finally:
        temp.unlink(missing_ok=True)
    print(f'{len(data["labels"])} recordings → {args.output}')
