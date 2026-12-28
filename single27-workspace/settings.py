"""The seed 42, fold 0 profile used by the ESP32-S3 demo."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CLASSES = ("AS", "MS", "MR", "MVP", "N")
SOURCE_HZ = 8000
MODEL_HZ = 1000
WINDOW = 2 * MODEL_HZ
SEED = 42
FOLD = 0
BATCH = 32
EPOCHS = 100
LEARNING_RATE = 0.001
NOISE_MAX = 0.08
PARAMETERS = 17_561
CONDITIONS = ("clean", "randstart", "snr7", "randstart_snr7", "hum")

with (ROOT / "reference/split.csv").open(encoding="utf-8", newline="") as file:
    RECORDINGS = tuple(csv.DictReader(file))
