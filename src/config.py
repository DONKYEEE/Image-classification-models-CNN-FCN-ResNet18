"""Wspólna konfiguracja i hiperparametry dla wszystkich modeli."""

from pathlib import Path
import torch

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_SAVE_DIR = BASE_DIR / "model_save"
RESULTS_DIR = BASE_DIR / "results"

SEED = 42
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
EPOCHS = 25
EARLY_STOPPING_PATIENCE = 5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

VAL_SPLIT = 0.15  # 42 500 train, 7 500 val, 10 000 test

CIFAR10_CLASSES = ("plane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck",)
NUM_CLASSES = len(CIFAR10_CLASSES)