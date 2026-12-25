"""Skrypt uruchamiający w jednej pętli trening, testowanie i generowanie wykresów dla wszystkich modeli."""

import json
import torch

from main import create_model
from src.config import EPOCHS, RESULTS_DIR, SEED
from src.dataset import get_dataloaders
from src.plots import generate_plots
from src.train import test_model, train_model


# Lista eksperymentów do uruchomienia w jednej pętli.
# Możesz dowolnie dopisywać lub modyfikować zestawy hiperparametrów.
EXPERIMENTS = [
    # --- CNN ---
    {"model": "cnn", "lr": 1e-3, "batch_size": 64, "epochs": EPOCHS, "run_name": "cnn_lr1e-3_bs64"},
    {"model": "cnn", "lr": 5e-4, "batch_size": 64, "epochs": EPOCHS, "run_name": "cnn_lr5e-4_bs64"},

    # --- FCN ---
    {"model": "fcn", "lr": 1e-3, "batch_size": 64, "epochs": EPOCHS, "run_name": "fcn_lr1e-3_bs64"},
    {"model": "fcn", "lr": 5e-4, "batch_size": 128, "epochs": EPOCHS, "run_name": "fcn_lr5e-4_bs128"},

    # --- Mini-ResNet ---
    {"model": "resnet", "lr": 1e-3, "batch_size": 64, "epochs": EPOCHS, "run_name": "resnet_lr1e-3_bs64"},
    {"model": "resnet", "lr": 5e-4, "batch_size": 128, "epochs": EPOCHS, "run_name": "resnet_lr5e-4_bs128"},
]


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_all() -> None:
    loaders_cache: dict[int, tuple] = {}
    summary: list[dict] = []

    for idx, cfg in enumerate(EXPERIMENTS, start=1):
        model_type = cfg["model"]
        lr = cfg["lr"]
        batch_size = cfg["batch_size"]
        epochs = cfg["epochs"]
        run_name = cfg["run_name"]

        print(f"\n{'=' * 60}")
        print(f"[{idx}/{len(EXPERIMENTS)}] Start: {run_name} (model={model_type}, lr={lr}, bs={batch_size})")
        print(f"{'=' * 60}")

        if batch_size not in loaders_cache:
            loaders_cache[batch_size] = get_dataloaders(batch_size=batch_size)
        train_loader, val_loader, test_loader = loaders_cache[batch_size]

        set_seed(SEED)
        model = create_model(model_type)

        model, history = train_model(
            model,
            train_loader,
            val_loader,
            model_name=run_name,
            epochs=epochs,
            learning_rate=lr,
            batch_size=batch_size,
        )

        test_loss, test_accuracy = test_model(model, test_loader, model_name=run_name)

        summary.append({
            "run_name": run_name,
            "model": model_type,
            "learning_rate": lr,
            "batch_size": batch_size,
            "best_epoch": history["best_epoch"],
            "stopped_epoch": history["stopped_epoch"],
            "best_val_loss": round(history["best_val_loss"], 4),
            "best_val_accuracy": round(history["best_val_accuracy"], 4),
            "test_loss": round(test_loss, 4),
            "test_accuracy": round(test_accuracy, 4),
            "training_time_seconds": round(history["training_time_seconds"], 2),
        })

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = RESULTS_DIR / "experiments_summary.json"
    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print(f"\n{'=' * 60}")
    print("PODSUMOWANIE WSZYSTKICH EKSPERYMENTÓW:")
    print(f"{'Run name':<24} {'Val Acc':>10} {'Test Acc':>10} {'Best Ep':>8} {'Czas (s)':>10}")
    for row in summary:
        print(
            f"{row['run_name']:<24} "
            f"{row['best_val_accuracy']:>9.2%} "
            f"{row['test_accuracy']:>9.2%} "
            f"{row['best_epoch']:>8d} "
            f"{row['training_time_seconds']:>10.1f}"
        )
    print(f"\nZapisano podsumowanie: {summary_path}")

    print("\nGenerowanie wykresów...")
    generate_plots([row["run_name"] for row in summary])


if __name__ == "__main__":
    run_all()
