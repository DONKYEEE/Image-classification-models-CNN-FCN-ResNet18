"""Generowanie wymaganych wykresów i macierzy pomyłek z zapisanych wyników JSON/NPZ."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.config import CIFAR10_CLASSES, RESULTS_DIR
from src.evaluate import compute_confusion_matrix, compute_metrics


def _load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def _plot_loss(history: dict, run_name: str, out_dir: Path) -> Path:
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, history["train_loss"], marker="o", markersize=4, label="Train loss")
    ax.plot(epochs, history["val_loss"], marker="s", markersize=4, label="Validation loss")

    best_epoch = history.get("best_epoch")
    if best_epoch:
        ax.axvline(best_epoch, color="gray", linestyle="--", alpha=0.7, label=f"Best epoch ({best_epoch})")

    ax.set_title(f"Wartość funkcji straty vs. liczba epok ({run_name})")
    ax.set_xlabel("Epoka")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    plt.tight_layout()

    out_path = out_dir / f"{run_name}_loss.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _plot_train_accuracy(history: dict, run_name: str, out_dir: Path) -> Path:
    epochs = range(1, len(history["train_accuracy"]) + 1)
    train_acc_pct = [acc * 100.0 for acc in history["train_accuracy"]]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_acc_pct, marker="o", markersize=4, color="#1f77b4", label="Train accuracy")

    ax.set_title(f"Train accuracy vs. liczba epok ({run_name})")
    ax.set_xlabel("Epoka")
    ax.set_ylabel("Train accuracy (%)")
    ax.set_ylim(0, 100)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    plt.tight_layout()

    out_path = out_dir / f"{run_name}_train_accuracy.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _plot_val_accuracy(history: dict, run_name: str, out_dir: Path) -> Path:
    epochs = range(1, len(history["val_accuracy"]) + 1)
    val_acc_pct = [acc * 100.0 for acc in history["val_accuracy"]]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, val_acc_pct, marker="s", markersize=4, color="#2e7d32", label="Validation accuracy")

    best_epoch = history.get("best_epoch")
    if best_epoch:
        ax.axvline(best_epoch, color="gray", linestyle="--", alpha=0.7, label=f"Best epoch ({best_epoch})")

    ax.set_title(f"Validation accuracy vs. liczba epok ({run_name})")
    ax.set_xlabel("Epoka")
    ax.set_ylabel("Validation accuracy (%)")
    ax.set_ylim(0, 100)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    plt.tight_layout()

    out_path = out_dir / f"{run_name}_val_accuracy.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _plot_confusion_matrix(cm: np.ndarray, run_name: str, out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)

    num_classes = len(CIFAR10_CLASSES)
    ax.set_xticks(range(num_classes))
    ax.set_yticks(range(num_classes))
    ax.set_xticklabels(CIFAR10_CLASSES, rotation=45, ha="right")
    ax.set_yticklabels(CIFAR10_CLASSES)

    threshold = cm.max() / 2.0 if cm.size else 0.0
    for i in range(num_classes):
        for j in range(num_classes):
            color = "white" if cm[i, j] > threshold else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=8)

    ax.set_title(f"Macierz pomyłek – zbiór testowy ({run_name})")
    ax.set_ylabel("Klasa rzeczywista")
    ax.set_xlabel("Klasa przewidziana")
    plt.tight_layout()

    out_path = out_dir / f"{run_name}_confusion_matrix.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _plot_per_class_metrics(metrics: dict, run_name: str, out_dir: Path) -> Path:
    x = np.arange(len(CIFAR10_CLASSES))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width, metrics["precision"] * 100.0, width, label="Precision")
    ax.bar(x, metrics["recall"] * 100.0, width, label="Recall")
    ax.bar(x + width, metrics["f1"] * 100.0, width, label="F1-score")

    ax.set_title(f"Precision, Recall i F1 po klasach ({run_name}, acc={metrics['accuracy']:.2%})")
    ax.set_xticks(x)
    ax.set_xticklabels(CIFAR10_CLASSES, rotation=30, ha="right")
    ax.set_ylabel("Wartość (%)")
    ax.set_ylim(0, 100)
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax.legend()
    plt.tight_layout()

    out_path = out_dir / f"{run_name}_per_class_metrics.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _plot_comparison(histories: dict[str, dict], out_dir: Path) -> list[Path]:
    saved = []
    if len(histories) < 2:
        return saved

    fig_acc, ax_acc = plt.subplots(figsize=(9, 5))
    fig_loss, ax_loss = plt.subplots(figsize=(9, 5))

    for run_name, history in histories.items():
        epochs = range(1, len(history["val_accuracy"]) + 1)
        ax_acc.plot(epochs, [v * 100.0 for v in history["val_accuracy"]], marker="o", markersize=3, label=run_name)
        ax_loss.plot(epochs, history["val_loss"], marker="o", markersize=3, label=run_name)

    ax_acc.set_title("Porównanie validation accuracy")
    ax_acc.set_xlabel("Epoka")
    ax_acc.set_ylabel("Validation accuracy (%)")
    ax_acc.set_ylim(0, 100)
    ax_acc.grid(True, linestyle=":", alpha=0.6)
    ax_acc.legend()
    fig_acc.tight_layout()
    acc_path = out_dir / "comparison_val_accuracy.png"
    fig_acc.savefig(acc_path, dpi=150)
    plt.close(fig_acc)
    saved.append(acc_path)

    ax_loss.set_title("Porównanie validation loss")
    ax_loss.set_xlabel("Epoka")
    ax_loss.set_ylabel("Validation loss")
    ax_loss.grid(True, linestyle=":", alpha=0.6)
    ax_loss.legend()
    fig_loss.tight_layout()
    loss_path = out_dir / "comparison_val_loss.png"
    fig_loss.savefig(loss_path, dpi=150)
    plt.close(fig_loss)
    saved.append(loss_path)

    return saved


def generate_plots(run_names: list[str] | None = None) -> list[Path]:
    """Tworzy wykresy dla wskazanych lub wszystkich zapisanych uruchomień w RESULTS_DIR."""
    plots_dir = RESULTS_DIR / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    if run_names:
        history_files = [RESULTS_DIR / f"{name}_history.json" for name in run_names]
        history_files = [p for p in history_files if p.exists()]
    else:
        history_files = sorted(RESULTS_DIR.glob("*_history.json"))

    if not history_files:
        print(f"Brak plików *_history.json w {RESULTS_DIR}.")
        return []

    generated: list[Path] = []
    histories: dict[str, dict] = {}

    for history_file in history_files:
        run_name = history_file.name.removesuffix("_history.json")
        history = _load_json(history_file)
        histories[run_name] = history

        generated.append(_plot_loss(history, run_name, plots_dir))
        generated.append(_plot_train_accuracy(history, run_name, plots_dir))
        generated.append(_plot_val_accuracy(history, run_name, plots_dir))

        preds_path = RESULTS_DIR / f"{run_name}_test_predictions.npz"
        if preds_path.exists():
            data = np.load(preds_path)
            cm = compute_confusion_matrix(data["y_true"], data["y_pred"], num_classes=len(CIFAR10_CLASSES))
            metrics = compute_metrics(cm)
            generated.append(_plot_confusion_matrix(cm, run_name, plots_dir))
            generated.append(_plot_per_class_metrics(metrics, run_name, plots_dir))

    generated.extend(_plot_comparison(histories, plots_dir))

    for path in generated:
        print(f"Zapisano wykres: {path}")
    return generated


if __name__ == "__main__":
    generate_plots()
