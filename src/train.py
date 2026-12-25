"""Trening, walidacja i test sieci oraz zapis wag i historii (training_loss, training_accuracy, eval_loss, eval_accuracy)"""

import json
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
import time

from src.config import (
    BATCH_SIZE,
    CIFAR10_CLASSES,
    DEVICE,
    EARLY_STOPPING_PATIENCE,
    MODEL_SAVE_DIR,
    RESULTS_DIR,
    SEED,
)
from src.evaluate import compute_confusion_matrix, compute_metrics


def train_one_epoch(model, train_loader, loss_function, optimizer, batch_size):

    """Wykonuje jedną epokę treningową i zwraca loss oraz accuracy."""
    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss = loss_function(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += images.size(0)

    return total_loss / total, correct / total


def evaluate_model(model, data_loader, loss_function, batch_size):
    """Oblicza loss i accuracy bez wykonywania uczenia."""
    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0
    y_true = []
    y_pred = []

    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = loss_function(outputs, labels)

            predictions = outputs.argmax(dim=1)
            total_loss += loss.item() * images.size(0)
            correct += (predictions == labels).sum().item()
            total += images.size(0)

            y_true.extend(labels.cpu().tolist())
            y_pred.extend(predictions.cpu().tolist())

    y_true_array = np.asarray(y_true, dtype=np.int64)
    y_pred_array = np.asarray(y_pred, dtype=np.int64)

    return total_loss / total, correct / total, y_true_array, y_pred_array


def train_model(model, train_loader, val_loader, model_name, epochs, learning_rate, batch_size):
    """Trenuje model, zapisuje najlepsze wagi i historię."""
    model = model.to(DEVICE)
    loss_function = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    best_val_loss = float("inf")
    best_val_accuracy = 0.0
    best_epoch = 0
    epochs_without_improvement = 0
    history = {
        "model_name": model_name,
        "architecture": model.__class__.__name__,
        "seed": SEED,
        "device": DEVICE,
        "epochs_requested": epochs,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "optimizer": optimizer.__class__.__name__,
        "loss_function": loss_function.__class__.__name__,
        "early_stopping_patience": EARLY_STOPPING_PATIENCE,
        "train_size": len(train_loader.dataset),
        "val_size": len(val_loader.dataset),
        "train_loss": [],
        "val_loss": [],
        "train_accuracy": [],
        "val_accuracy": [],
    }

    MODEL_SAVE_DIR.mkdir(parents=True, exist_ok=True)
    weights_path = MODEL_SAVE_DIR / f"{model_name}.pth"

    start = time.time()
    for epoch in range(epochs):

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            loss_function,
            optimizer,
            batch_size
        )
        val_loss, val_accuracy, _, _ = evaluate_model(
            model,
            val_loader,
            loss_function,
            batch_size
        )

        end = time.time()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_accuracy = val_accuracy
            best_epoch = epoch + 1
            epochs_without_improvement = 0
            torch.save(model.state_dict(), weights_path)
        else:
            epochs_without_improvement += 1

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_accuracy"].append(train_accuracy)
        history["val_accuracy"].append(val_accuracy)

        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
            print(
                f"Wczesne zatrzymanie po "
                f"{epochs_without_improvement} epokach bez poprawy."
            )
            break

    training_time = end - start

    history["stopped_epoch"] = epoch + 1
    history["best_epoch"] = best_epoch
    history["best_val_loss"] = best_val_loss
    history["best_val_accuracy"] = best_val_accuracy
    history["early_stopped"] = epochs_without_improvement >= EARLY_STOPPING_PATIENCE
    history["training_time_seconds"] = training_time

    print(
          f"Epoka [{epoch + 1}/{epochs}] "
          f"- train loss: {train_loss:.4f}, "
          f"train acc: {train_accuracy:.4%}, "
          f"val loss: {val_loss:.4f}, "
          f"val acc: {val_accuracy:.4%}"
        )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    history_path = RESULTS_DIR / f"{model_name}_history.json"

    with open(history_path, "w", encoding="utf-8") as file:
        json.dump(history, file, indent=4)

        
    print(f"Zapisano wyniki: {history_path}")

    model.load_state_dict(
        torch.load(weights_path, map_location=DEVICE, weights_only=True)
    )

    _, _, val_y_true, val_y_pred = evaluate_model(
        model,
        val_loader,
        loss_function,
        batch_size = BATCH_SIZE
    )
    np.savez(
        RESULTS_DIR / f"{model_name}_val_predictions.npz",
        y_true=val_y_true,
        y_pred=val_y_pred,
    )

    print(f"Zapisano najlepsze wagi: {weights_path}")
    print(f"Zapisano historię: {history_path}")
    return model, history

def test_model(model, test_loader, model_name):
    """Wczytuje zapisane wagi, testuje model i wyświetla macierz pomyłek oraz metryki."""
    weights_path = MODEL_SAVE_DIR / f"{model_name}.pth"

    model.load_state_dict(
        torch.load(weights_path, map_location=DEVICE, weights_only=True)
    )
    model = model.to(DEVICE)

    test_loss, test_accuracy, y_true, y_pred = evaluate_model(
        model,
        test_loader,
        nn.CrossEntropyLoss(),
        batch_size=BATCH_SIZE,
    )

    cm = compute_confusion_matrix(y_true, y_pred, num_classes=len(CIFAR10_CLASSES))
    metrics = compute_metrics(cm)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    predictions_path = RESULTS_DIR / f"{model_name}_test_predictions.npz"
    np.savez(
        predictions_path,
        y_true=y_true,
        y_pred=y_pred,
    )

    per_class_metrics = {
        class_name: {
            "precision": float(metrics["precision"][i]),
            "recall": float(metrics["recall"][i]),
            "f1": float(metrics["f1"][i]),
        }
        for i, class_name in enumerate(CIFAR10_CLASSES)
    }

    test_results = {
        "model_name": model_name,
        "architecture": model.__class__.__name__,
        "test_size": len(test_loader.dataset),
        "test_loss": test_loss,
        "test_accuracy": test_accuracy,
        "loss_function": "CrossEntropyLoss",
        "device": DEVICE,
        "predictions_file": predictions_path.name,
        "confusion_matrix": cm.tolist(),
        "per_class_metrics": per_class_metrics,
    }
    test_results_path = RESULTS_DIR / f"{model_name}_test_results.json"

    with open(test_results_path, "w", encoding="utf-8") as file:
        json.dump(test_results, file, indent=4)

    print(f"\n=== Wyniki testu: {model_name} ===")
    print(f"Test loss: {test_loss:.4f} | Test accuracy: {test_accuracy:.4%}")
    print("\nMetryki dla poszczególnych klas:")
    print(f"{'Klasa':<10} {'Precision':>10} {'Recall':>10} {'F1':>10}")
    for i, class_name in enumerate(CIFAR10_CLASSES):
        print(
            f"{class_name:<10} "
            f"{metrics['precision'][i]:>10.4f} "
            f"{metrics['recall'][i]:>10.4f} "
            f"{metrics['f1'][i]:>10.4f}"
        )

    print("\nMacierz pomyłek (wiersze = prawda, kolumny = predykcja):")
    header = " " * 8 + " ".join(f"{c[:5]:>5}" for c in CIFAR10_CLASSES)
    print(header)
    for i, class_name in enumerate(CIFAR10_CLASSES):
        row = " ".join(f"{cm[i, j]:>5d}" for j in range(len(CIFAR10_CLASSES)))
        print(f"{class_name:<7} {row}")

    print(f"\nZapisano predykcje: {predictions_path}")
    print(f"Zapisano wyniki testowe: {test_results_path}")
    return test_loss, test_accuracy


