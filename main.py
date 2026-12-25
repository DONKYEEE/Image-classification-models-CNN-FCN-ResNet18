"""Główny program konsolowy (CLI) do treningu, ewaluacji i predykcji."""

import argparse
import torch
from PIL import Image

from models.CNN import ConvolutionNet
from models.FCN import FCN
from models.Mini_ResNet import ResidualBlock, ResNet18
from src.config import (
    BATCH_SIZE,
    CIFAR10_CLASSES,
    EPOCHS,
    LEARNING_RATE,
    SEED,
)
from src.dataset import get_dataloaders
from src.plots import generate_plots
from src.predict import predict
from src.train import test_model, train_model


def create_model(model_name):
    if model_name == "cnn":
        return ConvolutionNet(num_classes=len(CIFAR10_CLASSES))
    if model_name == "fcn":
        return FCN(num_classes=len(CIFAR10_CLASSES))
    if model_name == "resnet":
        return ResNet18(
            block=ResidualBlock,
            layers=[2, 2, 2, 2],
            num_classes=len(CIFAR10_CLASSES),
        )
    raise ValueError(f"Nieznany model: {model_name}")


def main():
    parser = argparse.ArgumentParser(description="Klasyfikacja obrazów CIFAR-10 (CNN, FCN, Mini-ResNet)")
    parser.add_argument("--mode", choices=["train", "eval", "predict", "plot"], required=True, help="Tryb działania")
    parser.add_argument("--model", choices=["cnn", "fcn", "resnet", "all"], default="cnn", help="Wybór architektury")
    parser.add_argument("--run-name", type=str, default=None, help="Własna nazwa zapisu wag/wyników (np. cnn_lr5e-4_bs128)")
    parser.add_argument("--image", type=str, help="Ścieżka do zdjęcia (wymagane w trybie predict)")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()

    print(f"Wybrano tryb: {args.mode}, model: {args.model}")
    if args.mode == "predict" and not args.image:
        parser.error("W trybie 'predict' należy podać --image <ścieżka>")

    if args.mode == "plot":
        run_names = [args.run_name] if args.run_name else (None if args.model == "all" else [args.model])
        generate_plots(run_names)
        return

    if args.run_name and args.model == "all":
        parser.error("--run-name można podać tylko dla pojedynczego modelu (nie dla --model all)")

    train_loader, val_loader, test_loader = get_dataloaders(batch_size=args.batch_size)
    model_names = (
        ["cnn", "fcn", "resnet"]
        if args.model == "all"
        else [args.model]
    )

    for model_name in model_names:
        save_name = args.run_name or model_name
        torch.manual_seed(SEED)
        model = create_model(model_name)

        if args.mode == "train":
            model, _ = train_model(
                model,
                train_loader,
                val_loader,
                save_name,
                epochs=args.epochs,
                learning_rate=args.learning_rate,
                batch_size=args.batch_size,
            )

        if args.mode in ("train", "eval"):
            test_model(model, test_loader, save_name)

        if args.mode == "predict":
            image = Image.open(args.image).convert("RGB")
            predicted_index = predict(
                model,
                image,
                model_name=save_name,
            )
            print(
                f"Przewidziana klasa: "
                f"{CIFAR10_CLASSES[predicted_index]} "
                f"(indeks {predicted_index})"
            )


if __name__ == "__main__":
    main()
