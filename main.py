"""Główny program konsolowy (CLI) do treningu, ewaluacji i predykcji."""

import argparse
from PIL import Image

from models.CNN import ConvolutionNet
from models.FCN import FCN
from models.Mini_ResNet import ResidualBlock, ResNet18
from src.config import (
    BATCH_SIZE,
    CIFAR10_CLASSES,
    EPOCHS,
    LEARNING_RATE,
)
from src.dataset import get_dataloaders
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
    parser.add_argument("--mode", choices=["train", "eval", "predict"], required=True, help="Tryb działania")
    parser.add_argument("--model", choices=["cnn", "fcn", "resnet", "all"], default="cnn", help="Wybór architektury")
    parser.add_argument("--image", type=str, help="Ścieżka do zdjęcia (wymagane w trybie predict)")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    args = parser.parse_args()

    print(f"Wybrano tryb: {args.mode}, model: {args.model}")
    if args.mode == "predict" and not args.image:
        parser.error("W trybie 'predict' należy podać --image <ścieżka>")

    train_loader, val_loader, test_loader = get_dataloaders()
    model_names = (
        ["cnn", "fcn", "resnet"]
        if args.model == "all"
        else [args.model]
    )

    for model_name in model_names:
        model = create_model(model_name)

        if args.mode == "train":
            model, _ = train_model(
                model,
                train_loader,
                val_loader,
                model_name,
                epochs=args.epochs,
                learning_rate=args.learning_rate,
                batch_size=BATCH_SIZE,
            )

        if args.mode in ("train", "eval"):
            test_model(model, test_loader, model_name)

        if args.mode == "predict":
            image = Image.open(args.image).convert("RGB")
            predicted_index = predict(
                model,
                image,
                model_name=model_name,
            )
            print(
                f"Przewidziana klasa: "
                f"{CIFAR10_CLASSES[predicted_index]} "
                f"(indeks {predicted_index})"
            )


if __name__ == "__main__":
    main()
