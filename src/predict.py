"""Klasyfikacja obrazu/ów, również tych nie widzianych"""

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from src.config import CIFAR10_CLASSES, DEVICE, MODEL_SAVE_DIR


def predict(
    model: torch.nn.Module,
    image,
    model_name: str,
    tensor_normalized: bool = False,
    show: bool = True,
    top_k: int = 5,
):
    """Zwraca indeks przewidzianej klasy oraz opcjonalnie wyświetla zdjęcie i top-5 klas."""
    if isinstance(image, Image.Image):
        transform = transforms.Compose([
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])

        image_tensor = transform(image.convert("RGB")).unsqueeze(0)

    elif isinstance(image, torch.Tensor):
        image_tensor = image.detach().cpu()

        if image_tensor.ndim == 3:
            image_tensor = image_tensor.unsqueeze(0)

        if image_tensor.ndim != 4:
            raise ValueError(
                "Tensor obrazu musi mieć kształt [C,H,W] lub [N,C,H,W]."
            )

        if image_tensor.shape[1] != 3:
            raise ValueError(
                "Tensor obrazu musi mieć trzy kanały RGB: [N,3,H,W]."
            )

        image_tensor = image_tensor.float()

        if image_tensor.dtype.is_floating_point and image_tensor.max() > 1:
            image_tensor = image_tensor / 255.0

        if image_tensor.shape[2:] != (32, 32):
            image_tensor = F.interpolate(
                image_tensor,
                size=(32, 32),
                mode="bilinear",
                align_corners=False,
            )

        if not tensor_normalized:
            image_tensor = (image_tensor - 0.5) / 0.5
    else:
        raise TypeError("image musi być obiektem PIL.Image lub torch.Tensor.")

    weights_path = MODEL_SAVE_DIR / f"{model_name}.pth"
    model.load_state_dict(
        torch.load(weights_path, map_location=DEVICE, weights_only=True)
    )
    model.to(DEVICE)
    model.eval()

    image_tensor = image_tensor.to(DEVICE)

    with torch.no_grad():
        outputs = model(image_tensor)
        probs = F.softmax(outputs, dim=1)[0]
        predicted_class = int(probs.argmax().item())

    if show:
        k = min(top_k, probs.numel())
        top_probs, top_indices = torch.topk(probs, k=k)
        labels = [CIFAR10_CLASSES[idx] for idx in top_indices.tolist()]
        values = [p * 100.0 for p in top_probs.tolist()]

        print(f"Przewidziana klasa: {labels[0]} ({values[0]:.2f}%)")
        for rank, (label, prob) in enumerate(zip(labels, values), start=1):
            print(f"  {rank}. {label}: {prob:.2f}%")

        if isinstance(image, Image.Image):
            display_img = image.convert("RGB")
        else:
            display_img = (image_tensor[0].detach().cpu() * 0.5 + 0.5).clamp(0.0, 1.0)
            display_img = display_img.permute(1, 2, 0).numpy()

        fig, (ax_img, ax_bar) = plt.subplots(1, 2, figsize=(9, 4))

        ax_img.imshow(display_img)
        ax_img.set_title(f"Predykcja: {labels[0]} ({values[0]:.1f}%)")
        ax_img.axis("off")

        colors = ["#2e7d32"] + ["#607d8b"] * (k - 1)
        ax_bar.barh(labels, values, color=colors)
        ax_bar.invert_yaxis()  
        ax_bar.set_xlim(0, 100)
        ax_bar.set_xlabel("Prawdopodobieństwo (%)")
        ax_bar.set_title(f"Top {k} klas")

        for i, v in enumerate(values):
            ax_bar.text(min(v + 1.5, 95), i, f"{v:.1f}%", va="center", fontsize=9)

        plt.tight_layout()
        plt.show()

    return predicted_class


