"""Klasyfikacja obrazu/ów, również tych nie widzianych"""

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from src.config import DEVICE, MODEL_SAVE_DIR


def predict(model: torch.nn.Module,image,model_name: str, tensor_normalized: bool = False):
    """Zwraca indeks przewidzianej klasy dla obrazu PIL lub tensora."""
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
        predicted_class = outputs.argmax(dim=1).item()

    return predicted_class


