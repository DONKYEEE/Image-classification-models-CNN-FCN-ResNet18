"""Przykładowe uruchomienie testu"""


from models.CNN import ConvolutionNet
from src.dataset import get_dataloaders
from src.train import train_model
from src.config import EPOCHS, LEARNING_RATE

train_loader, val_loader, test_loader = get_dataloaders()

model = ConvolutionNet(num_classes=10)
train_model(
    model,
    train_loader,
    val_loader,
    model_name="cnn",
    epochs=EPOCHS,
    learning_rate=LEARNING_RATE,
)