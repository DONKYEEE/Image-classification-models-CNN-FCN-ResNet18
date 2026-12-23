from models.CNN import ConvolutionNet
from src.config import CIFAR10_CLASSES, DEVICE
from src.dataset import get_dataloaders

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import torch.nn.functional as F

from src.train import train_model,train_one_epoch,evaluate_model

train_loader, val_loader, test_loader = get_dataloaders()

images, labels = next(iter(train_loader))
images = images.to(DEVICE)
labels = labels.to(DEVICE)

# model = ConvolutionNet(num_classes=len(CIFAR10_CLASSES)).to(DEVICE)
# outputs = model(images)

# print("Wejście:", images.shape)
# print("Wyjście:", outputs.shape)
# print("Etykiety:", labels.shape)

model = ConvolutionNet(num_classes=len(CIFAR10_CLASSES)).to(DEVICE)
loss_function = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# optimizer.zero_grad()
# outputs = model(images)
# loss = loss_function(outputs, labels)

# loss.backward()
# optimizer.step()

# print("Loss:", loss.item())

# for name, parameter in model.named_parameters():
#     if parameter.grad is None:
#         print("Brak gradientu:", name)
#     elif torch.isnan(parameter.grad).any():
#         print("Niepoprawny gradient:", name)


for epoch in range(201):
    optimizer.zero_grad()
    outputs = model(images.to(DEVICE))
    loss = loss_function(outputs, labels.to(DEVICE))

    loss.backward()
    optimizer.step()

    if epoch % 10 == 0:
        accuracy = (
            outputs.argmax(dim=1) ==
            labels.to(DEVICE)
        ).float().mean()

        print(epoch, loss.item(), accuracy.item())