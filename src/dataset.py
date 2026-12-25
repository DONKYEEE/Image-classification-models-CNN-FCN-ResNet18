"""Wczytywanie zbioru CIFAR-10 oraz podział na zbiory treningowy, walidacyjny i testowy."""

import torch
from torch.utils.data import DataLoader, random_split
import torchvision
import torchvision.transforms as transforms

from src.config import BATCH_SIZE, DATA_DIR, SEED, VAL_SPLIT


def get_dataloaders(batch_size: int = BATCH_SIZE):
    
    """Zwraca DataLoadery: (train_loader, val_loader, test_loader)"""

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    full_trainset = torchvision.datasets.CIFAR10(
        root=str(DATA_DIR), train=True, download=True, transform=transform
    )
    testset = torchvision.datasets.CIFAR10(
        root=str(DATA_DIR), train=False, download=True, transform=transform
    )

    val_size = int(len(full_trainset) * VAL_SPLIT)
    train_size = len(full_trainset) - val_size

    generator = torch.Generator().manual_seed(SEED)
    trainset, valset = random_split(full_trainset, [train_size, val_size], generator=generator)

    train_loader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(valset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=0)

    return train_loader, val_loader, test_loader
