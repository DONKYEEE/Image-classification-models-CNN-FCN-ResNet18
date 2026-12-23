"""Pełna sieć konwolucyjna"""

import numpy as np
import torch
import torch.nn as nn
from torchvision import datasets
from torchvision import transforms
from torch.utils.data.sampler import SubsetRandomSampler

class FCN(nn.Module):

    """4 wartswy konwolucji"""

    def __init__(self, num_classes = 10):
        
        super().__init__()

        self.layers = nn.Sequential(

            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # Blok 2: (B, 32, 16, 16) -> (B, 64, 8, 8)
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # Blok 3: (B, 64, 8, 8) -> (B, 128, 4, 4)
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=0.2),
            nn.MaxPool2d(2, 2),
        )

        #klasyfikator jako wartswa konwolucyjn a z avgPooling

        self.classifer = nn.Sequential(
            nn.Conv2d(128, num_classes, kernel_size=1),
            nn.AdaptiveAvgPool2d((1,1)),
        )

        # self.upsample = nn.ConvTranspose2d(
        #     in_channels=num_classes,
        #     out_channels=num_classes,
        #     kernel_size=4,
        #     stride = 4
        # )
    def forward(self, x: torch.Tensor):

        x = self.layers(x)
        x = self.classifer(x)
        return x.flatten(1)
    



