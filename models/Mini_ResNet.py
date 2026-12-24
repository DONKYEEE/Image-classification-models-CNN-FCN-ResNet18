"""Mini-ResNet"""

import numpy as np
import torch
import torch.nn as nn
from torchvision import datasets
from torchvision import transforms
from torch.utils.data.sampler import SubsetRandomSampler


class ResidualBlock(nn.Module):

        """RestNet block for 'skipping'"""
        
        def __init__(self, in_channels, out_channels, kernel_size = 3, stride = 1, downsample = None):
            super(ResidualBlock, self).__init__()
            
            self.conv1 = nn.Sequential(
                            nn.Conv2d(in_channels, out_channels, kernel_size = kernel_size, stride = stride, padding = 1),
                            nn.BatchNorm2d(out_channels),
                            nn.ReLU())
            
            self.conv2 = nn.Sequential(
                            nn.Conv2d(out_channels, out_channels, kernel_size = kernel_size, stride = 1, padding = 1),
                            nn.BatchNorm2d(out_channels))
            
            self.downsample = downsample
            self.relu = nn.ReLU()
            self.out_channels = out_channels

        def forward(self, x: torch.Tensor):
            
            # Copy of the original (low resolution) image
            residual = x

            # Passing image through a ResidualBlock [ F(X) ]
            out = self.conv1(x)
            out = self.conv2(out)

            if self.downsample:
                residual = self.downsample(x)

            # Combine 2 outputs [ F(x) + x ]
            out += residual
            out = self.relu(out)
            return out

class ResNet18(nn.Module):
        
        def __init__(self, block, layers, num_classes = 10):
            super(ResNet18, self).__init__()
            self.in_channels = 64

            self.conv1 = nn.Sequential(
                nn.Conv2d(in_channels=3, out_channels=64, kernel_size=3, stride = 1, padding=1),
                nn.BatchNorm2d(num_features=64),
                nn.ReLU(inplace=True)
            )

            # self.maxpool = nn.MaxPool2d(kernel_size = 3, stride = 2, padding = 1)
            self.layer0 = self._make_layer(block, 64, layers[0], stride = 1)
            self.layer1 = self._make_layer(block, 128, layers[1], stride = 2)
            self.layer2 = self._make_layer(block, 256, layers[2], stride = 2)
            self.layer3 = self._make_layer(block, 512, layers[3], stride = 2)
            self.avgpool = nn.AdaptiveAvgPool2d((1,1))
            self.fc = nn.Linear(512, num_classes)

        def _make_layer(self, block, out_channels, num_blocks, stride):

            downsample = None
            if stride != 1 or self.in_channels != out_channels:

                 downsample = nn.Sequential(
                      nn.Conv2d(in_channels= self.in_channels, out_channels= out_channels, kernel_size=1, stride=stride),
                      nn.BatchNorm2d(out_channels)
                 )

            layers = []
            layers.append(block(self.in_channels, out_channels, stride=stride, downsample=downsample))
            self.in_channels = out_channels
            for _ in range(1, num_blocks):
                 layers.append(block(self.in_channels, out_channels))

            return nn.Sequential(*layers)
            
        def forward(self, x: torch.Tensor):
            x = self.conv1(x)
            # x = self.maxpool(x)
            x = self.layer0(x)
            x = self.layer1(x)
            x = self.layer2(x)
            x = self.layer3(x)
            x = self.avgpool(x)
            x = x.view(x.size(0),-1)
            x = self.fc(x)

            return x
