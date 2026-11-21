#!/usr/bin/env python3
"""Portable exact-layer reproduction of Hassan's Urdu ResNet18-CRNN recognizer.

Upstream: https://github.com/hassan-mhrq/Urdu_OCR_Project_R/blob/main/src/model.py
Original source copyright (c) 2026 Mohammad Hassan, MIT license. See
third_party_licenses/HASSAN_URDU_CRNN_MIT.txt

This implementation removes a torchvision import dependency for Termux while
preserving the original registered layer names, shapes, strides and weights.
Only checkpoint *state_dict* is used. No arbitrary serialized Python loading.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def conv3x3(in_channels: int, out_channels: int, stride=1):
    return nn.Conv2d(in_channels, out_channels, kernel_size=3,
                     stride=stride, padding=1, bias=False)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes: int, planes: int, stride=1, downsample=None):
        super().__init__()
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            residual = self.downsample(x)
        out = self.relu(out + residual)
        return out


def make_layer(inplanes: int, planes: int, blocks: int, stride=1):
    downsample = None
    if stride != 1 or inplanes != planes:
        downsample = nn.Sequential(
            nn.Conv2d(inplanes, planes, 1, stride=stride, bias=False),
            nn.BatchNorm2d(planes)
        )
    layers = [BasicBlock(inplanes, planes, stride=stride, downsample=downsample)]
    layers += [BasicBlock(planes, planes) for _ in range(blocks - 1)]
    return nn.Sequential(*layers)


class EnhancedUrduCRNN(nn.Module):
    """Matches author's exact torch module keys including backbone.4/5."""

    def __init__(self, vocab_size: int = 145, hidden_size: int = 256,
                 dropout_p: float = 0.2):
        super().__init__()
        # Original torchvision ResNet18 stem, but conv1 is grayscale stride=(2,1).
        # Original ResNet18 layer2 BasicBlock[0] conv1 and downsample strides
        # both explicitly changed to (2,1); layer1 has stride 1.
        self.backbone = nn.Sequential(
            nn.Conv2d(1, 64, 7, stride=(2, 1), padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            make_layer(64, 64, blocks=2, stride=1),
            make_layer(64, 128, blocks=2, stride=(2, 1))
        )
        self.conv_bridge = nn.Sequential(
            nn.Conv2d(128, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Dropout2d(p=dropout_p),
            nn.Conv2d(256, 512, 3, padding=1, bias=False),
            nn.BatchNorm2d(512), nn.ReLU(inplace=True)
        )
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, None))
        self.rnn = nn.LSTM(input_size=512, hidden_size=hidden_size,
                           bidirectional=True, num_layers=2, batch_first=False)
        self.embedding = nn.Linear(hidden_size * 2, vocab_size)

    def forward(self, x):
        features = self.backbone(x)
        features = self.conv_bridge(features)
        features = self.adaptive_pool(features)
        features = features.squeeze(2).permute(2, 0, 1)
        features, _ = self.rnn(features)
        return F.log_softmax(self.embedding(features), dim=2)
