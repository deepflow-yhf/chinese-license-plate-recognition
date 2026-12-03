"""CRNN + CTC 车牌字符识别模型。"""
from __future__ import annotations

import torch
import torch.nn as nn

from .charset import NUM_CLASSES


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CRNN(nn.Module):
    """输入 (B, 1, 48, 192)，输出 (T, B, NUM_CLASSES) 的 CTC logits。"""

    def __init__(self, num_classes: int = NUM_CLASSES, hidden_size: int = 256, lstm_layers: int = 2):
        super().__init__()
        self.cnn = nn.Sequential(
            ConvBlock(1, 64),
            nn.MaxPool2d(2, 2),          # 24 x 96
            ConvBlock(64, 128),
            nn.MaxPool2d(2, 2),          # 12 x 48
            ConvBlock(128, 256),
            ConvBlock(256, 256),
            nn.MaxPool2d(2, 2),          # 6 x 24
            ConvBlock(256, 512),
            nn.MaxPool2d((2, 1)),        # 3 x 24
            ConvBlock(512, 512),
            nn.MaxPool2d((3, 1)),        # 1 x 24
        )
        self.rnn = nn.LSTM(
            input_size=512,
            hidden_size=hidden_size,
            num_layers=lstm_layers,
            bidirectional=True,
            batch_first=True,
            dropout=0.1 if lstm_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.cnn(x)                 # B, 512, 1, 24
        feat = feat.squeeze(2)             # B, 512, 24
        feat = feat.permute(0, 2, 1)       # B, 24, 512
        feat, _ = self.rnn(feat)           # B, 24, 512
        logits = self.fc(feat)             # B, 24, C
        return logits.permute(1, 0, 2).log_softmax(2)  # T, B, C


def build_model(pretrained: str | None = None, device: str | torch.device = "cpu") -> CRNN:
    model = CRNN()
    if pretrained:
        state = torch.load(pretrained, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state, strict=True)
    return model.to(device)
