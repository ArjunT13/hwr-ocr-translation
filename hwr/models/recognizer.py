"""CNN + BiLSTM line recogniser, trained with CTC.

    line 1 x 64 x 1024
    -> ResNet-34 stem + 2 stages (the 2nd only halves the height)   128 x 8 x 256
    -> each of the 256 columns is one time step                     256 x 1024
    -> 2-layer bidirectional LSTM                                   256 x 512
    -> linear layer: scores for the blank + 79 characters           256 x 80
"""
from typing import Tuple

import torch
from torch import nn

from ..config import LINE_SIZE, NUM_CLASSES
from .backbone import STAGE_CHANNELS, keep_width, resnet34_features


class LineRecognizer(nn.Module):
    def __init__(self, stages: int = 2, lstm_hidden: int = 256, lstm_layers: int = 2, dropout: float = 0.3,
                 num_classes: int = NUM_CLASSES, line_size: Tuple[int, int] = LINE_SIZE,
                 pretrained: bool = True):
        super().__init__()
        if stages < 2:
            raise ValueError("The recogniser needs at least 2 ResNet stages")
        self.hparams = {"stages": stages, "lstm_hidden": lstm_hidden, "lstm_layers": lstm_layers,
                        "dropout": dropout, "num_classes": num_classes, "line_size": list(line_size)}
        self.line_size = tuple(line_size)
        self.cnn = resnet34_features(stages, pretrained)
        # cnn = [conv, bn, relu, maxpool, stage1, stage2, ...]; stages after the first keep the width
        for stage in list(self.cnn)[5:]:
            keep_width(stage)
        height = line_size[0] // (4 * 2 ** (stages - 1))
        self.steps = line_size[1] // 4
        if height < 1:
            raise ValueError(f"A line height of {line_size[0]} is too small for {stages} stages")
        self.rnn = nn.LSTM(STAGE_CHANNELS[stages - 1] * height, lstm_hidden, num_layers=lstm_layers,
                           bidirectional=True, batch_first=True, dropout=dropout if lstm_layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(2 * lstm_hidden, num_classes)

    def forward(self, lines: torch.Tensor) -> torch.Tensor:
        # (N, 1, 64, 1024) -> (N, 256, num_classes) logits
        features = self.cnn(lines)                                     # (N, C, h, T)
        n, c, h, t = features.shape
        sequence = features.permute(0, 3, 1, 2).reshape(n, t, c * h)   # one vector per column
        sequence, _ = self.rnn(sequence)
        return self.classifier(self.dropout(sequence))
