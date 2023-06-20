"""Model that finds the handwritten region of a page.

    page 1 x 448 x 320
    -> ResNet-34 stem + first stage    64 x 112 x 80
    -> average pool to a 14 x 10 grid  64 x 14 x 10
    -> dense 64, relu, dropout (x2)
    -> dense 4, sigmoid                (x, y, w, h) as fractions of the page
"""
from typing import Tuple

import torch
from torch import nn

from ..config import PAGE_SIZE
from .backbone import STAGE_CHANNELS, resnet34_features


class ParagraphLocator(nn.Module):
    def __init__(self, stages: int = 1, hidden: int = 64, dropout: float = 0.3,
                 grid: Tuple[int, int] = (14, 10), page_size: Tuple[int, int] = PAGE_SIZE,
                 pretrained: bool = True):
        super().__init__()
        # saved with the weights so the model can be rebuilt when loading a checkpoint
        self.hparams = {"stages": stages, "hidden": hidden, "dropout": dropout, "grid": list(grid),
                        "page_size": list(page_size)}
        self.page_size = tuple(page_size)
        self.features = resnet34_features(stages, pretrained)
        self.pool = nn.AdaptiveAvgPool2d(tuple(grid))
        flat = STAGE_CHANNELS[stages - 1] * grid[0] * grid[1]
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat, hidden), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(hidden, 4), nn.Sigmoid(),
        )

    def forward(self, pages: torch.Tensor) -> torch.Tensor:
        # (N, 1, H, W) -> (N, 4)
        return self.head(self.pool(self.features(pages)))
