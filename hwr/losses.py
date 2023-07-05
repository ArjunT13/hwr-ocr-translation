import torch
import torch.nn.functional as F
from torch import nn

from .config import BLANK


class CTCLoss(nn.Module):
    def __init__(self, blank: int = BLANK):
        super().__init__()
        self.blank = blank

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, target_lengths: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits.float(), dim=2).transpose(0, 1)      # ctc_loss wants (T, N, C)
        steps, batch = log_probs.shape[:2]
        input_lengths = torch.full((batch,), steps, dtype=torch.long)
        # ctc_loss isn't implemented for MPS, so on a Mac only the loss runs on the CPU
        if log_probs.device.type == "mps":
            log_probs = log_probs.cpu()
        device = log_probs.device
        losses = F.ctc_loss(log_probs, targets.to(device), input_lengths.to(device), target_lengths.to(device),
                            blank=self.blank, reduction="none", zero_infinity=True)
        return losses.mean().to(logits.device)
