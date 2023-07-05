import numpy as np
import torch


def collate_lines(batch):
    """Batch (image, class ids) pairs for CTC: images (N, 1, H, W), all labels concatenated
    into one 1-D tensor, and the label lengths (N,)."""
    images, labels = zip(*batch)
    lengths = torch.tensor([len(label) for label in labels], dtype=torch.long)
    targets = torch.from_numpy(np.concatenate(labels).astype(np.int64))
    return torch.from_numpy(np.stack(images)), targets, lengths


def split_targets(targets: torch.Tensor, lengths: torch.Tensor):
    """Undo the concatenation: one array of class ids per line."""
    out, start = [], 0
    for length in lengths.tolist():
        out.append(targets[start:start + length].numpy())
        start += length
    return out
