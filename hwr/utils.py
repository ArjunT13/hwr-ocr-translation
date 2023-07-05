"""Device selection, seeding, checkpoints and TensorBoard logging."""
import random
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np


def get_device(name: Optional[str] = "auto"):
    """'auto' picks CUDA, then Apple's MPS, then the CPU."""
    import torch

    if name in (None, "auto"):
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_checkpoint(path, model, kind: str, **extra: Any) -> None:
    """Save the weights together with the arguments needed to rebuild the model."""
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"kind": kind, "hparams": dict(getattr(model, "hparams", {})), "model": model.state_dict()}
    payload.update(extra)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)        # no half-written file if training is interrupted


def load_checkpoint(path, map_location="cpu") -> Dict[str, Any]:
    import torch

    return torch.load(str(path), map_location=map_location, weights_only=True)


def _load_model(path, kind: str, build, device=None):
    ckpt = load_checkpoint(path)
    if ckpt.get("kind") != kind:
        raise ValueError(f"{path} is a {ckpt.get('kind')!r} checkpoint, expected {kind!r}")
    model = build(pretrained=False, **ckpt["hparams"])
    model.load_state_dict(ckpt["model"])
    return model.to(device or "cpu").eval()


def load_locator(path, device=None):
    from .models.paragraph import ParagraphLocator
    return _load_model(path, "paragraph", ParagraphLocator, device)


def load_recognizer(path, device=None):
    from .models.recognizer import LineRecognizer
    return _load_model(path, "recognizer", LineRecognizer, device)


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class TensorBoardLogger:
    """Logs to TensorBoard, or does nothing if tensorboard isn't installed."""

    def __init__(self, log_dir):
        self.writer = None
        try:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(log_dir=str(log_dir))
        except Exception as exc:
            print(f"TensorBoard logging disabled ({exc.__class__.__name__}: {exc})")

    def scalars(self, values: Dict[str, float], step: int) -> None:
        if self.writer:
            for key, value in values.items():
                self.writer.add_scalar(key, value, step)

    def images(self, tag: str, images, step: int) -> None:
        if self.writer:
            self.writer.add_images(tag, images, step)

    def text(self, tag: str, text: str, step: int) -> None:
        if self.writer:
            self.writer.add_text(tag, text, step)

    def close(self) -> None:
        if self.writer:
            self.writer.close()
