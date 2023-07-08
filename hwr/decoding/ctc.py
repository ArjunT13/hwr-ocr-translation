"""Turning recogniser outputs into text."""
from typing import List

import numpy as np

from ..config import BLANK, CHARSET
from .beam_search import beam_decode


def log_softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    shifted = logits - logits.max(axis=axis, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=axis, keepdims=True))


def collapse(frame_classes) -> List[int]:
    out, previous = [], None
    for c in frame_classes:
        c = int(c)
        if c != previous and c != BLANK:
            out.append(c)
        previous = c
    return out


def classes_to_text(classes) -> str:
    return "".join(CHARSET[c - 1] for c in classes if 1 <= c <= len(CHARSET))


def greedy_decode(logits: np.ndarray) -> List[str]:
    best = np.asarray(logits).argmax(axis=-1)
    return [classes_to_text(collapse(row)) for row in best]


def decode(logits: np.ndarray, method: str = "greedy", beam_width: int = 10) -> List[str]:
    if method == "greedy":
        return greedy_decode(logits)
    if method == "beam":
        return [beam_decode(log_softmax(row), CHARSET, beam_width, BLANK) for row in np.asarray(logits)]
    raise ValueError(f"Unknown decoding method {method!r}")
