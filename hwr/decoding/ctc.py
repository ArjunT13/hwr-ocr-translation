"""Turning recogniser outputs into text."""
from typing import List

import numpy as np

from ..config import BLANK, CHARSET


def collapse(frame_classes) -> List[int]:
    """Merge repeated classes and drop blanks: a a _ a b b -> a a b."""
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
    """Best class at every time step, then collapse. (N, T, C) logits -> N strings."""
    best = np.asarray(logits).argmax(axis=-1)
    return [classes_to_text(collapse(row)) for row in best]
