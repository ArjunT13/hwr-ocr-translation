"""
CTC prefix beam search in log space.
"""
import math
from typing import Dict, List, Sequence, Tuple

import numpy as np

NEG_INF = float("-inf")
Prefix = Tuple[int, ...]


def _add(a: float, b: float) -> float:
    """Numerically stable log(exp(a) + exp(b))."""
    if a == NEG_INF:
        return b
    if b == NEG_INF:
        return a
    if a < b:
        a, b = b, a
    return a + math.log1p(math.exp(b - a))


def prefix_beam_search(
    log_probs: np.ndarray,
    beam_width: int = 10,
    blank: int = 0,
    min_log_prob: float = math.log(1e-4),
) -> List[Tuple[Prefix, float]]:
    log_probs = np.asarray(log_probs, dtype=np.float64)

    # map each prefix to (log_prob ending in blank, log_prob ending in non-blank)
    beams: Dict[Prefix, Tuple[float, float]] = {(): (0.0, NEG_INF)}

    for frame in log_probs:
        # skip very low-probability characters to keep the inner loop fast
        candidates = [
            c for c in np.flatnonzero(frame >= min_log_prob).tolist()
            if c != blank
        ]
        p_blank = float(frame[blank])
        next_beams: Dict[Prefix, List[float]] = {}

        def get_entry(prefix: Prefix) -> List[float]:
            if prefix not in next_beams:
                next_beams[prefix] = [NEG_INF, NEG_INF]
            return next_beams[prefix]

        for prefix, (p_b, p_nb) in beams.items():
            p_total = _add(p_b, p_nb)

            # extending with a blank keeps the prefix unchanged
            cur = get_entry(prefix)
            cur[0] = _add(cur[0], p_total + p_blank)

            last_char = prefix[-1] if prefix else None
            for c in candidates:
                p_c = float(frame[c])
                if c == last_char:
                    # repeating the same char without a blank collapses into the same prefix
                    cur[1] = _add(cur[1], p_nb + p_c)
                    # repeating after a blank actually appends the character
                    ext = get_entry(prefix + (c,))
                    ext[1] = _add(ext[1], p_b + p_c)
                else:
                    ext = get_entry(prefix + (c,))
                    ext[1] = _add(ext[1], p_total + p_c)

        # keep the top beam_width prefixes by combined probability
        scored = [
            (prefix, scores, _add(scores[0], scores[1]))
            for prefix, scores in next_beams.items()
        ]
        scored = [item for item in scored if item[2] > NEG_INF]
        scored.sort(key=lambda item: item[2], reverse=True)

        if scored:
            beams = {
                prefix: (scores[0], scores[1])
                for prefix, scores, _ in scored[:beam_width]
            }

    results = [(prefix, _add(p_b, p_nb)) for prefix, (p_b, p_nb) in beams.items()]
    results.sort(key=lambda item: item[1], reverse=True)
    return results


def beam_decode(
    log_probs: np.ndarray,
    charset: Sequence[str],
    beam_width: int = 10,
    blank: int = 0,
) -> str:
    results = prefix_beam_search(log_probs, beam_width, blank)
    if not results:
        return ""

    best_prefix = results[0][0]
    chars = [charset[c - 1] for c in best_prefix if 1 <= c <= len(charset)]
    return "".join(chars)