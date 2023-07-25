"""Text preparation for English -> Hindi translation.

Sentences are lower-cased and quotation marks, digits, punctuation and extra spaces are
removed. Characters are kept by Unicode category (letters and combining marks), because an
ASCII-only regex would delete Hindi altogether and a plain isalnum() check would drop the
vowel signs (matras), which are combining marks rather than letters.
"""
import csv
import random
import re
import unicodedata
from collections import Counter
from typing import Iterable, List, Optional, Sequence, Tuple

PAD, UNK, START, END = "<pad>", "<unk>", "<start>", "<end>"
SPECIALS = [PAD, UNK, START, END]
PAD_ID, UNK_ID, START_ID, END_ID = 0, 1, 2, 3
ZERO_WIDTH_JOINERS = {"‌", "‍"}    # used inside some Hindi conjuncts, keep them


def preprocess(text: str) -> str:
    text = unicodedata.normalize("NFC", text).lower()
    out = []
    for ch in text:
        if ch in ZERO_WIDTH_JOINERS or unicodedata.category(ch)[0] in "LM":    # letters and marks
            out.append(ch)
        else:                       # punctuation, quotes, digits, symbols, whitespace
            out.append(" ")
    return " ".join("".join(out).split())


def tokenize(text: str) -> List[str]:
    return preprocess(text).split()


def split_sentences(text: str) -> List[str]:
    """Split recognised text into sentences on . ! ? (line breaks are joined first)."""
    text = " ".join(text.split())
    return [s for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


class Vocab:
    def __init__(self, itos: Sequence[str]):
        self.itos = list(itos)
        self.stoi = {s: i for i, s in enumerate(self.itos)}

    @classmethod
    def build(cls, token_lists: Iterable[Sequence[str]], min_freq: int = 1) -> "Vocab":
        counts = Counter(t for tokens in token_lists for t in tokens)
        words = [w for w, c in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])) if c >= min_freq]
        return cls(SPECIALS + words)

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, tokens: Sequence[str]) -> List[int]:
        # <start> w1 w2 ... <end>
        return [START_ID] + [self.stoi.get(t, UNK_ID) for t in tokens] + [END_ID]

    def decode(self, ids: Iterable[int]) -> List[str]:
        tokens = []
        for i in ids:
            i = int(i)
            if i == END_ID:
                break
            if i not in (PAD_ID, START_ID, END_ID, UNK_ID):
                tokens.append(self.itos[i])
        return tokens


def read_pairs(path, src_col: int = 0, tgt_col: int = 1, max_pairs: Optional[int] = None) -> List[Tuple[str, str]]:
    """Sentence pairs from a tab-separated file (e.g. hin.txt from manythings.org/anki)."""
    pairs = []
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if len(row) > max(src_col, tgt_col):
                pairs.append((row[src_col], row[tgt_col]))
            if max_pairs is not None and len(pairs) >= max_pairs:
                break
    return pairs


def prepare_pairs(pairs, max_len: int = 30) -> List[Tuple[List[str], List[str]]]:
    """Tokenise; drop empty pairs and pairs longer than max_len words."""
    out = []
    for src, tgt in pairs:
        s, t = tokenize(src), tokenize(tgt)
        if s and t and len(s) <= max_len and len(t) <= max_len:
            out.append((s, t))
    return out


def train_val_split(items: Sequence, val_fraction: float = 0.1, seed: int = 1):
    items = list(items)
    random.Random(seed).shuffle(items)
    n_val = int(round(len(items) * val_fraction))
    return items[n_val:], items[:n_val]
