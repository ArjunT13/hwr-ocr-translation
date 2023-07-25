from typing import List, Sequence, Tuple

import torch
from torch.utils.data import Dataset

from .text import PAD_ID, Vocab


class TranslationDataset(Dataset):
    def __init__(self, token_pairs: Sequence[Tuple[List[str], List[str]]], src_vocab: Vocab, tgt_vocab: Vocab):
        self.data = [(src_vocab.encode(s), tgt_vocab.encode(t)) for s, t in token_pairs]

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


def pad(seqs: Sequence[Sequence[int]]) -> torch.Tensor:
    out = torch.full((len(seqs), max(len(s) for s in seqs)), PAD_ID, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, :len(s)] = torch.tensor(s, dtype=torch.long)
    return out


def collate_batch(batch):
    """-> src (N, S), src lengths (N,), decoder input (N, T) and decoder target (N, T).

    The target is the input shifted by one: the decoder sees <start> w1 w2 ... and has to
    predict w1 w2 ... <end>.
    """
    src, tgt = zip(*batch)
    tgt = pad(tgt)
    return pad(src), torch.tensor([len(s) for s in src]), tgt[:, :-1], tgt[:, 1:]
