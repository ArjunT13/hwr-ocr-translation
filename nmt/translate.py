"""Translate recognised English text into Hindi with a trained checkpoint."""
import torch

from hwr.utils import get_device, load_checkpoint

from .model import Seq2Seq
from .text import Vocab, split_sentences, tokenize


class Translator:
    def __init__(self, model: Seq2Seq, src_vocab: Vocab, tgt_vocab: Vocab, device=None, max_len: int = 40):
        self.device = device or torch.device("cpu")
        self.model = model.to(self.device).eval()
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.max_len = max_len

    @classmethod
    def load(cls, path, device=None) -> "Translator":
        ckpt = load_checkpoint(path)
        if ckpt.get("kind") != "nmt":
            raise ValueError(f"{path} is not a translation checkpoint")
        model = Seq2Seq(**ckpt["hparams"])
        model.load_state_dict(ckpt["model"])
        return cls(model, Vocab(ckpt["src_vocab"]), Vocab(ckpt["tgt_vocab"]), device or get_device("auto"),
                   max_len=int(ckpt["max_len"]) + 10)

    def translate_tokens(self, tokens):
        ids = self.src_vocab.encode(tokens)
        src = torch.tensor([ids], dtype=torch.long, device=self.device)
        out = self.model.translate(src, torch.tensor([len(ids)]), self.max_len)
        return self.tgt_vocab.decode(out[0].tolist())

    def translate(self, text: str) -> str:
        """Translate sentence by sentence; sentences ending in . ! ? get a Hindi full stop."""
        out = []
        for sentence in split_sentences(text):
            tokens = tokenize(sentence)
            if not tokens:
                continue
            words = self.translate_tokens(tokens)
            if words:
                out.append(" ".join(words) + (" ।" if sentence.rstrip()[-1:] in ".!?" else ""))
        return " ".join(out)
