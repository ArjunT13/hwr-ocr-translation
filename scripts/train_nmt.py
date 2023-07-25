#!/usr/bin/env python
"""Train the English -> Hindi attention GRU translation model.

Input is a tab-separated file with the English sentence in one column and the Hindi one in
another (hin.txt from manythings.org/anki works as it is). 10% of the pairs are held out;
after every epoch the validation loss and BLEU (greedy decoding) are printed, and the
checkpoint with the lowest validation loss is kept.

    python scripts/train_nmt.py --pairs data/hin.txt
"""
import argparse
import sys
import time
from dataclasses import fields
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch import nn
from torch.utils.data import DataLoader

from hwr import config
from hwr.metrics import corpus_bleu
from hwr.utils import count_parameters, get_device, save_checkpoint, set_seed
from nmt.data import TranslationDataset, collate_batch
from nmt.model import Seq2Seq
from nmt.text import PAD_ID, Vocab, prepare_pairs, read_pairs, train_val_split


def parse_args(argv=None):
    defaults = config.NMTConfig()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in fields(defaults):
        value = getattr(defaults, f.name)
        p.add_argument("--" + f.name.replace("_", "-"), type=type(value), default=value)
    p.add_argument("--pairs", required=True, help="tab-separated English / Hindi sentence pairs")
    p.add_argument("--src-col", type=int, default=0)
    p.add_argument("--tgt-col", type=int, default=1)
    p.add_argument("--checkpoint", default=str(config.CHECKPOINT_DIR / "en-hi.pt"))
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=1)
    return p.parse_args(argv)


def run_epoch(model, loader, criterion, device, optimizer=None, clip_norm=None):
    """Mean cross-entropy per target word (padding is ignored)."""
    training = optimizer is not None
    model.train(training)
    loss_sum, n_words = 0.0, 0
    with torch.set_grad_enabled(training):
        for src, src_lengths, tgt_in, tgt_out in loader:
            src, tgt_in, tgt_out = src.to(device), tgt_in.to(device), tgt_out.to(device)
            logits = model(src, src_lengths, tgt_in)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
            words = int((tgt_out != PAD_ID).sum())
            if training:
                optimizer.zero_grad(set_to_none=True)
                (loss / max(1, words)).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
                optimizer.step()
            loss_sum += loss.item()
            n_words += words
    return loss_sum / max(1, n_words)


@torch.no_grad()
def bleu(model, pairs, src_vocab, tgt_vocab, device, max_len):
    model.eval()
    hypotheses, references = [], []
    for src_tokens, tgt_tokens in pairs:
        ids = torch.tensor([src_vocab.encode(src_tokens)], dtype=torch.long, device=device)
        out = model.translate(ids, torch.tensor([ids.size(1)]), max_len + 10)
        hypotheses.append(tgt_vocab.decode(out[0].tolist()))
        references.append(tgt_tokens)
    return corpus_bleu(hypotheses, references), hypotheses, references


def main(argv=None):
    args = parse_args(argv)
    set_seed(args.seed)
    device = get_device(args.device)

    pairs = prepare_pairs(read_pairs(args.pairs, args.src_col, args.tgt_col), args.max_len)
    train_pairs, val_pairs = train_val_split(pairs, args.val_fraction, args.seed)
    # vocabularies come from the training pairs only
    src_vocab = Vocab.build([s for s, _ in train_pairs], args.min_freq)
    tgt_vocab = Vocab.build([t for _, t in train_pairs], args.min_freq)
    print(f"{len(train_pairs)} train / {len(val_pairs)} val pairs, vocab {len(src_vocab)} en / "
          f"{len(tgt_vocab)} hi, device={device}")

    train_loader = DataLoader(TranslationDataset(train_pairs, src_vocab, tgt_vocab), batch_size=args.batch_size,
                              shuffle=True, collate_fn=collate_batch)
    val_loader = DataLoader(TranslationDataset(val_pairs, src_vocab, tgt_vocab), batch_size=args.batch_size,
                            collate_fn=collate_batch)

    model = Seq2Seq(len(src_vocab), len(tgt_vocab), args.embed_dim, args.hidden_dim, args.dropout).to(device)
    print(f"parameters: {count_parameters(model):,}")
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    # summed so the loss can be divided by the number of real (non-padding) words
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID, reduction="sum")

    best = float("inf")
    for epoch in range(args.epochs):
        start = time.time()
        train_loss = run_epoch(model, train_loader, criterion, device, optimizer, args.clip_norm)
        val_loss = run_epoch(model, val_loader, criterion, device)
        score, hypotheses, references = bleu(model, val_pairs, src_vocab, tgt_vocab, device, args.max_len)
        note = ""
        if val_loss < best:
            best = val_loss
            save_checkpoint(args.checkpoint, model, "nmt", src_vocab=src_vocab.itos, tgt_vocab=tgt_vocab.itos,
                            max_len=args.max_len, epoch=epoch, val_loss=val_loss, val_bleu=score)
            note = "  saved"
        print(f"epoch {epoch:3d}  loss train {train_loss:.4f}  val {val_loss:.4f}  BLEU {score:.1f}  "
              f"({time.time() - start:.0f}s){note}", flush=True)

    for h, r in list(zip(hypotheses, references))[:3]:
        print(f"  ref: {' '.join(r)}\n  hyp: {' '.join(h)}")


if __name__ == "__main__":
    main()
