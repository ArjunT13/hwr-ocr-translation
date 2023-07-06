#!/usr/bin/env python
"""
Train the CNN + BiLSTM line recognizer with CTC loss.
"""
import argparse
import sys
import time
from dataclasses import fields
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.utils.data import DataLoader

from hwr import config
from hwr.data.batching import collate_lines, split_targets
from hwr.data.iam import LineDataset
from hwr.data.transforms import LineTransform, decode_classes
from hwr.decoding.ctc import greedy_decode
from hwr.losses import CTCLoss
from hwr.metrics import cer, wer
from hwr.models.recognizer import LineRecognizer
from hwr.utils import (
    TensorBoardLogger,
    count_parameters,
    get_device,
    load_checkpoint,
    save_checkpoint,
    set_seed,
)
from hwr.viz import lines_with_text


def str2bool(s: str) -> bool:
    return s.lower() in ("1", "true", "yes")


def parse_args(argv=None):
    defaults = config.RecognizerConfig()
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    for f in fields(defaults):
        default_val = getattr(defaults, f.name)
        arg_type = str2bool if isinstance(default_val, bool) else type(default_val)
        flag = "--" + f.name.replace("_", "-")
        parser.add_argument(flag, type=arg_type, default=default_val)

    parser.add_argument("--data-root", default=str(config.IAM_ROOT))
    parser.add_argument("--checkpoint", default=str(config.CHECKPOINT_DIR / "recognizer.pt"))
    parser.add_argument("--resume", default=None, help="start from the weights in this checkpoint")
    parser.add_argument("--log-dir", default=str(config.LOG_DIR / "recognizer"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-items", type=int, default=None, help="use only the first N lines of each split")
    parser.add_argument("--no-pretrained", action="store_true", help="don't download the ImageNet weights")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--image-every", type=int, default=5, help="log decoded examples every N epochs")
    return parser.parse_args(argv)


def loader(args, split: str, train: bool) -> DataLoader:
    transform = LineTransform(augment=train and args.augment)
    dataset = LineDataset(
        split,
        args.data_root,
        transform=transform,
        max_items=args.max_items,
    )
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=train,
        num_workers=args.workers,
        collate_fn=collate_lines,
        drop_last=train and len(dataset) > args.batch_size,
        persistent_workers=args.workers > 0,
    )


def run_epoch(model, data, criterion, device, optimizer=None, clip_norm=None):
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    n_samples = 0
    predictions = []
    references = []
    example = None

    with torch.set_grad_enabled(is_train):
        for images, targets, lengths in data:
            images = images.to(device)
            logits = model(images)
            loss = criterion(logits, targets, lengths)

            if is_train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if clip_norm:
                    # clip gradients to keep the LSTM stable early in training
                    torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
                optimizer.step()

            batch_size = len(images)
            total_loss += loss.item() * batch_size
            n_samples += batch_size

            decoded = greedy_decode(logits.detach().float().cpu().numpy())
            if not is_train:
                predictions.extend(decoded)
                for t in split_targets(targets, lengths):
                    references.append(decode_classes(t))

            if example is None:
                example = (images[:4].detach().cpu().numpy(), decoded[:4])

    avg_loss = total_loss / max(1, n_samples)
    return avg_loss, predictions, references, example


def main(argv=None):
    args = parse_args(argv)
    set_seed(args.seed)
    device = get_device(args.device)

    train_loader = loader(args, "train", train=True)
    val_loader = loader(args, "val", train=False)
    test_loader = loader(args, "test", train=False)
    print(
        f"device={device}  lines: train {len(train_loader.dataset)}, "
        f"val {len(val_loader.dataset)}, test {len(test_loader.dataset)}"
    )

    model = LineRecognizer(
        stages=args.stages,
        lstm_hidden=args.lstm_hidden,
        lstm_layers=args.lstm_layers,
        dropout=args.dropout,
        pretrained=not args.no_pretrained,
    )
    if args.resume:
        ckpt = load_checkpoint(args.resume)
        model.load_state_dict(ckpt["model"])

    model.to(device)
    print(f"parameters: {count_parameters(model):,}")

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=args.lr_patience,
    )
    criterion = CTCLoss()
    logger = TensorBoardLogger(args.log_dir)

    best_cer = float("inf")

    for epoch in range(args.epochs):
        t0 = time.time()
        train_loss, _, _, _ = run_epoch(
            model, train_loader, criterion, device, optimizer, args.clip_norm
        )
        val_loss, predictions, references, example = run_epoch(
            model, val_loader, criterion, device
        )

        val_cer = cer(predictions, references)
        val_wer = wer(predictions, references)
        scheduler.step(val_cer)

        logger.scalars(
            {
                "loss/train": train_loss,
                "loss/val": val_loss,
                "cer/val": val_cer,
                "wer/val": val_wer,
                "lr": optimizer.param_groups[0]["lr"],
            },
            epoch,
        )

        if args.image_every and epoch % args.image_every == 0 and example is not None:
            logger.images("decoded/val", lines_with_text(*example), epoch)

        saved_tag = ""
        if val_cer < best_cer:
            best_cer = val_cer
            save_checkpoint(
                args.checkpoint,
                model,
                "recognizer",
                epoch=epoch,
                val_loss=val_loss,
                val_cer=val_cer,
                args=vars(args),
            )
            saved_tag = "  [saved]"

        sample = f'  e.g. "{predictions[0]}"' if predictions else ""
        elapsed = time.time() - t0
        print(
            f"epoch {epoch:3d}  CTC train {train_loss:.3f}  val {val_loss:.3f}  "
            f"CER {val_cer:.4f}  WER {val_wer:.4f}  ({elapsed:.0f}s){saved_tag}{sample}",
            flush=True,
        )

    if Path(args.checkpoint).exists():
        best_ckpt = load_checkpoint(args.checkpoint)
        model.load_state_dict(best_ckpt["model"])
        test_loss, predictions, references, _ = run_epoch(
            model, test_loader, criterion, device
        )
        test_cer = cer(predictions, references)
        test_wer = wer(predictions, references)
        print(
            f"best checkpoint on test: CTC {test_loss:.3f}  CER {test_cer:.4f}  "
            f"WER {test_wer:.4f}  (greedy decoding)"
        )

    logger.close()


if __name__ == "__main__":
    main()