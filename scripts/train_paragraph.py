#!/usr/bin/env python
"""
Train the paragraph locator with MSE on the region box.
"""
import argparse
import sys
import time
from dataclasses import fields
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from hwr import config
from hwr.data.iam import PageDataset
from hwr.data.transforms import PageTransform
from hwr.metrics import box_iou
from hwr.models.paragraph import ParagraphLocator
from hwr.utils import TensorBoardLogger, count_parameters, get_device, load_checkpoint, save_checkpoint, set_seed
from hwr.viz import predicted_vs_target


def parse_args(argv=None):
    defaults = config.LocatorConfig()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # every field of LocatorConfig becomes a flag, e.g. --batch-size
    for f in fields(defaults):
        value = getattr(defaults, f.name)
        p.add_argument("--" + f.name.replace("_", "-"), type=type(value), default=value)
    p.add_argument("--data-root", default=str(config.IAM_ROOT))
    p.add_argument("--checkpoint", default=str(config.CHECKPOINT_DIR / "paragraph.pt"))
    p.add_argument("--resume", default=None, help="start from the weights in this checkpoint")
    p.add_argument("--log-dir", default=str(config.LOG_DIR / "paragraph"))
    p.add_argument("--device", default="auto")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-items", type=int, default=None, help="use only the first N pages of each split")
    p.add_argument("--no-pretrained", action="store_true", help="don't download the ImageNet weights")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--image-every", type=int, default=10, help="log example boxes every N epochs")
    return p.parse_args(argv)


def loader(args, split: str, augment: bool) -> DataLoader:
    transform = PageTransform(augment=augment, max_shift=args.max_shift, max_zoom=args.max_zoom)
    dataset = PageDataset(split, args.data_root, transform=transform, max_items=args.max_items)
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=augment, num_workers=args.workers,
                      persistent_workers=args.workers > 0)


def run_epoch(model, data, device, optimizer=None):
    """One pass over `data`; trains if an optimizer is given. Returns (loss, IoU, example batch)."""
    training = optimizer is not None
    model.train(training)
    loss_sum, iou_sum, count, example = 0.0, 0.0, 0, None
    with torch.set_grad_enabled(training):
        for pages, boxes in data:
            pages, boxes = pages.to(device), boxes.to(device)
            predicted = model(pages)
            loss = F.mse_loss(predicted, boxes)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            p, t = predicted.detach().cpu().numpy(), boxes.cpu().numpy()
            loss_sum += loss.item() * len(pages)
            iou_sum += sum(box_iou(a, b) for a, b in zip(p, t))
            count += len(pages)
            if example is None:
                example = (pages[:4].detach().cpu().numpy(), p[:4], t[:4])
    return loss_sum / max(1, count), iou_sum / max(1, count), example


def main(argv=None):
    args = parse_args(argv)
    set_seed(args.seed)
    device = get_device(args.device)
    train, val, test = loader(args, "train", True), loader(args, "val", False), loader(args, "test", False)
    print(f"device={device}  pages: train {len(train.dataset)}, val {len(val.dataset)}, test {len(test.dataset)}")

    model = ParagraphLocator(stages=args.stages, hidden=args.hidden, dropout=args.dropout,
                             pretrained=not args.no_pretrained)
    if args.resume:
        model.load_state_dict(load_checkpoint(args.resume)["model"])
    model.to(device)
    print(f"parameters: {count_parameters(model):,}")
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    logger = TensorBoardLogger(args.log_dir)

    best = float("inf")
    for epoch in range(args.epochs):
        start = time.time()
        train_loss, train_iou, _ = run_epoch(model, train, device, optimizer)
        val_loss, val_iou, example = run_epoch(model, val, device)
        logger.scalars({"loss/train": train_loss, "loss/val": val_loss, "iou/train": train_iou, "iou/val": val_iou},
                       epoch)
        if args.image_every and epoch % args.image_every == 0 and example is not None:
            logger.images("boxes/val", predicted_vs_target(*example), epoch)
        note = ""
        if val_loss < best:
            best = val_loss
            save_checkpoint(args.checkpoint, model, "paragraph", epoch=epoch, val_loss=val_loss, val_iou=val_iou,
                            args=vars(args))
            note = "  saved"
        print(f"epoch {epoch:3d}  MSE train {train_loss:.6f}  val {val_loss:.6f}  IoU val {val_iou:.3f}  "
              f"({time.time() - start:.0f}s){note}", flush=True)

    if Path(args.checkpoint).exists():
        model.load_state_dict(load_checkpoint(args.checkpoint)["model"])
        test_loss, test_iou, _ = run_epoch(model, test, device)
        print(f"best checkpoint on test: MSE {test_loss:.6f}  mean IoU {test_iou:.3f}")
    logger.close()


if __name__ == "__main__":
    main()
