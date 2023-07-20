#!/usr/bin/env python
"""
Evaluate each stage of IAM.

Examples:
    python scripts/evaluate.py paragraph                  # IoU of predicted regions
    python scripts/evaluate.py lines                      # line boxes vs annotations (P / R / F1)
    python scripts/evaluate.py recognizer --decoder beam  # CER / WER on test lines
    python scripts/evaluate.py page --spellcheck          # full-page CER / WER
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from hwr import config


def add_common_args(parser):
    parser.add_argument("--data-root", default=str(config.IAM_ROOT))
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--max-items", type=int, default=None)
    parser.add_argument("--device", default="auto")


# Keep torch imports local to the functions that need them so `lines` can run without torch.

def eval_paragraph(args):
    import torch
    from hwr.data.iam import PageDataset
    from hwr.data.transforms import PageTransform
    from hwr.metrics import box_iou
    from hwr.utils import get_device, load_locator

    device = get_device(args.device)
    model = load_locator(args.checkpoint, device)
    dataset = PageDataset(
        args.split,
        args.data_root,
        transform=PageTransform(),
        max_items=args.max_items,
    )

    ious = []
    with torch.no_grad():
        for i in range(len(dataset)):
            x, target = dataset[i]
            x_tensor = torch.from_numpy(x).unsqueeze(0).to(device)
            pred = model(x_tensor)[0].cpu().numpy()
            ious.append(box_iou(pred, target))

    ious = np.array(ious)
    print(
        f"{len(ious)} pages: mean IoU {ious.mean():.4f}  "
        f"IoU>0.5 {np.mean(ious > 0.5):.3f}  "
        f"IoU>0.75 {np.mean(ious > 0.75):.3f}"
    )


def predicted_region(model, page, device):
    from pipeline.ocr import locate_region
    return locate_region(model, page, device)


def eval_lines(args):
    from hwr.data.iam import FormDataset
    from hwr.data.transforms import add_margin, pixels_to_box
    from hwr.metrics import match_boxes
    from hwr.segmentation.lines import LineSegmentationParams, detect_lines

    if args.params:
        params = LineSegmentationParams.load(args.params)
    else:
        params = LineSegmentationParams()

    model = None
    device = None
    if args.paragraph_checkpoint:
        from hwr.utils import get_device, load_locator
        device = get_device(args.device)
        model = load_locator(args.paragraph_checkpoint, device)

    forms = FormDataset(args.split, args.data_root, max_items=args.max_items)
    tp = 0
    fp = 0
    fn = 0

    for i in range(len(forms)):
        page, form = forms[i]
        truth = form.region_fraction()
        if truth is None:
            continue

        if model is not None:
            region = predicted_region(model, page, device)
        else:
            region = add_margin(truth, config.REGION_MARGIN)

        boxes, _ = detect_lines(page, region, params)
        H, W = page.shape
        pred_boxes = [pixels_to_box(b, W, H) for b in boxes]

        metrics = match_boxes(pred_boxes, form.line_fractions(), args.iou)
        tp += metrics["tp"]
        fp += metrics["fp"]
        fn += metrics["fn"]

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    print(
        f"{tp + fn} lines: precision {precision:.3f}  recall {recall:.3f}  "
        f"F1 {f1:.3f}  (IoU >= {args.iou})"
    )


def eval_recognizer(args):
    import torch
    from hwr.data.iam import LineDataset
    from hwr.data.transforms import normalize
    from hwr.decoding.ctc import decode
    from hwr.metrics import cer, wer
    from hwr.utils import get_device, load_recognizer

    device = get_device(args.device)
    model = load_recognizer(args.checkpoint, device)

    spell = None
    if args.spellcheck:
        from hwr.decoding.spellcheck import SpellChecker
        spell = SpellChecker.from_nltk()

    dataset = LineDataset(args.split, args.data_root, max_items=args.max_items)
    predictions = []
    references = []

    with torch.no_grad():
        for start in range(0, len(dataset), args.batch_size):
            end = min(len(dataset), start + args.batch_size)
            items = [dataset[i] for i in range(start, end)]

            batch_imgs = np.stack([normalize(img) for img, _ in items])
            batch = torch.from_numpy(batch_imgs).to(device)
            logits = model(batch).float().cpu().numpy()

            texts = decode(logits, args.decoder, args.beam_width)
            if spell is not None:
                texts = [spell.correct(t) for t in texts]

            predictions.extend(texts)
            references.extend(text for _, text in items)

    label = args.decoder
    if spell is not None:
        label += " + spell-check"

    print(
        f"{len(references)} lines, {label}: "
        f"CER {cer(predictions, references):.4f}  WER {wer(predictions, references):.4f}"
    )
    for pred, ref in list(zip(predictions, references))[:5]:
        print(f"  ref: {ref}\n  hyp: {pred}")


def eval_page(args):
    from hwr.data.iam import FormDataset
    from hwr.metrics import cer, wer
    from pipeline.ocr import HandwritingOCR

    ocr = HandwritingOCR.from_checkpoints(
        args.paragraph_checkpoint,
        args.recognizer_checkpoint,
        spellcheck=args.spellcheck,
        decoder=args.decoder,
        line_params_path=args.params,
    )
    forms = FormDataset(args.split, args.data_root, max_items=args.max_items)

    predictions = []
    references = []
    for i in range(len(forms)):
        page, form = forms[i]
        pred_text = " ".join(ocr(page).text.split())
        ref_text = " ".join(form.text.split())
        predictions.append(pred_text)
        references.append(ref_text)

    print(
        f"{len(references)} pages: "
        f"CER {cer(predictions, references):.4f}  WER {wer(predictions, references):.4f}"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_para = subparsers.add_parser("paragraph")
    add_common_args(p_para)
    p_para.add_argument("--checkpoint", default=str(config.CHECKPOINT_DIR / "paragraph.pt"))
    p_para.set_defaults(func=eval_paragraph)

    p_lines = subparsers.add_parser("lines")
    add_common_args(p_lines)
    p_lines.add_argument(
        "--paragraph-checkpoint",
        default=None,
        help="use predicted regions instead of the true ones",
    )
    p_lines.add_argument("--params", default=None, help="line segmentation settings (JSON)")
    p_lines.add_argument("--iou", type=float, default=0.5)
    p_lines.set_defaults(func=eval_lines)

    p_rec = subparsers.add_parser("recognizer")
    add_common_args(p_rec)
    p_rec.add_argument("--checkpoint", default=str(config.CHECKPOINT_DIR / "recognizer.pt"))
    p_rec.add_argument("--decoder", choices=["greedy", "beam"], default="greedy")
    p_rec.add_argument("--beam-width", type=int, default=10)
    p_rec.add_argument("--batch-size", type=int, default=32)
    p_rec.add_argument("--spellcheck", action="store_true")
    p_rec.set_defaults(func=eval_recognizer)

    p_page = subparsers.add_parser("page")
    add_common_args(p_page)
    p_page.add_argument(
        "--paragraph-checkpoint",
        default=str(config.CHECKPOINT_DIR / "paragraph.pt"),
    )
    p_page.add_argument(
        "--recognizer-checkpoint",
        default=str(config.CHECKPOINT_DIR / "recognizer.pt"),
    )
    p_page.add_argument("--decoder", choices=["greedy", "beam"], default="beam")
    p_page.add_argument("--params", default=None, help="line segmentation settings (JSON)")
    p_page.add_argument("--spellcheck", action="store_true")
    p_page.set_defaults(func=eval_page)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()