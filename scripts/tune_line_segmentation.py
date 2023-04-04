#!/usr/bin/env python
"""
Grid search for line segmentation parameters on IAM pages.

Scores each combination against ground-truth line boxes (F1 at IoU >= 0.5)
within the handwritten region and saves the best config to
checkpoints/line_segmentation.json.

Example:
    python scripts/tune_line_segmentation.py --max-items 150
"""
import argparse
import itertools
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hwr import config
from hwr.data.iam import FormDataset
from hwr.data.transforms import add_margin, pixels_to_box
from hwr.metrics import match_boxes
from hwr.segmentation.lines import LineSegmentationParams, detect_lines

GRID = {
    "method": ["fixed", "otsu"],
    "kernel_width": [20, 35, 50, 70, 100],
    "kernel_height": [1, 3, 5, 7],
    "split_tall": [0.0, 1.7],
}


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--data-root", default=str(config.IAM_ROOT))
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--max-items", type=int, default=150, help="number of pages to score on")
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--output", default=str(config.CHECKPOINT_DIR / "line_segmentation.json"))
    args = parser.parse_args(argv)

    forms = FormDataset(args.split, args.data_root, max_items=args.max_items)
    pages = []
    for i in range(len(forms)):
        page, form = forms[i]
        region = form.region_fraction()
        if region is None:
            continue
        padded_region = add_margin(region, config.REGION_MARGIN)
        pages.append((page, padded_region, form.line_fractions()))

    print(f"Scoring {len(pages)} pages...")

    keys = list(GRID.keys())
    combos = itertools.product(*(GRID[k] for k in keys))
    base_params = LineSegmentationParams()
    results = []

    for values in combos:
        combo_dict = dict(zip(keys, values))
        params = replace(base_params, **combo_dict)

        t0 = time.time()
        tp = 0
        fp = 0
        fn = 0
        iou_sum = 0.0

        for page, region, truth in pages:
            boxes, _ = detect_lines(page, region, params)
            H, W = page.shape
            pred_boxes = [pixels_to_box(b, W, H) for b in boxes]

            metrics = match_boxes(pred_boxes, truth, args.iou)
            tp += metrics["tp"]
            fp += metrics["fp"]
            fn += metrics["fn"]
            iou_sum += metrics["mean_iou"] * metrics["tp"]

        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        f1 = 2 * precision * recall / max(1e-9, precision + recall)
        mean_iou = iou_sum / max(1, tp)

        results.append((f1, mean_iou, precision, recall, params))
        elapsed = time.time() - t0
        print(
            f"F1 {f1:.3f}  P {precision:.3f}  R {recall:.3f}  IoU {mean_iou:.3f}  "
            f"{combo_dict}  ({elapsed:.1f}s)",
            flush=True,
        )

    # sort by F1 (rounded to 3 decimals), breaking ties with mean IoU
    results.sort(key=lambda r: (round(r[0], 3), r[1]), reverse=True)

    print("\nTop 5 settings:")
    for f1, mean_iou, precision, recall, params in results[:5]:
        print(
            f"  F1 {f1:.3f}  P {precision:.3f}  R {recall:.3f}  IoU {mean_iou:.3f}  "
            f"{asdict(params)}"
        )

    best_params = results[0][4]
    best_params.save(args.output)
    print(f"\nSaved best config to {args.output}")


if __name__ == "__main__":
    main()