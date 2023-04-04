#!/usr/bin/env python
"""
Extract and index the IAM Handwriting Database.
This extracts everything into data/iam/, resizes the images once (cached in data/iam/cache/)
and prints the size of each split.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hwr import config
from hwr.data.iam import LineDataset, PageDataset, count_files, extract_archives, split_sizes


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=str(config.IAM_ROOT), help="dataset folder")
    p.add_argument("--archives", default=None, help="folder with the downloaded IAM archives")
    args = p.parse_args(argv)

    if args.archives:
        extract_archives(args.archives, args.root)

    print("files:", count_files(args.root))
    for split, (forms, lines) in split_sizes(args.root).items():
        print(f"  {split:5s}  {forms:4d} forms  {lines:5d} lines")
    # build the image caches now instead of at the start of training
    LineDataset("train", args.root)
    PageDataset("train", args.root)
    print("done")


if __name__ == "__main__":
    main()
