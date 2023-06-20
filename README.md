# Handwritten text extraction and translation

The pipeline finds the handwritten region of a page, splits it into lines with OpenCV,
recognises each line with a CNN + BiLSTM trained with CTC, and translates the recognised
text with an attention-based encoder-decoder.

## Setup

```bash
pip install -r requirements.txt
```

## Data

The models are trained on the [IAM Handwriting Database](https://fki.tic.heia-fr.ch/databases/iam-handwriting-database).
After registering, download `xml.tgz`, `formsA-D.tgz`, `formsE-H.tgz`, `formsI-Z.tgz`,
`lines.tgz` and the split files of the *Large Writer Independent Text Line Recognition Task*
into one folder, then run

```bash
python scripts/prepare_iam.py --archives ~/Downloads/iam
```

## Line segmentation

Lines are found with OpenCV: an inverted binary threshold, a dilation with a wide flat
kernel so the words of a line merge, and one box per contour (`hwr/segmentation/lines.py`).
The kernel size is picked on the IAM training pages with

```bash
python scripts/tune_line_segmentation.py
```

which saves the best settings to `checkpoints/line_segmentation.json`.

## Paragraph segmentation

A small network finds the handwritten part of the page: the first layers of an
ImageNet-pretrained ResNet-34, followed by two dense layers that output the box
(x, y, w, h) as fractions of the page. It is trained with mean squared error:

```bash
python scripts/train_paragraph.py
```

Use `--help` to see all options (`--epochs 2 --max-items 16` for a quick run). Weights go to
`checkpoints/paragraph.pt` and TensorBoard logs to `logs/`.
