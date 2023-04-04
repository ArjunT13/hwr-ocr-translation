# Handwritten text extraction and translation

A progressive approach for OCR which consists of stages like finding the handwritten region of a page, 
splitting it into lines with OpenCV, recognizing each line with a CNN + BiLSTM trained with CTC, 
and translating the recognised text with an attention-based encoder-decoder.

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
