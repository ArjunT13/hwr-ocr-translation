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

To try things out without IAM, `python scripts/prepare_iam.py --synthetic data/synthetic_iam`
writes a small fake dataset with the same layout.
