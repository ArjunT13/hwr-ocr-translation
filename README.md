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

## Line segmentation

Lines are found with OpenCV: an inverted binary threshold at 80, a dilation with a wide
flat kernel so the words of a line merge, and one box per contour, tightened to the ink
(`hwr/segmentation/lines.py`).

## Paragraph segmentation

A small network finds the handwritten part of the page: the first layers of an
ImageNet-pretrained ResNet-34, followed by two dense layers that output the box
(x, y, w, h) as fractions of the page. It is trained with mean squared error:

```bash
python scripts/train_paragraph.py
```

Use `--help` to see all options (`--epochs 2 --max-items 16` for a quick run). Weights go to
`checkpoints/paragraph.pt`.

## Line recognition

Each line is resized to 64 x 1024 and read by a CNN + BiLSTM. The CNN (again the first
ResNet-34 layers) turns the line into a 128 x 8 x 256 feature map; each of the 256 columns
is one time step for a two-layer bidirectional LSTM, which outputs scores over the 79
characters plus the CTC blank. Training uses the CTC loss:

```bash
python scripts/train_recognizer.py
```

The checkpoint with the lowest character error rate (CER) on the validation split is kept
in `checkpoints/recognizer.pt` and scored on the test lines at the end, with greedy and with
beam search decoding.

### Decoding

Greedy decoding takes the most likely class at each time step. `hwr/decoding/ctc.py` also
has a CTC prefix beam search (`decode(logits, "beam")`), and `hwr/decoding/spellcheck.py`
replaces unknown words with the closest frequent English word (word counts from NLTK's
Brown corpus, downloaded on first use).

## Full pipeline

`pipeline/ocr.py` puts the three stages together:

```python
from pipeline.ocr import HandwritingOCR

ocr = HandwritingOCR.from_checkpoints("checkpoints/paragraph.pt", "checkpoints/recognizer.pt", spellcheck=True)
result = ocr("page.png")
print(result.text)
```

## Digitised page

`pipeline/render.py` erases the handwriting and writes the recognised text in its place:

```python
import cv2
from pipeline.render import render_page

image = render_page(result, "/System/Library/Fonts/Supplemental/Arial.ttf")
cv2.imwrite("digitised.png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
```

Any .ttf/.ttc font works for English. For Hindi use a font with Devanagari, e.g.
`/System/Library/Fonts/Kohinoor.ttc` on macOS or Noto Sans Devanagari, and Pillow's Raqm
layout engine; check with `python -c "from PIL import features; print(features.check('raqm'))"`
(on macOS, `brew install fribidi` if it prints False).

## Translation (English to Hindi)

The recognised text is translated with a GRU encoder-decoder with attention, trained on
English-Hindi sentence pairs in a tab-separated file (for example `hin.txt` from
[manythings.org/anki](https://www.manythings.org/anki/)). Sentences are lower-cased and
stripped of quotes, digits and punctuation before training.

```bash
python scripts/train_nmt.py --pairs data/hin.txt
```

10% of the pairs are held out; the validation loss and BLEU are printed after every epoch
and the best checkpoint is saved to `checkpoints/en-hi.pt`. To put the translation on the
page:

```python
from nmt.translate import Translator

hindi = Translator.load("checkpoints/en-hi.pt").translate(result.text)
image = render_page(result, "/System/Library/Fonts/Kohinoor.ttc", lang="hi", translated_text=hindi)
```
