
# Handwritten Text Extraction and Translation

This project extracts handwritten text from a document, converts it into digital text and translates it from English to Hindi.

The OCR pipeline consists of three main stages: paragraph segmentation, line segmentation and handwritten text recognition. OpenCV is used for line segmentation, while the recognition model uses a CNN with a bidirectional LSTM and CTC loss. The extracted text is then passed to an attention-based encoder-decoder for translation.

## Setup

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Dataset

The OCR models are trained on the [IAM Handwriting Database](https://fki.tic.heia-fr.ch/databases/iam-handwriting-database), which contains handwritten English text from different writers.

## Line Segmentation

Line segmentation is done using OpenCV. The image is first converted to a binary image using an inverted threshold of 80. A horizontal dilation kernel is then used to connect words belonging to the same line. Contours are extracted from the resulting image, and their bounding boxes are adjusted to fit the handwritten text.

The implementation can be found in `hwr/segmentation/lines.py`.

## Paragraph Segmentation

Before extracting individual lines, we need to identify the handwritten region of the document.

For this, the initial layers of a pretrained ResNet-34 are used as a feature extractor, followed by two fully connected layers. The model predicts the bounding box of the handwritten region as four normalised coordinates (x, y, w, h) and is trained using mean squared error.

To train the model:

```bash
python scripts/train_paragraph.py
```

For a quick test run:

```bash
python scripts/train_paragraph.py --epochs 2 --max-items 16
```

The trained model is saved to `checkpoints/paragraph.pt`.

## Handwritten Text Recognition

The recognition model consists of a CNN followed by a two-layer bidirectional LSTM.

Each line image is resized to 64 x 1024 before being passed through the CNN. The resulting feature map has dimensions 128 x 8 x 256. Its columns are treated as a sequence of 256 time steps and passed to the BiLSTM, which predicts one of 79 characters or a CTC blank at each step.

CTC loss is used during training since the exact alignment between characters and their positions in the image is not known.

```bash
python scripts/train_recognizer.py
```

The model with the lowest character error rate (CER) on the validation set is saved to `checkpoints/recognizer.pt`. Once training is complete, the model is evaluated on the test set using both greedy and beam search decoding.

### Decoding and Spell Checking

Two decoding methods are implemented:

- Greedy decoding
- CTC prefix beam search

An optional spell checker is also included to correct incorrectly recognised words. It uses word frequencies from NLTK's Brown corpus, which is downloaded on the first run.

The decoding and spell-checking implementations are available in `hwr/decoding/`.

## Running the OCR Pipeline

Once both models have been trained, the complete OCR pipeline can be used as follows:

```python
from pipeline.ocr import HandwritingOCR

ocr = HandwritingOCR.from_checkpoints(
    "checkpoints/paragraph.pt",
    "checkpoints/recognizer.pt",
    spellcheck=True
)

result = ocr("page.png")
print(result.text)
```

This identifies the handwritten region, extracts individual lines and returns the recognised text.

## Generating the Digitised Document

The recognised text can also be placed back onto the original document in place of the handwriting.

```python
import cv2
from pipeline.render import render_page

image = render_page(
    result,
    "/System/Library/Fonts/Supplemental/Arial.ttf"
)

cv2.imwrite("digitised.png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
```

Any suitable TrueType font can be used for English. For Hindi, use a font that supports Devanagari, such as Kohinoor or Noto Sans Devanagari.

Hindi rendering also requires Pillow with Raqm support. This can be checked using:

```bash
python -c "from PIL import features; print(features.check('raqm'))"
```

On macOS, FriBidi can be installed using:

```bash
brew install fribidi
```

## English to Hindi Translation

For translation, a GRU-based encoder-decoder with an attention mechanism is used.

The model is trained on English-Hindi sentence pairs, which can be obtained from [ManyThings](https://www.manythings.org/anki/). The sentences are converted to lowercase, and quotes, digits and punctuation are removed during preprocessing.

To train the translation model:

```bash
python scripts/train_nmt.py --pairs data/hin.txt
```

10% of the dataset is reserved for validation. The validation loss and BLEU score are calculated after each epoch, and the best model is saved to `checkpoints/en-hi.pt`.

The extracted text can then be translated and rendered onto the original document:

```python
from nmt.translate import Translator

translator = Translator.load("checkpoints/en-hi.pt")
hindi = translator.translate(result.text)

image = render_page(
    result,
    "/System/Library/Fonts/Kohinoor.ttc",
    lang="hi",
    translated_text=hindi
)
```
