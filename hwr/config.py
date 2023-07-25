"""Paths, image sizes, character set and training defaults."""
import string
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data"
IAM_ROOT = DATA_ROOT / "iam"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"

# sizes are (height, width)
PAGE_SIZE = (448, 320)    # page as fed to the paragraph model
LINE_SIZE = (64, 1024)    # line image as fed to the recogniser
LINE_MARGIN = 4           # white border kept around the text of a line

# line segmentation
REGION_MARGIN = 0.02      # margin added around the handwritten region (fraction of the page)
WORK_WIDTH = 1000         # the region is resized to this width before segmenting it

# characters used in the IAM transcriptions;
IAM_PUNCTUATION = "!\"#&'()*+,-./:;?"
CHARSET = " " + string.digits + string.ascii_letters + IAM_PUNCTUATION
BLANK = 0
NUM_CLASSES = len(CHARSET) + 1


@dataclass
class LocatorConfig:
    epochs: int = 100
    batch_size: int = 16
    lr: float = 3e-4
    weight_decay: float = 1e-5
    stages: int = 1             
    hidden: int = 64            # dense layers
    dropout: float = 0.3
    max_shift: float = 0.05     # augmentation: random shift
    max_zoom: float = 0.1       # augmentation: random zoom in or out


@dataclass
class RecognizerConfig:
    epochs: int = 95
    batch_size: int = 16
    lr: float = 3e-4
    weight_decay: float = 1e-5
    lr_patience: int = 5      
    clip_norm: float = 5.0
    stages: int = 2             # ResNet-34 stages used for features
    lstm_hidden: int = 256
    lstm_layers: int = 2
    dropout: float = 0.3
    augment: bool = True


@dataclass
class NMTConfig:
    epochs: int = 20
    batch_size: int = 64
    lr: float = 1e-3
    embed_dim: int = 256
    hidden_dim: int = 512
    dropout: float = 0.1
    max_len: int = 30           # skip sentence pairs longer than this (in words)
    min_freq: int = 1           # words seen fewer times become <unk>
    val_fraction: float = 0.1   # held out for validation and BLEU
    clip_norm: float = 1.0
