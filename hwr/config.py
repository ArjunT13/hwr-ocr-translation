"""Paths, image sizes and the character set."""
import string
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data"
IAM_ROOT = DATA_ROOT / "iam"

# sizes are (height, width)
PAGE_SIZE = (448, 320)    # page as fed to the paragraph model
LINE_SIZE = (64, 1024)    # line image as fed to the recogniser
LINE_MARGIN = 4           # white border kept around the text of a line

# characters used in the IAM transcriptions;
IAM_PUNCTUATION = "!\"#&'()*+,-./:;?"
CHARSET = " " + string.digits + string.ascii_letters + IAM_PUNCTUATION
BLANK = 0
NUM_CLASSES = len(CHARSET) + 1
