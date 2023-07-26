import warnings
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, features


PixelBox = Tuple[int, int, int, int]

def raqm_available() -> bool:
    return bool(features.check("raqm"))


def load_font(path: str, size: int):
    engine = ImageFont.Layout.RAQM if raqm_available() else ImageFont.Layout.BASIC
    return ImageFont.truetype(path, size=max(1, int(size)), layout_engine=engine)


def erase_handwriting(page: np.ndarray, region: PixelBox, threshold: int = 80, dilate_px: int = 3,
                      margin: int = 8) -> np.ndarray:
    """Paint over the ink inside `region` (plus a margin) with the paper colour. Returns RGB.

    Using the ink mask rather than filling the line boxes also removes strokes that stick
    out of the boxes, like long descenders.
    """
    gray = page if page.ndim == 2 else cv2.cvtColor(page, cv2.COLOR_RGB2GRAY)
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB) if page.ndim == 2 else page.copy()
    H, W = gray.shape
    x, y, w, h = region
    x1, y1 = max(0, x - margin), max(0, y - margin)
    x2, y2 = min(W, x + w + margin), min(H, y + h + margin)
    patch = gray[y1:y2, x1:x2]
    if patch.size == 0:
        return rgb
    ink = (patch <= max(threshold, 150)).astype(np.uint8)      # a higher threshold catches faint stroke edges
    if dilate_px > 0:
        ink = cv2.dilate(ink, np.ones((2 * dilate_px + 1, 2 * dilate_px + 1), np.uint8))
    paper = patch[patch > max(threshold, 150)]
    colour = int(np.median(paper)) if paper.size else 255
    region_rgb = rgb[y1:y2, x1:x2]
    region_rgb[ink > 0] = colour
    return rgb


def text_width(font, text: str) -> float:
    return float(font.getlength(text))


def fit_font_size(text: str, font_path: str, box_w: int, box_h: int, height_fill: float = 0.75,
                  min_size: int = 6) -> int:
    """Largest font size (at most height_fill * box height) at which the text fits the box width."""
    size = max(min_size, int(box_h * height_fill))
    while size > min_size and text_width(load_font(font_path, size), text) > box_w:
        size = int(size * 0.9)
    return max(min_size, size)


def reflow(text: str, boxes: Sequence[PixelBox], font) -> List[str]:
    """Split `text` over the line boxes, filling each box in proportion to its width.

    A translation doesn't line up with the original lines, so the whole paragraph is
    translated and then spread over the boxes.
    """
    words = text.split()
    if not boxes:
        return []
    capacity = sum(b[2] for b in boxes)
    total = text_width(font, " ".join(words))
    fill = min(1.0, total / capacity * 1.05) if capacity else 1.0
    lines, i = [], 0
    for k, (_, _, w, _) in enumerate(boxes):
        if k == len(boxes) - 1:
            lines.append(" ".join(words[i:]))
            break
        line: List[str] = []
        while i < len(words):
            candidate = " ".join(line + [words[i]])
            if line and text_width(font, candidate) > w * fill:
                break
            line.append(words[i])
            i += 1
        lines.append(" ".join(line))
    return lines


def draw_lines(image_rgb: np.ndarray, boxes: Sequence[PixelBox], texts: Sequence[str], font_path: str,
               size: Optional[int] = None, colour=(25, 25, 25), height_fill: float = 0.75) -> np.ndarray:
    """Draw one string per box, left-aligned and vertically centred. size=None fits each box."""
    canvas = Image.fromarray(image_rgb)
    draw = ImageDraw.Draw(canvas)
    for (x, y, w, h), text in zip(boxes, texts):
        if not text:
            continue
        font_size = size or fit_font_size(text, font_path, w, h, height_fill)
        font = load_font(font_path, font_size)
        while font_size > 6 and text_width(font, text) > w * 1.15:      # shrink lines that are far too long
            font_size = int(font_size * 0.9)
            font = load_font(font_path, font_size)
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        draw.text((x - left, y + (h - (bottom - top)) / 2 - top), text, font=font, fill=colour)
    return np.asarray(canvas)


def render_page(result, font_path: str, lang: str = "en", translated_text: Optional[str] = None,
                threshold: int = 80) -> np.ndarray:
    """Page (RGB) with the handwriting replaced by the recognised or the translated text.

    `result` is a PageResult from the OCR pipeline and `font_path` a .ttf/.ttc font file (for
    Hindi it must contain Devanagari). Without `translated_text`, each line box gets its own
    recognised line.
    """
    if lang == "hi" and not raqm_available():
        warnings.warn("Pillow was built without Raqm, so Indic text will not be shaped correctly "
                      "(on macOS: brew install fribidi, then reinstall Pillow).", stacklevel=2)
    page_rgb = erase_handwriting(result.page, result.paragraph_box, threshold=threshold)
    boxes = result.line_boxes
    if not boxes:
        return page_rgb
    if translated_text is None:
        return draw_lines(page_rgb, boxes, [line.text for line in result.lines], font_path)
    # one font size for the whole translated paragraph so it looks even
    size = max(6, int(float(np.median([b[3] for b in boxes])) * (0.65 if lang == "hi" else 0.7)))
    font = load_font(font_path, size)
    texts = reflow(translated_text, boxes, font)
    while size > 6 and any(text_width(font, t) > b[2] * 1.15 for t, b in zip(texts, boxes)):
        size = int(size * 0.9)
        font = load_font(font_path, size)
        texts = reflow(translated_text, boxes, font)
    return draw_lines(page_rgb, boxes, texts, font_path, size=size)
