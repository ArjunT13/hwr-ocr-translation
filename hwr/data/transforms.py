"""
Boxes are (x, y, w, h): `Box` in fractions of the image size, `PixelBox` in pixels.
"""
from __future__ import annotations

import html
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from ..config import CHARSET, LINE_MARGIN, LINE_SIZE, PAGE_SIZE

Box = Tuple[float, float, float, float]
PixelBox = Tuple[int, int, int, int]

CHAR_TO_CLASS = {c: i + 1 for i, c in enumerate(CHARSET)}  

#Convert to grayscale
def to_gray(image: Union[np.ndarray, str, Path]) -> np.ndarray:
    if isinstance(image, (str, Path)):
        loaded = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
        if loaded is None:
            raise FileNotFoundError(f"image not found: {image}")
        return loaded
    array = np.asarray(image)
    if array.ndim == 3:
        channels = array.shape[2]
        if channels == 4:
            array = cv2.cvtColor(array, cv2.COLOR_BGRA2GRAY)
        elif channels == 3:
            array = cv2.cvtColor(array, cv2.COLOR_BGR2GRAY)
        else:
            array = array[..., 0]
    if array.dtype != np.uint8:
        array = array.astype(np.float32)
        if array.size and array.max() <= 1.0:
            array = array * 255.0
        array = np.clip(array, 0, 255).astype(np.uint8)
    return array


@dataclass(frozen=True)
class Placement:
    left: int
    top: int
    width: int
    height: int
    canvas: Tuple[int, int]        # (height, width)

    def box_to_canvas(self, box: Sequence[float]) -> Box:
        x, y, w, h = box
        H, W = self.canvas
        return ((self.left + x * self.width) / W, (self.top + y * self.height) / H,
                w * self.width / W, h * self.height / H)

    def box_from_canvas(self, box: Sequence[float]) -> Box:
        x, y, w, h = box
        H, W = self.canvas
        return ((x * W - self.left) / self.width, (y * H - self.top) / self.height,
                w * W / self.width, h * H / self.height)


def fit_to_canvas(gray: np.ndarray, size: Tuple[int, int], anchor: str = "center",
                  fill: int = 255, margin: int = 0) -> Tuple[np.ndarray, Placement]:
    if anchor not in ("center", "left"):
        raise ValueError("anchor must be 'center' or 'left'")
    H, W = size
    h, w = gray.shape[:2]
    if h == 0 or w == 0:
        raise ValueError("Cannot fit an empty image")
    inner_h, inner_w = H - 2 * margin, W - 2 * margin
    scale = min(inner_h / h, inner_w / w)
    new_w = min(inner_w, max(1, int(round(w * scale))))
    new_h = min(inner_h, max(1, int(round(h * scale))))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(gray, (new_w, new_h), interpolation=interpolation)
    left = margin + ((inner_w - new_w) // 2 if anchor == "center" else 0)
    top = margin + (inner_h - new_h) // 2
    canvas = np.full((H, W), fill, dtype=np.uint8)
    canvas[top:top + new_h, left:left + new_w] = resized
    return canvas, Placement(left, top, new_w, new_h, (H, W))


def normalize(gray: np.ndarray) -> np.ndarray:
    x = 1.0 - gray.astype(np.float32) / 255.0
    std = float(x.std())
    x = (x - float(x.mean())) / (std if std > 1e-6 else 1.0)
    return x[None].astype(np.float32)


def page_input(page: np.ndarray, size: Tuple[int, int] = PAGE_SIZE) -> Tuple[np.ndarray, Placement]:
    canvas, placement = fit_to_canvas(to_gray(page), size, anchor="center")
    return normalize(canvas), placement


def line_input(line: np.ndarray, size: Tuple[int, int] = LINE_SIZE) -> np.ndarray:
    canvas, _ = fit_to_canvas(to_gray(line), size, anchor="left", margin=LINE_MARGIN)
    return normalize(canvas)


def clip_box(box: Sequence[float]) -> Box:
    x, y, w, h = (float(v) for v in box)
    x1, y1 = min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0)
    x2, y2 = min(max(x + w, 0.0), 1.0), min(max(y + h, 0.0), 1.0)
    return (x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1))


def add_margin(box: Sequence[float], margin: float) -> Box:
    x, y, w, h = box
    return clip_box((x - margin, y - margin, w + 2 * margin, h + 2 * margin))


def box_to_pixels(box: Sequence[float], width: int, height: int) -> PixelBox:
    x, y, w, h = clip_box(box)
    x1, y1 = int(round(x * width)), int(round(y * height))
    x2, y2 = int(round((x + w) * width)), int(round((y + h) * height))
    return (x1, y1, max(0, x2 - x1), max(0, y2 - y1))


def pixels_to_box(box: Sequence[int], width: int, height: int) -> Box:
    x, y, w, h = box
    return (x / width, y / height, w / width, h / height)


def crop(image: np.ndarray, box: Sequence[float]) -> np.ndarray:
    x, y, w, h = box_to_pixels(box, image.shape[1], image.shape[0])
    return image[y:y + h, x:x + w]


def union_box(boxes: Sequence[Sequence[int]]) -> Optional[PixelBox]:
    if not boxes:
        return None
    x1 = min(b[0] for b in boxes)
    y1 = min(b[1] for b in boxes)
    x2 = max(b[0] + b[2] for b in boxes)
    y2 = max(b[1] + b[3] for b in boxes)
    return (x1, y1, x2 - x1, y2 - y1)


def clean_transcription(text: str) -> str:
    # some IAM transcriptions are HTML-escaped twice ("&amp;quot;")
    previous = None
    while previous != text:
        previous, text = text, html.unescape(text)
    return " ".join(text.split())


def encode_text(text: str) -> np.ndarray:
    """Text -> class ids. Characters that are not in CHARSET are dropped."""
    return np.array([CHAR_TO_CLASS[c] for c in text if c in CHAR_TO_CLASS], dtype=np.int64)


def decode_classes(classes: Sequence[int]) -> str:
    return "".join(CHARSET[int(c) - 1] for c in classes if 1 <= int(c) <= len(CHARSET))


class _Randomised:
    def __init__(self, seed: Optional[int] = None):
        self._own_rng = random.Random(seed) if seed is not None else None

    @property
    def rng(self):
        return self._own_rng if self._own_rng is not None else random


def _jitter_contrast(gray: np.ndarray, rng, strength: float = 0.25) -> np.ndarray:
    alpha = rng.uniform(1.0 - strength, 1.0 + strength)
    beta = rng.uniform(-30, 30)
    mean = float(gray.mean())
    return np.clip((gray.astype(np.float32) - mean) * alpha + mean + beta, 0, 255).astype(np.uint8)

#(page canvas, region box) -> (model input, target box).
class PageTransform(_Randomised):
    def __init__(self, augment: bool = False, max_shift: float = 0.05, max_zoom: float = 0.1,
                 seed: Optional[int] = None):
        self.augment = augment
        self.max_shift = max_shift
        self.max_zoom = max_zoom
        super().__init__(seed)

    def __call__(self, canvas: np.ndarray, box: Sequence[float]):
        box = tuple(float(v) for v in np.asarray(box, dtype=np.float64).reshape(-1)[:4])
        if self.augment:
            H, W = canvas.shape
            zoom = self.rng.uniform(1.0 - self.max_zoom, 1.0 + self.max_zoom)
            dx = self.rng.uniform(-self.max_shift, self.max_shift)
            dy = self.rng.uniform(-self.max_shift, self.max_shift)
            # zoom around the centre, then shift: u' = zoom * u + (1 - zoom) / 2 + d
            matrix = np.array([[zoom, 0, (1 - zoom) * W / 2 + dx * W],
                               [0, zoom, (1 - zoom) * H / 2 + dy * H]], dtype=np.float32)
            canvas = cv2.warpAffine(canvas, matrix, (W, H), flags=cv2.INTER_LINEAR, borderValue=255)
            x, y, w, h = box
            box = clip_box((zoom * x + (1 - zoom) / 2 + dx, zoom * y + (1 - zoom) / 2 + dy, zoom * w, zoom * h))
            canvas = _jitter_contrast(canvas, self.rng)
        return normalize(canvas), np.asarray(box, dtype=np.float32)

#(line canvas, transcription) -> (model input, class ids).
class LineTransform(_Randomised):
    def __init__(self, augment: bool = False, size: Tuple[int, int] = LINE_SIZE, seed: Optional[int] = None):
        self.augment = augment
        self.size = (int(size[0]), int(size[1]))
        super().__init__(seed)

    def _distort(self, canvas: np.ndarray) -> np.ndarray:
        rng = self.rng
        H, W = canvas.shape
        rows = np.flatnonzero((canvas < 200).any(axis=1))
        cols = np.flatnonzero((canvas < 200).any(axis=0))
        if len(rows) == 0:
            return canvas
        x1, x2, y1, y2 = cols[0], cols[-1] + 1, rows[0], rows[-1] + 1
        centre = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
        slant = rng.uniform(-0.3, 0.3)
        angle = np.deg2rad(rng.uniform(-1.0, 1.0))
        rotate = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        linear = rotate @ np.array([[1.0, slant], [0.0, 1.0]]) @ np.diag([rng.uniform(0.85, 1.0),
                                                                          rng.uniform(0.85, 1.0)])
        corners = np.array([[x1, y1], [x2, y1], [x1, y2], [x2, y2]], dtype=np.float64) - centre
        moved = corners @ linear.T
        extent = moved.max(axis=0) - moved.min(axis=0)
        b = 2
        room = np.array([W - 2 * b, H - 2 * b], dtype=np.float64)
        if (extent > room).any():
            linear = linear * float((room / np.maximum(extent, 1e-6)).min())
            moved = corners @ linear.T
        l, h = -moved.min(axis=0), room - moved.max(axis=0)   # where the centre can go
        target = np.array([centre[0] + rng.uniform(-0.01, 0.01) * W, centre[1] + rng.uniform(-2, 2)])
        target = np.clip(target, l + b, h + b)
        offset = target - linear @ centre
        matrix = np.hstack([linear, offset[:, None]]).astype(np.float32)
        canvas = cv2.warpAffine(canvas, matrix, (W, H), flags=cv2.INTER_LINEAR, borderValue=255)
        thickness = rng.random()
        if thickness < 0.2:
            canvas = cv2.erode(canvas, np.ones((2, 2), np.uint8))    
        elif thickness < 0.4:
            canvas = cv2.dilate(canvas, np.ones((2, 2), np.uint8)) 
        if rng.random() < 0.2:
            canvas = cv2.GaussianBlur(canvas, (3, 3), 0)
        return _jitter_contrast(canvas, rng)

    def __call__(self, canvas: np.ndarray, text: str):
        canvas = np.asarray(canvas)
        if canvas.shape[:2] != self.size:
            canvas, _ = fit_to_canvas(to_gray(canvas), self.size, anchor="left", margin=LINE_MARGIN)
        if self.augment:
            canvas = self._distort(canvas)
        return normalize(canvas), encode_text(text)
