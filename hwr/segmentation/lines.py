"""
Line segmentation using OpenCV.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ..config import WORK_WIDTH
from ..data.transforms import box_to_pixels, to_gray

PixelBox = Tuple[int, int, int, int]


@dataclass
class LineSegmentationParams:
    threshold: int = 80
    kernel_width: int = 50
    kernel_height: int = 3
    iterations: int = 1
    min_width: int = 20
    min_height: int = 8
    merge_overlap: float = 0.5  # merge boxes on the same line (0 = off)
    pad: float = 0.15           # fraction of median line height


def binarize(gray: np.ndarray, params: LineSegmentationParams) -> np.ndarray:
    # ink (darker than the threshold) becomes white, paper black
    _, binary = cv2.threshold(gray, params.threshold, 255, cv2.THRESH_BINARY_INV)
    return binary


def dilate(binary: np.ndarray, params: LineSegmentationParams) -> np.ndarray:
    kh = max(1, int(params.kernel_height))
    kw = max(1, int(params.kernel_width))
    kernel = np.ones((kh, kw), np.uint8)
    return cv2.dilate(binary, kernel, iterations=params.iterations)


def _tight_box(
    binary: np.ndarray,
    box: PixelBox,
    local_mask: Optional[np.ndarray] = None,
) -> Optional[PixelBox]:
    x, y, w, h = box
    crop = binary[y:y + h, x:x + w] > 0
    if local_mask is not None:
        crop = crop & (local_mask > 0)

    ys, xs = np.nonzero(crop)
    if len(xs) == 0:
        return None

    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())
    return (x + x_min, y + y_min, x_max - x_min + 1, y_max - y_min + 1)


def _union(a: PixelBox, b: PixelBox) -> PixelBox:
    x1 = min(a[0], b[0])
    y1 = min(a[1], b[1])
    x2 = max(a[0] + a[2], b[0] + b[2])
    y2 = max(a[1] + a[3], b[1] + b[3])
    return (x1, y1, x2 - x1, y2 - y1)


def merge_same_line(boxes: List[PixelBox], overlap: float) -> List[PixelBox]:
    boxes = list(boxes)

    while True:
        did_merge = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a = boxes[i]
                b = boxes[j]
                shared_h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])

                if shared_h > overlap * min(a[3], b[3]):
                    boxes[i] = _union(a, b)
                    boxes.pop(j)
                    did_merge = True
                    break
            if did_merge:
                break

        if not did_merge:
            break

    return boxes


def _clip(box: PixelBox, width: int, height: int) -> PixelBox:
    x, y, w, h = box
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(width, x + w)
    y2 = min(height, y + h)
    return (x1, y1, max(0, x2 - x1), max(0, y2 - y1))


def find_line_boxes(
    image,
    params: Optional[LineSegmentationParams] = None,
    return_debug: bool = False,
):
    if params is None:
        params = LineSegmentationParams()

    gray = to_gray(image)
    height, width = gray.shape

    binary = binarize(gray, params)
    dilated = dilate(binary, params)

    contours = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
    raw_boxes: List[PixelBox] = []
    boxes: List[PixelBox] = []

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        raw_box = (int(x), int(y), int(w), int(h))
        raw_boxes.append(raw_box)

        mask = np.zeros((h, w), np.uint8)
        cv2.drawContours(mask, [contour], -1, 255, thickness=-1, offset=(-x, -y))

        tight = _tight_box(binary, raw_box, mask)
        if tight is not None and tight[2] * tight[3] >= 4:  # ignore tiny specks
            boxes.append(tight)

    # a word gap wider than the kernel splits a line; merge the pieces back
    # (before the size filter, so dots and short words join their line)
    if params.merge_overlap > 0:
        boxes = merge_same_line(boxes, params.merge_overlap)

    boxes = [
        b for b in boxes
        if b[2] >= params.min_width and b[3] >= params.min_height
    ]

    if boxes and params.pad > 0:
        median_h = float(np.median([b[3] for b in boxes]))
        pad = int(round(params.pad * median_h))
        padded = []
        for x, y, w, h in boxes:
            padded.append(_clip((x - pad, y - pad, w + 2 * pad, h + 2 * pad), width, height))
        boxes = padded

    boxes.sort(key=lambda b: (b[1], b[0]))

    if return_debug:
        debug_info = {
            "gray": gray,
            "binary": binary,
            "dilated": dilated,
            "contour_boxes": raw_boxes,
        }
        return boxes, debug_info

    return boxes


def detect_lines(
    page: np.ndarray,
    region: Sequence[float] = (0.0, 0.0, 1.0, 1.0),
    params: Optional[LineSegmentationParams] = None,
    work_width: int = WORK_WIDTH,
):
    page = to_gray(page)
    H, W = page.shape
    x0, y0, w0, h0 = box_to_pixels(region, W, H)

    paragraph = page[y0:y0 + h0, x0:x0 + w0]
    debug: Dict[str, Any] = {
        "paragraph": paragraph,
        "paragraph_box": (x0, y0, w0, h0),
    }

    if paragraph.size == 0:
        return [], debug

    scale = work_width / paragraph.shape[1]
    new_h = max(1, int(round(paragraph.shape[0] * scale)))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    working = cv2.resize(paragraph, (work_width, new_h), interpolation=interp)

    boxes, steps = find_line_boxes(working, params, return_debug=True)
    debug.update(steps)
    debug["working_image"] = working
    debug["working_boxes"] = boxes
    debug["scale"] = scale

    # map boxes back to original page coordinates, rounding outward to keep all ink
    on_page: List[PixelBox] = []
    for x, y, w, h in boxes:
        x1 = max(0, x0 + int(np.floor(x / scale)))
        y1 = max(0, y0 + int(np.floor(y / scale)))
        x2 = min(W, x0 + int(np.ceil((x + w) / scale)))
        y2 = min(H, y0 + int(np.ceil((y + h) / scale)))
        if x2 > x1 and y2 > y1:
            on_page.append((x1, y1, x2 - x1, y2 - y1))

    return on_page, debug