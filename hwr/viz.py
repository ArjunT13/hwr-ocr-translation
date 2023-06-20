"""Drawing helpers"""
from typing import Optional, Sequence

import cv2
import numpy as np


def display_image(image: np.ndarray) -> np.ndarray:
    """grayscale image from either a uint8 image or a normalised model input."""
    image = np.asarray(image)
    if image.ndim == 3 and image.shape[0] == 1:
        image = image[0]
    if image.dtype == np.uint8:
        return image
    # model inputs have ink positive: flip back to dark ink on light paper
    low, high = float(image.min()), float(image.max())
    scaled = (image - low) / (high - low) if high > low else np.zeros_like(image)
    return (255 * (1.0 - scaled)).astype(np.uint8)


def to_rgb(image: np.ndarray) -> np.ndarray:
    image = display_image(image)
    return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB) if image.ndim == 2 else image


def draw_boxes(image: np.ndarray, boxes, color=(255, 0, 0), thickness: int = 2, relative: bool = True,
               labels: Optional[Sequence[str]] = None) -> np.ndarray:
    """Draw (x, y, w, h) boxes on an RGB copy of the image"""
    out = to_rgb(image).copy()
    height, width = out.shape[:2]
    for i, (x, y, w, h) in enumerate(np.asarray(boxes, dtype=np.float64).reshape(-1, 4)):
        if relative:
            x, y, w, h = x * width, y * height, w * width, h * height
        top_left = (int(round(x)), int(round(y)))
        bottom_right = (int(round(x + w)), int(round(y + h)))
        cv2.rectangle(out, top_left, bottom_right, color, thickness)
        if labels is not None:
            cv2.putText(out, str(labels[i]), (top_left[0], max(12, top_left[1] - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    return out

#True-green and Predicted-Red
def predicted_vs_target(inputs: np.ndarray, predicted: np.ndarray, target: np.ndarray) -> np.ndarray:
    pictures = []
    for image, p, t in zip(inputs, predicted, target):
        rgb = draw_boxes(draw_boxes(image, [t], color=(0, 170, 0)), [p], color=(220, 0, 0))
        pictures.append(rgb.transpose(2, 0, 1))
    return np.stack(pictures).astype(np.float32) / 255.0
