"""
Full OCR pipeline
"""
from pathlib import Path
from typing import List, Optional, Sequence, Union

import numpy as np
import torch

from hwr.config import CHECKPOINT_DIR, REGION_MARGIN
from hwr.data.transforms import Box, add_margin, line_input, page_input, to_gray
from hwr.decoding.ctc import decode, greedy_decode
from hwr.segmentation.lines import LineSegmentationParams, detect_lines
from hwr.utils import get_device, load_locator, load_recognizer

from .types import LineResult, PageResult

DEFAULT_LINE_PARAMS = CHECKPOINT_DIR / "line_segmentation.json"


@torch.no_grad()
def locate_region(model, page: np.ndarray, device=None, margin: float = REGION_MARGIN) -> Box:
    device = device or next(model.parameters()).device
    x, placement = page_input(page)
    box = model(torch.from_numpy(x)[None].to(device))[0].float().cpu().numpy()
    # the model predicts on the resized canvas; map the box back to the original page
    return add_margin(placement.box_from_canvas(box), margin)


class HandwritingOCR:
    def __init__(self, recognizer, locator=None, device=None, line_params: Optional[LineSegmentationParams] = None,
                 decoder: str = "beam", beam_width: int = 10, spellchecker=None, region_margin: float = REGION_MARGIN,
                 batch_size: int = 16):
        if decoder not in ("greedy", "beam"):
            raise ValueError("decoder must be 'greedy' or 'beam'")
        self.device = device or get_device("auto")
        self.recognizer = recognizer.to(self.device).eval()
        self.locator = locator.to(self.device).eval() if locator is not None else None
        if line_params is None:
            # use the tuned settings if tune_line_segmentation.py has been run
            line_params = (LineSegmentationParams.load(DEFAULT_LINE_PARAMS) if DEFAULT_LINE_PARAMS.exists()
                           else LineSegmentationParams())
        self.line_params = line_params
        self.decoder = decoder
        self.beam_width = beam_width
        self.spellchecker = spellchecker
        self.region_margin = region_margin
        self.batch_size = batch_size

    @classmethod
    def from_checkpoints(cls, locator_checkpoint=None, recognizer_checkpoint=CHECKPOINT_DIR / "recognizer.pt",
                         device=None, spellcheck: bool = False, line_params_path=None, **kwargs):
        device = device or get_device("auto")
        locator = None
        if locator_checkpoint is not None:
            if not Path(locator_checkpoint).exists():
                raise FileNotFoundError(locator_checkpoint)
            locator = load_locator(locator_checkpoint, device)
        recognizer = load_recognizer(recognizer_checkpoint, device)
        spellchecker = None
        if spellcheck:
            from hwr.decoding.spellcheck import SpellChecker
            spellchecker = SpellChecker.from_nltk()
        if line_params_path is not None:
            kwargs["line_params"] = LineSegmentationParams.load(line_params_path)
        return cls(recognizer, locator, device=device, spellchecker=spellchecker, **kwargs)

    def find_region(self, page: np.ndarray) -> Box:
        if self.locator is None:
            return (0.0, 0.0, 1.0, 1.0)
        return locate_region(self.locator, page, self.device, self.region_margin)

    @torch.no_grad()
    def read_lines(self, line_images: Sequence[np.ndarray]):
        results = []
        for start in range(0, len(line_images), self.batch_size):
            batch = np.stack([line_input(image) for image in line_images[start:start + self.batch_size]])
            logits = self.recognizer(torch.from_numpy(batch).to(self.device)).float().cpu().numpy()
            greedy = greedy_decode(logits)
            beam = decode(logits, "beam", self.beam_width) if self.decoder == "beam" else [None] * len(greedy)
            for g, b in zip(greedy, beam):
                final = b if b is not None else g
                if self.spellchecker is not None:
                    final = self.spellchecker.correct(final)
                results.append((final, g, b))
        return results

    def __call__(self, page: Union[np.ndarray, str, Path], use_locator: bool = True) -> PageResult:
        page = to_gray(page)
        region = self.find_region(page) if use_locator else (0.0, 0.0, 1.0, 1.0)
        boxes, debug = detect_lines(page, region, self.line_params)
        # crop from the full-resolution page, not from the resized working image
        crops = [page[y:y + h, x:x + w] for x, y, w, h in boxes]
        texts = self.read_lines(crops) if crops else []
        lines: List[LineResult] = [LineResult(box=box, image=crop, text=final, greedy=greedy, beam=beam)
                                   for box, crop, (final, greedy, beam) in zip(boxes, crops, texts)]
        debug["region_fraction"] = region
        return PageResult(page, debug["paragraph_box"], lines, debug)
