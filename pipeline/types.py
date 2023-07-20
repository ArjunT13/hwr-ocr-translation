"""Result objects returned by the OCR pipeline."""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

PixelBox = Tuple[int, int, int, int]   # x, y, w, h on the page


@dataclass
class LineResult:
    box: PixelBox
    image: np.ndarray             # the cropped part
    text: str                     # final text
    greedy: str = ""              # greedy decoding
    beam: Optional[str] = None    # beam search decoding


@dataclass
class PageResult:
    page: np.ndarray
    paragraph_box: PixelBox
    lines: List[LineResult] = field(default_factory=list)
    debug: Dict[str, Any] = field(default_factory=dict)

    @property
    def text(self) -> str:
        return "\n".join(line.text for line in self.lines)

    @property
    def line_boxes(self) -> List[PixelBox]:
        return [line.box for line in self.lines]
