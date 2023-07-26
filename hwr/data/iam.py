"""
IAM Handwriting Database: XML parsing, dataset splits.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from ..config import IAM_ROOT, PAGE_SIZE
from .transforms import PixelBox, clean_transcription, fit_to_canvas, pixels_to_box, union_box

SPLITS: Dict[str, Tuple[str, ...]] = {
    "train": ("trainset", "validationset2"),
    "val": ("validationset1",),
    "test": ("testset",),
}
SPLIT_FILES = ("trainset", "validationset1", "validationset2", "testset")


@dataclass
class Line:
    id: str
    text: str
    box: Optional[PixelBox]


@dataclass
class Form:
    id: str
    width: int
    height: int
    lines: List[Line] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(line.text for line in self.lines)

    @property
    def region(self) -> Optional[PixelBox]:
        """Box around all the handwritten lines."""
        return union_box([line.box for line in self.lines if line.box is not None])

    def region_fraction(self):
        region = self.region
        return None if region is None else pixels_to_box(region, self.width, self.height)

    def line_fractions(self) -> np.ndarray:
        boxes = [pixels_to_box(line.box, self.width, self.height) for line in self.lines if line.box is not None]
        return np.asarray(boxes, dtype=np.float32).reshape(-1, 4)


def _component_box(element: ET.Element) -> Optional[PixelBox]:
    # a line's box is the union of its character components (<cmp> elements)
    boxes = [(int(c.get("x")), int(c.get("y")), int(c.get("width")), int(c.get("height")))
             for c in element.iter("cmp")]
    return union_box(boxes)


def parse_form_xml(path) -> Form:
    root = ET.parse(path).getroot()
    form = Form(root.get("id"), int(root.get("width")), int(root.get("height")))
    for line in root.iter("line"):
        form.lines.append(Line(line.get("id"), clean_transcription(line.get("text", "")), _component_box(line)))
    return form


def _form_id(line_id: str) -> str:
    return "-".join(line_id.split("-")[:2])


class IAMIndex:
    def __init__(self, root=IAM_ROOT):
        self.root = Path(root)
        xml_files = sorted((self.root / "xml").rglob("*.xml"))
        if not xml_files:
            raise FileNotFoundError(f"No IAM annotations found in {self.root / 'xml'}.")
        self.forms: Dict[str, Form] = {}
        for path in xml_files:
            form = parse_form_xml(path)
            self.forms[form.id] = form
        self.form_files = {p.stem: str(p) for p in (self.root / "forms").rglob("*.png")}
        self.line_files = {p.stem: str(p) for p in (self.root / "lines").rglob("*.png")}
        self.split_of_line: Dict[str, str] = {}
        for name in SPLIT_FILES:
            path = next(iter((self.root / "splits").rglob(f"{name}.txt")), None)
            if path is None:
                raise FileNotFoundError(f"Missing {name}.txt below {self.root / 'splits'}")
            for entry in path.read_text().split():
                self.split_of_line[entry] = name

    def _in_split(self, entry_id: str, split: str) -> bool:
        files = SPLITS[split]
        if self.split_of_line.get(entry_id) in files:
            return True
        return self.split_of_line.get(_form_id(entry_id)) in files   # some split lists name whole forms

    def lines(self, split: str) -> List[Tuple[Line, Form]]:
        out = []
        for form_id in sorted(self.forms):
            form = self.forms[form_id]
            for line in form.lines:
                if line.id in self.line_files and self._in_split(line.id, split):
                    out.append((line, form))
        return out

    def forms_in(self, split: str) -> List[Form]:
        out = []
        for form_id in sorted(self.forms):
            form = self.forms[form_id]
            if form_id in self.form_files and form.region is not None and \
                    any(self._in_split(line.id, split) for line in form.lines):
                out.append(form)
        return out


#Line
class LineDataset:
    def __init__(self, split: str, root=IAM_ROOT, transform: Optional[Callable] = None,
                 max_items: Optional[int] = None):
        index = IAMIndex(root)
        self.items = [(index.line_files[line.id], line.text) for line, _ in index.lines(split) if line.text]
        self.items = self.items[:max_items]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        path, text = self.items[i]
        image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if image is None or image.size == 0:      # a few IAM images are broken
            image, text = np.full((64, 64), 255, np.uint8), ""
        return self.transform(image, text) if self.transform else (image, text)

#Page
class PageDataset:
    """Pages fitted to PAGE_SIZE, with the handwritten region as a box on the fitted page."""

    def __init__(self, split: str, root=IAM_ROOT, transform: Optional[Callable] = None,
                 max_items: Optional[int] = None, size=PAGE_SIZE):
        index = IAMIndex(root)
        self.items = [(index.form_files[form.id], form.region_fraction()) for form in index.forms_in(split)]
        self.items = self.items[:max_items]
        self.transform = transform
        self.size = size

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        path, region = self.items[i]
        canvas, placement = fit_to_canvas(cv2.imread(path, cv2.IMREAD_GRAYSCALE), self.size)
        box = np.asarray(placement.box_to_canvas(region), dtype=np.float32)
        return self.transform(canvas, box) if self.transform else (canvas, box)

#Form
class FormDataset:
    def __init__(self, split: str, root=IAM_ROOT, max_items: Optional[int] = None):
        self.index = IAMIndex(root)
        self.forms = self.index.forms_in(split)[:max_items]

    def __len__(self) -> int:
        return len(self.forms)

    def __getitem__(self, i: int) -> Tuple[np.ndarray, Form]:
        form = self.forms[i]
        page = cv2.imread(self.index.form_files[form.id], cv2.IMREAD_GRAYSCALE)
        if page is None:
            raise FileNotFoundError(self.index.form_files[form.id])
        return page, form

