"""
IAM Handwriting Database: XML parsing, dataset splits.
"""
from __future__ import annotations

import json
import os
import shutil
import tarfile
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from ..config import IAM_ROOT, LINE_MARGIN, LINE_SIZE, PAGE_SIZE
from .transforms import PixelBox, Placement, clean_transcription, fit_to_canvas, pixels_to_box, union_box

PathLike = Union[str, os.PathLike]

CACHE_VERSION = 2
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
    def __init__(self, root: PathLike = IAM_ROOT, verbose: bool = True):
        self.root = Path(root)
        cache = self.root / "cache" / "index.json"
        if cache.exists():
            data = json.loads(cache.read_text())
            if data.get("version") == CACHE_VERSION:
                self._load(data)
                return
        self._build(verbose)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(self._dump()))

    def _build(self, verbose: bool) -> None:
        xml_files = sorted((self.root / "xml").rglob("*.xml"))
        if not xml_files:
            raise FileNotFoundError(f"No IAM annotations found in {self.root / 'xml'}.")
        if verbose:
            print(f"Indexing IAM: {len(xml_files)} forms ...", flush=True)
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

    def _dump(self) -> dict:
        return {"version": CACHE_VERSION, "forms": [asdict(f) for f in self.forms.values()],
                "form_files": self.form_files, "line_files": self.line_files, "splits": self.split_of_line}

    def _load(self, data: dict) -> None:
        self.forms = {}
        for f in data["forms"]:
            lines = [Line(entry["id"], entry["text"], tuple(entry["box"]) if entry["box"] else None)
                     for entry in f["lines"]]
            self.forms[f["id"]] = Form(f["id"], f["width"], f["height"], lines)
        self.form_files = data["form_files"]
        self.line_files = data["line_files"]
        self.split_of_line = data["splits"]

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


def _cached_images(root: Path, name: str, ids: List[str], paths: Dict[str, str], size, anchor: str,
                   verbose: bool, margin: int = 0):
    cache = root / "cache"
    array_path = cache / f"{name}_{size[0]}x{size[1]}.npy"
    meta_path = cache / f"{name}_{size[0]}x{size[1]}.json"
    if array_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("ids") == ids and meta.get("version") == CACHE_VERSION:
            return array_path, meta["placements"]
    cache.mkdir(parents=True, exist_ok=True)
    if verbose:
        print(f"Resizing {len(ids)} {name[:-1]} images to {size[0]}x{size[1]} (only done once) ...", flush=True)
    tmp = array_path.with_name(array_path.stem + ".partial.npy")
    images = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(len(ids), *size))
    placements = []
    for i, item_id in enumerate(ids):
        image = cv2.imread(paths[item_id], cv2.IMREAD_GRAYSCALE)
        if image is None or image.size == 0:
            images[i] = 255
            placements.append(None)
        else:
            canvas, placement = fit_to_canvas(image, size, anchor=anchor, margin=margin)
            images[i] = canvas
            placements.append(asdict(placement))
        if verbose and (i + 1) % 2000 == 0:
            print(f"  {i + 1}/{len(ids)}", flush=True)
    images.flush()
    del images
    os.replace(tmp, array_path)
    meta_path.write_text(json.dumps({"version": CACHE_VERSION, "ids": ids, "placements": placements}))
    return array_path, placements


class _MemmapDataset:
    _array_path: Path

    def __init__(self):
        self._images = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_images"] = None
        return state

    def _image(self, row: int) -> np.ndarray:
        if self._images is None:
            self._images = np.load(self._array_path, mmap_mode="r")
        return np.array(self._images[row])

#Line
class LineDataset(_MemmapDataset):
    def __init__(self, split: str, root: PathLike = IAM_ROOT, transform: Optional[Callable] = None,
                 max_items: Optional[int] = None, size=LINE_SIZE, verbose: bool = True):
        super().__init__()
        index = IAMIndex(root, verbose)
        everything = [line for s in SPLITS for line, _ in index.lines(s)]
        all_ids = sorted({line.id for line in everything})
        self._array_path, placements = _cached_images(index.root, "lines", all_ids, index.line_files, size,
                                                      "left", verbose, margin=LINE_MARGIN)
        row_of = {line_id: i for i, line_id in enumerate(all_ids)}
        self.items = [(row_of[line.id], line.id, line.text) for line, _ in index.lines(split)
                      if placements[row_of[line.id]] is not None and line.text]
        if max_items is not None:
            self.items = self.items[:max_items]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        row, _, text = self.items[i]
        image = self._image(row)
        return self.transform(image, text) if self.transform else (image, text)

    @property
    def ids(self) -> List[str]:
        return [item[1] for item in self.items]

#Page
class PageDataset(_MemmapDataset):
    def __init__(self, split: str, root: PathLike = IAM_ROOT, transform: Optional[Callable] = None,
                 max_items: Optional[int] = None, size=PAGE_SIZE, verbose: bool = True):
        super().__init__()
        index = IAMIndex(root, verbose)
        all_forms = sorted({form.id for s in SPLITS for form in index.forms_in(s)})
        self._array_path, placements = _cached_images(index.root, "pages", all_forms, index.form_files, size,
                                                      "center", verbose)
        row_of = {form_id: i for i, form_id in enumerate(all_forms)}
        self.items = []
        for form in index.forms_in(split):
            placement, region = placements[row_of[form.id]], form.region_fraction()
            if placement is None or region is None:
                continue
            place = Placement(placement["left"], placement["top"], placement["width"], placement["height"],
                              tuple(placement["canvas"]))
            box = place.box_to_canvas(region)
            self.items.append((row_of[form.id], form.id, np.asarray(box, dtype=np.float32), place))
        if max_items is not None:
            self.items = self.items[:max_items]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        row, _, box, _ = self.items[i]
        image = self._image(row)
        return self.transform(image, box) if self.transform else (image, box)

    def placement(self, i: int):
        return self.items[i][3]

    @property
    def ids(self) -> List[str]:
        return [item[1] for item in self.items]

#Form
class FormDataset:
    def __init__(self, split: str, root: PathLike = IAM_ROOT, max_items: Optional[int] = None,
                 verbose: bool = True):
        self.index = IAMIndex(root, verbose)
        self.forms = self.index.forms_in(split)[:max_items]

    def __len__(self) -> int:
        return len(self.forms)

    def __getitem__(self, i: int) -> Tuple[np.ndarray, Form]:
        form = self.forms[i]
        page = cv2.imread(self.index.form_files[form.id], cv2.IMREAD_GRAYSCALE)
        if page is None:
            raise FileNotFoundError(self.index.form_files[form.id])
        return page, form

    @property
    def ids(self) -> List[str]:
        return [form.id for form in self.forms]


# archive name (lower case) contains -> folder it is extracted to
ARCHIVE_TARGETS = (("xml", "xml"), ("forms", "forms"), ("lines", "lines"),
                   ("linerecognition", "splits"), ("split", "splits"))


def _target_for(archive: Path) -> Optional[str]:
    name = archive.name.lower()
    for key, folder in ARCHIVE_TARGETS:
        if key in name:
            return folder
    return None


def _safe_extract_tar(archive: Path, destination: Path) -> None:
    destination = destination.resolve()
    with tarfile.open(archive) as tar:
        for member in tar.getmembers():
            if not (member.isfile() or member.isdir()):
                continue                                   # no links or devices
            target = (destination / member.name).resolve()
            if destination not in target.parents and target != destination:
                raise ValueError(f"Unsafe path in {archive.name}: {member.name}")
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                source = tar.extractfile(member)
                if source is None:
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with source, open(target, "wb") as dst:
                    shutil.copyfileobj(source, dst)


def _safe_extract_zip(archive: Path, destination: Path) -> None:
    destination = destination.resolve()
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            target = (destination / name).resolve()
            if destination not in target.parents and target != destination:
                raise ValueError(f"Unsafe path in {archive.name}: {name}")
        z.extractall(destination)


def extract_archives(archive_dir: PathLike, root: PathLike = IAM_ROOT) -> List[str]:
    archive_dir, root = Path(archive_dir), Path(root)
    done = []
    for archive in sorted(archive_dir.iterdir()):
        if not archive.is_file() or not archive.name.lower().endswith((".tgz", ".tar.gz", ".tar", ".zip")):
            continue
        folder = _target_for(archive)
        if folder is None:
            print(f"skipping {archive.name}")
            continue
        destination = root / folder
        destination.mkdir(parents=True, exist_ok=True)
        print(f"extracting {archive.name} -> {destination}", flush=True)
        if archive.name.lower().endswith(".zip"):
            _safe_extract_zip(archive, destination)
        else:
            _safe_extract_tar(archive, destination)
        done.append(archive.name)
    return done


def count_files(root: PathLike = IAM_ROOT) -> Dict[str, int]:
    root = Path(root)
    return {
        "xml": sum(1 for _ in (root / "xml").rglob("*.xml")),
        "forms": sum(1 for _ in (root / "forms").rglob("*.png")),
        "lines": sum(1 for _ in (root / "lines").rglob("*.png")),
        "splits": sum(1 for name in SPLIT_FILES if any((root / "splits").rglob(f"{name}.txt"))),
    }


def split_sizes(root: PathLike = IAM_ROOT, verbose: bool = True) -> Dict[str, Tuple[int, int]]:
    """(forms, lines) per split."""
    index = IAMIndex(root, verbose)
    return {split: (len(index.forms_in(split)), len(index.lines(split))) for split in SPLITS}
