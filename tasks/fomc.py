"""FOMC sentence-stance task: dataset loading, stable IDs, output parser.

Contract: docs/DESIGN.md §2, §4.1, §5.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from tasks.base import Example, ParseResult

NAME = "fomc"
VERSION = "fomc-task-1.0"
# Index = label id: 0 = dovish, 1 = hawkish, 2 = neutral.
LABELS: tuple[str, ...] = ("dovish", "hawkish", "neutral")

DATASET_REPO = "gtfintechlab/fomc_communication"
DATASET_REVISION = "6b0283f55f0005a6d38d49f271d795c21fccc1a3"
PRIMARY_SEED = 944601
DEFAULT_DATA_DIR = Path("data") / "fomc_communication"
SPLITS: tuple[str, ...] = ("train", "test")
REQUIRED_COLUMNS: tuple[str, ...] = ("index", "sentence", "year", "label", "orig_index")
EXPECTED_LABEL_COUNTS: dict[str, dict[int, int]] = {
    "test": {0: 135, 1: 114, 2: 247},
    "train": {0: 515, 1: 492, 2: 977},
}


def make_example_id(split: str, pos: int, seed: int = PRIMARY_SEED) -> str:
    """Stable ID: fomc-<seed>-<split>-<4-digit 0-based data-row position>."""
    return f"fomc-{seed}-{split}-{pos:04d}"


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_year(raw: Any) -> int | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        return int(float(text))
    except ValueError as exc:
        raise ValueError(f"invalid year value {raw!r}") from exc


def _parse_int(raw: Any, field: str, row_pos: int, path: Path) -> int:
    text = str(raw).strip()
    try:
        return int(text)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path}: row {row_pos} has non-integer {field} {raw!r}") from exc


def load_csv(
    path: str | Path,
    split: str,
    seed: int = PRIMARY_SEED,
    revision: str = DATASET_REVISION,
) -> list[Example]:
    """Load a published split CSV (columns index,sentence,year,label,orig_index).

    `pos` is the 0-based data-row position in the file; IDs are unique per row,
    not per text. Does not read the download manifest (see FomcTask.load_split).
    """
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"dataset file not found: {p}")
    examples: list[Example] = []
    with p.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = reader.fieldnames or []
        missing = [c for c in REQUIRED_COLUMNS if c not in fieldnames]
        if missing:
            raise ValueError(f"{p}: missing CSV columns {missing}; found {fieldnames}")
        for pos, row in enumerate(reader):
            sentence = row.get("sentence")
            if sentence is None:
                raise ValueError(f"{p}: row {pos} has no sentence")
            label = _parse_int(row.get("label"), "label", pos, p)
            if label not in (0, 1, 2):
                raise ValueError(f"{p}: row {pos} has label {label} outside 0/1/2")
            index = _parse_int(row.get("index"), "index", pos, p)
            orig_index = _parse_int(row.get("orig_index"), "orig_index", pos, p)
            examples.append(
                Example(
                    example_id=make_example_id(split, pos, seed),
                    index=index,
                    text=sentence,
                    label=label,
                    label_name=LABELS[label],
                    year=_parse_year(row.get("year")),
                    split=split,
                    meta={"orig_index": orig_index},
                )
            )
    return examples


class FomcTask:
    """FOMC 3-way sentence stance task (labels 0=dovish, 1=hawkish, 2=neutral)."""

    name = NAME
    version = VERSION
    labels = LABELS

    def __init__(self, data_dir: str | Path | None = None) -> None:
        self.data_dir = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR

    def split_path(self, split: str) -> Path:
        if split not in SPLITS:
            raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
        return self.data_dir / f"{split}.csv"

    def _verify_manifest(self, split_path: Path) -> None:
        manifest_path = self.data_dir / "download_manifest.json"
        if not manifest_path.is_file():
            return
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"corrupt download manifest {manifest_path}: {exc}") from exc
        revision = manifest.get("revision")
        if revision not in (None, DATASET_REVISION):
            raise ValueError(
                f"download manifest revision {revision!r} is not the pinned revision {DATASET_REVISION!r}"
            )
        entry = (manifest.get("files") or {}).get(split_path.name) or {}
        expected = entry.get("sha256")
        if expected:
            actual = sha256_file(split_path)
            if actual != expected:
                raise ValueError(
                    f"checksum mismatch for {split_path}: manifest {expected}, file {actual}; "
                    "re-download with scripts/download_data.py --force"
                )

    def load_split(self, split: str, revision: str) -> list[Example]:
        """Load a split from the pinned revision; verify checksum when a manifest exists."""
        if revision != DATASET_REVISION:
            raise ValueError(
                f"revision {revision!r} is not the pinned dataset revision {DATASET_REVISION!r}"
            )
        path = self.split_path(split)
        if not path.is_file():
            raise FileNotFoundError(
                f"missing dataset split {path}; run: python scripts/download_data.py "
                f"--revision {DATASET_REVISION}"
            )
        self._verify_manifest(path)
        return load_csv(path, split, seed=PRIMARY_SEED, revision=revision)

    def classifier_input(self, example: Example) -> str:
        """Bare sentence handed to the classifier anchors (no prompt formatting)."""
        return example.text.strip()

    def parse_output(self, raw_text: str, label_tokens: dict[str, int]) -> ParseResult:
        """First case-insensitive, word-boundary match of any token; else unparsed."""
        if not raw_text or not label_tokens:
            return ParseResult(False, None, None)
        lower_map: dict[str, int] = {}
        for token, label in label_tokens.items():
            if not isinstance(token, str) or not token:
                continue
            lower_map[token.lower()] = int(label)
        if not lower_map:
            return ParseResult(False, None, None)
        matches: list[tuple[int, int, str, str]] = []
        for token in lower_map:
            pattern = re.compile(r"(?<!\w)" + re.escape(token) + r"(?!\w)", re.IGNORECASE | re.UNICODE)
            for m in pattern.finditer(raw_text):
                matches.append((m.start(), -(m.end() - m.start()), m.group(0), token))
        if not matches:
            return ParseResult(False, None, None)
        matches.sort(key=lambda t: (t[0], t[1]))
        _, _, matched, key = matches[0]
        return ParseResult(True, lower_map[key], matched)


__all__ = [
    "DATASET_REPO",
    "DATASET_REVISION",
    "DEFAULT_DATA_DIR",
    "EXPECTED_LABEL_COUNTS",
    "FomcTask",
    "LABELS",
    "NAME",
    "PRIMARY_SEED",
    "SPLITS",
    "VERSION",
    "load_csv",
    "make_example_id",
    "sha256_file",
]
