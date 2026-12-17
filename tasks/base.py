"""Core task records and protocol (docs/DESIGN.md §4.1, §5)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass
class Example:
    """One labelled sentence, held in memory only (never written to tracked files)."""

    example_id: str
    index: int
    text: str
    label: int
    label_name: str
    year: int | None
    split: str
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ParseResult:
    """Result of parsing one raw model output."""

    parsed: bool
    label: int | None
    token: str | None


@runtime_checkable
class Task(Protocol):
    """Generic stance-classification task interface."""

    name: str
    version: str
    labels: tuple[str, ...]

    def load_split(self, split: str, revision: str) -> list[Example]: ...

    def classifier_input(self, example: Example) -> str: ...

    def parse_output(self, raw_text: str, label_tokens: dict[str, int]) -> ParseResult: ...
