"""Adapter protocol, decode parameters and prediction-row helpers.

Stdlib only. Model libraries are imported lazily inside the adapters.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, runtime_checkable

ADAPTER_VERSION = "1.0"
MANIFEST_SCHEMA = "1.0"
DEFAULT_DECODE: dict[str, Any] = {
    "temperature": 0.0,
    "max_new_tokens": 8,
    "do_sample": False,
    "truncation": False,
    "stop": None,
}

# Exact field order of a predictions.jsonl line (DESIGN section 4.4).
PREDICTION_FIELDS: tuple[str, ...] = (
    "run_id",
    "example_id",
    "slot",
    "model_id",
    "model_revision",
    "config_id",
    "prompt_hash",
    "raw_output",
    "gold_label",
    "predicted_label",
    "parsed",
    "correct",
    "cached",
    "input_tokens",
    "output_tokens",
    "cost_usd",
    "latency_ms",
)

_DECODE_ALLOWED = frozenset(DEFAULT_DECODE)


@dataclass(frozen=True)
class DecodeParams:
    """Decoding parameters shared by every adapter (greedy by default)."""

    temperature: float = 0.0
    max_new_tokens: int = 8
    do_sample: bool = False
    truncation: bool = False
    stop: tuple[str, ...] | list[str] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "temperature": float(self.temperature),
            "max_new_tokens": int(self.max_new_tokens),
            "do_sample": bool(self.do_sample),
            "truncation": bool(self.truncation),
            "stop": list(self.stop) if self.stop is not None else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "DecodeParams":
        values = dict(data or {})
        unknown = set(values) - _DECODE_ALLOWED
        if unknown:
            raise ValueError(f"unknown decode parameters: {sorted(unknown)}")
        return cls(
            temperature=float(values.get("temperature", 0.0)),
            max_new_tokens=int(values.get("max_new_tokens", 8)),
            do_sample=bool(values.get("do_sample", False)),
            truncation=bool(values.get("truncation", False)),
            stop=values.get("stop"),
        )


@dataclass
class RawOutput:
    """What an adapter returns for one call."""

    raw_text: str
    parsed_label: int | None
    parsed: bool
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: int = 0
    meta: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class ModelAdapter(Protocol):
    slot: str
    kind: str  # "llm" | "classifier"
    model_id: str
    model_revision: str

    def prepare(self) -> None: ...

    def infer(
        self,
        prompt_text: str,
        *,
        label_tokens: dict[str, int] | None,
        decode: DecodeParams,
    ) -> RawOutput: ...

    def close(self) -> None: ...


def parse_result_parts(result: Any) -> tuple[bool, int | None]:
    """Normalise a task ParseResult-like object to ``(parsed, label)``."""
    if result is None:
        return False, None
    if isinstance(result, dict):
        parsed = bool(result.get("parsed", False))
        label = result.get("label", result.get("parsed_label"))
    elif isinstance(result, (tuple, list)):
        if len(result) < 2:
            return False, None
        parsed, label = bool(result[0]), result[1]
    else:
        parsed = bool(getattr(result, "parsed", False))
        label = getattr(result, "label", None)
        if label is None and hasattr(result, "parsed_label"):
            label = getattr(result, "parsed_label")
    if not parsed or label is None:
        return False, None
    try:
        return True, int(label)
    except (TypeError, ValueError):
        return False, None


def apply_parser(
    parse_fn: Callable[[str, dict[str, int]], Any] | None,
    raw_text: str,
    label_tokens: dict[str, int] | None,
) -> tuple[bool, int | None]:
    """Run the task parser (if any) and never raise on odd model output."""
    if parse_fn is None or not label_tokens:
        return False, None
    try:
        result = parse_fn(raw_text, label_tokens)
    except Exception:
        return False, None
    return parse_result_parts(result)


def make_prediction_row(
    *,
    run_id: str,
    example_id: str,
    slot: str,
    model_id: str,
    model_revision: str,
    config_id: str,
    prompt_hash: str,
    raw_output: str,
    gold_label: int,
    predicted_label: int | None,
    parsed: bool,
    cached: bool,
    input_tokens: int,
    output_tokens: int,
    cost_usd: float,
    latency_ms: int,
) -> dict[str, Any]:
    """Build one PredictionRecord with exactly the DESIGN 4.4 fields (in order)."""
    parsed_bool = bool(parsed) and predicted_label is not None
    predicted = int(predicted_label) if parsed_bool else None
    gold = int(gold_label)
    correct = bool(parsed_bool and predicted == gold)
    return {
        "run_id": run_id,
        "example_id": example_id,
        "slot": slot,
        "model_id": model_id,
        "model_revision": model_revision,
        "config_id": config_id,
        "prompt_hash": prompt_hash,
        "raw_output": raw_output,
        "gold_label": gold,
        "predicted_label": predicted,
        "parsed": bool(parsed_bool),
        "correct": correct,
        "cached": bool(cached),
        "input_tokens": int(input_tokens),
        "output_tokens": int(output_tokens),
        "cost_usd": float(cost_usd),
        "latency_ms": int(latency_ms),
    }
