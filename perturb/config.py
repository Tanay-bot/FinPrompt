"""PerturbationConfig validation and stable config IDs."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import TypedDict

from .factors import KEYS, LEVELS


class PerturbationConfig(TypedDict):
    separator: str
    order: str
    verbalizer: str
    casing: str
    whitespace: str
    delimiter: str
    enumeration: str
    shots: str


def canonical_json(config: Mapping[str, str]) -> str:
    """Canonical compact JSON used for config IDs (sorted keys, no spaces)."""
    return json.dumps(dict(config), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def config_id(config: Mapping[str, str]) -> str:
    """Stable ID: ``cfg-`` + the first 8 hex chars of sha256(canonical_json)."""
    return "cfg-" + hashlib.sha256(canonical_json(config).encode("utf-8")).hexdigest()[:8]


def load_config(d: Mapping[str, str]) -> PerturbationConfig:
    """Validate an 8-key config dict and return it with keys in fixed order."""
    if not isinstance(d, Mapping):
        raise ValueError(f"config must be a mapping, got {type(d).__name__}")
    keys = set(d.keys())
    expected = set(KEYS)
    missing = [key for key in KEYS if key not in keys]
    extra = sorted(key for key in keys if key not in expected)
    if missing or extra:
        parts = []
        if missing:
            parts.append(f"missing keys: {missing}")
        if extra:
            parts.append(f"unknown keys: {extra}")
        raise ValueError("invalid perturbation config (" + "; ".join(parts) + ")")
    out: dict[str, str] = {}
    for key in KEYS:
        value = d[key]
        if value not in LEVELS[key]:
            raise ValueError(f"invalid level for {key!r}: {value!r} (allowed: {LEVELS[key]})")
        out[key] = value
    return out  # type: ignore[return-value]
