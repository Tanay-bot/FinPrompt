"""Shared synthetic fixtures for the offline test suite.

No dataset sentences, demo text or Federal Reserve document text appears here;
all records are synthetic. Markers ``gpu`` and ``network`` are excluded from CI.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

MANIFEST_REQUIRED_KEYS: tuple[str, ...] = (
    "schema_version",
    "run_id",
    "status",
    "git_commit",
    "git_dirty",
    "started_utc",
    "finished_utc",
    "command",
    "python",
    "package_versions",
    "dataset",
    "models",
    "task_version",
    "config_set",
    "decode",
    "counts",
    "spend_usd",
    "files",
    "notes",
)


@pytest.fixture
def make_prediction() -> Callable[..., dict[str, Any]]:
    """Return a factory that builds one synthetic 17-field prediction record."""

    def _make(
        *,
        example_id: str = "fomc-944601-test-0000",
        slot: str = "L1",
        config_id: str = "cfg-cef9e7ea",
        gold_label: int = 2,
        predicted_label: int | None = 2,
        parsed: bool = True,
        cached: bool = False,
        run_id: str = "20261218T000000Z_parta_L1_all56",
    ) -> dict[str, Any]:
        correct = bool(parsed and predicted_label is not None and predicted_label == gold_label)
        return {
            "run_id": run_id,
            "example_id": example_id,
            "slot": slot,
            "model_id": "synthetic/model",
            "model_revision": "0" * 40,
            "config_id": config_id,
            "prompt_hash": "0" * 64,
            "raw_output": "synthetic" if parsed else "",
            "gold_label": gold_label,
            "predicted_label": predicted_label if parsed else None,
            "parsed": parsed,
            "correct": correct,
            "cached": cached,
            "input_tokens": 10,
            "output_tokens": 1,
            "cost_usd": 0.0,
            "latency_ms": 1,
        }

    return _make
