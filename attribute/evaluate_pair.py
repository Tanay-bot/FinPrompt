"""Paired clean-vs-extracted evaluation and error decomposition (Part B).

Contract: docs/DESIGN.md §4.7, §5; planning artifact 04 §6; artifact 11 §3–§4.

Primary convention (pre-registered): missing alignment counts as an error in
E2E, and unparsed predictions count as wrong on either side. The exact identity
``E2E - E_clean = (missing_clean_right + net_flips) / n`` (aligned flips only)
is enforced by :func:`report.metrics.decomposition` and stored in
``Decomposition.identity_ok``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from report.metrics import LABELS
from report.metrics import decomposition as _decomposition
from tasks.base import Example


@dataclass
class Decomposition:
    """Per-classifier Part B decomposition (DESIGN §4.7, artifact 11 §3)."""

    n: int
    missing: int
    missing_clean_right: int
    missing_clean_wrong: int
    e_clean: float
    e2e: float
    delta: float
    delta_pp: float
    delta_ci95: list[float]
    flips_right_to_wrong: int
    flips_wrong_to_right: int
    net_flips: int
    identity_ok: bool
    aligned_only_delta_pp: float | None
    recovery: float
    aligned: int = 0
    missing_share: float = 0.0
    identity_shortcut_ok: bool = False
    aligned_only: dict[str, Any] = field(default_factory=dict)
    mcnemar_aligned: dict[str, Any] = field(default_factory=dict)
    recovery_ci95: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _row_identity(row: Any, index: int) -> tuple[str, bool]:
    if isinstance(row, Mapping):
        example_id = row.get("example_id")
        if example_id is None:
            raise ValueError(f"align_rows[{index}] is missing example_id")
        if row.get("aligned") not in (None, ""):
            aligned = _bool(row.get("aligned"), f"align_rows[{index}].aligned")
        elif row.get("status") is not None:
            aligned = str(row.get("status")) == "aligned"
        else:
            raise ValueError(f"align_rows[{index}] needs status or aligned")
        return str(example_id), aligned
    example_id = getattr(row, "example_id", None)
    if example_id is None:
        raise ValueError(f"align_rows[{index}] is missing example_id")
    aligned_attr = getattr(row, "aligned", None)
    if aligned_attr is not None:
        aligned = bool(aligned_attr)
    elif getattr(row, "status", None) is not None:
        aligned = str(getattr(row, "status")) == "aligned"
    else:
        raise ValueError(f"align_rows[{index}] needs status or aligned")
    return str(example_id), aligned


def _bool(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("true", "1", "yes"):
            return True
        if low in ("false", "0", "no"):
            return False
    raise ValueError(f"{name} must be a boolean; got {value!r}")


def _check_label_value(value: Any, *, allow_none: bool, name: str) -> int | None:
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"{name} must be a label in {LABELS}; got None")
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        else:
            raise ValueError(f"{name} must be a label in {LABELS}; got {value!r}")
    try:
        out = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a label in {LABELS}; got {value!r}") from exc
    if out not in LABELS:
        raise ValueError(f"{name} must be one of {LABELS}; got {out}")
    return out


def _gold_for(
    example_id: str,
    index: int,
    gold: Mapping[str, Any] | Sequence[Any] | None,
    ids: Sequence[str],
) -> int | None:
    if gold is None:
        return None
    if isinstance(gold, Mapping):
        if example_id not in gold:
            raise ValueError(f"gold mapping has no entry for example_id {example_id!r}")
        value = gold[example_id]
    else:
        seq = list(gold)
        if len(seq) != len(ids):
            raise ValueError(f"gold sequence length {len(seq)} != n {len(ids)}")
        value = seq[index]
    if value is None:
        raise ValueError(f"gold label for {example_id!r} is None")
    return _check_label_value(value, allow_none=False, name=f"gold label for {example_id!r}")


def _unpack_prediction(
    example_id: str,
    index: int,
    value: Any,
    gold: Mapping[str, Any] | Sequence[Any] | None,
    ids: Sequence[str],
    which: str,
) -> tuple[int | None, int | None]:
    """Return ``(gold_label_or_None, predicted_label_or_None)`` for one entry."""
    if isinstance(value, Mapping):
        if "predicted_label" not in value:
            raise ValueError(f"{which} prediction for {example_id!r} is missing predicted_label")
        parsed = value.get("parsed")
        pred_raw = value.get("predicted_label")
        if parsed is not None and not _bool(parsed, f"{which} prediction for {example_id!r} parsed"):
            pred = None
        else:
            pred = _check_label_value(
                pred_raw, allow_none=True, name=f"{which} predicted_label for {example_id!r}"
            )
        gold_raw = value.get("gold_label", value.get("gold"))
        if gold_raw is not None:
            gold_val = _check_label_value(gold_raw, allow_none=False, name=f"{which} gold_label for {example_id!r}")
        else:
            gold_val = _gold_for(example_id, index, gold, ids)
        return gold_val, pred
    pred = _check_label_value(value, allow_none=True, name=f"{which} predicted_label for {example_id!r}")
    return _gold_for(example_id, index, gold, ids), pred


def evaluate_pair(
    clean_preds: Mapping[str, Any],
    extracted_preds: Mapping[str, Any],
    align_rows: Sequence[Any],
    n: int,
    *,
    gold: Mapping[str, Any] | Sequence[Any] | None = None,
) -> Decomposition:
    """Evaluate clean vs extracted predictions for one classifier.

    ``clean_preds`` and ``extracted_preds`` map ``example_id`` to either a
    prediction-record mapping (``predicted_label``, optional ``gold_label`` /
    ``parsed``) or a plain predicted label (``int`` or ``None`` for unparsed).
    When values are plain labels, gold labels must be passed with ``gold``
    (a mapping keyed by example_id or a sequence in ``align_rows`` order).
    Missing examples need no extracted prediction; if one is present it is
    ignored (missing always counts as an error). An aligned example without an
    extracted record counts as unparsed (wrong) rather than being dropped.
    """
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"n must be a positive integer; got {n!r}")
    if not isinstance(clean_preds, Mapping):
        raise ValueError("clean_preds must be a mapping keyed by example_id")
    if not isinstance(extracted_preds, Mapping):
        raise ValueError("extracted_preds must be a mapping keyed by example_id")
    rows = list(align_rows)
    if len(rows) != n:
        raise ValueError(f"align_rows length {len(rows)} != n {n}")

    ids: list[str] = []
    aligned_flags: list[bool] = []
    for idx, row in enumerate(rows):
        example_id, aligned = _row_identity(row, idx)
        ids.append(example_id)
        aligned_flags.append(bool(aligned))
    if len(set(ids)) != n:
        raise ValueError("align_rows contains duplicate example_id values")
    if len(ids) != n:  # pragma: no cover - guarded above
        raise ValueError("example count mismatch")

    gold_list: list[int] = []
    clean_list: list[int | None] = []
    extracted_list: list[int | None] = []
    for idx, example_id in enumerate(ids):
        if example_id not in clean_preds:
            raise ValueError(f"clean predictions are missing example_id {example_id!r}")
        clean_gold, clean_pred = _unpack_prediction(
            example_id, idx, clean_preds[example_id], gold, ids, "clean"
        )
        if clean_gold is None:
            raise ValueError(f"gold label missing for example_id {example_id!r}")
        gold_list.append(int(clean_gold))
        clean_list.append(clean_pred)

        if example_id in extracted_preds:
            ext_gold, ext_pred = _unpack_prediction(
                example_id, idx, extracted_preds[example_id], gold, ids, "extracted"
            )
            if ext_gold is not None and int(ext_gold) != int(clean_gold):
                raise ValueError(
                    f"gold label mismatch for {example_id!r}: clean {clean_gold}, extracted {ext_gold}"
                )
        else:
            ext_pred = None
        if not aligned_flags[idx]:
            ext_pred = None  # missing alignment always counts as an error
        extracted_list.append(ext_pred)

    raw = _decomposition(gold_list, clean_list, extracted_list, aligned_flags)
    flips = raw["flips"]
    aligned_only = dict(raw["aligned_only"])
    aligned_delta = aligned_only.get("delta_pp")
    return Decomposition(
        n=int(raw["n"]),
        missing=int(raw["missing"]),
        missing_clean_right=int(raw["missing_clean_right"]),
        missing_clean_wrong=int(raw["missing_clean_wrong"]),
        e_clean=float(raw["e_clean"]),
        e2e=float(raw["e2e"]),
        delta=float(raw["delta"]),
        delta_pp=float(raw["delta_pp"]),
        delta_ci95=[float(x) for x in raw["delta_ci95"]],
        flips_right_to_wrong=int(flips["clean_right_to_extracted_wrong"]),
        flips_wrong_to_right=int(flips["clean_wrong_to_extracted_right"]),
        net_flips=int(raw["net_flips"]),
        identity_ok=bool(raw["identity_ok"]),
        aligned_only_delta_pp=float(aligned_delta) if aligned_delta is not None else None,
        recovery=float(raw["recovery"]),
        aligned=int(raw["aligned"]),
        missing_share=float(raw["missing_share"]),
        identity_shortcut_ok=bool(raw["identity_shortcut_ok"]),
        aligned_only=aligned_only,
        mcnemar_aligned=dict(raw["mcnemar_aligned"]),
        recovery_ci95=[float(x) for x in raw["recovery_ci95"]],
    )


def evaluate_all(
    clean_by_slot: Mapping[str, Mapping[str, Any]],
    extracted_by_slot: Mapping[str, Mapping[str, Any]],
    align_rows: Sequence[Any],
    n: int,
    *,
    gold: Mapping[str, Any] | Sequence[Any] | None = None,
) -> dict[str, Decomposition]:
    """Evaluate every classifier slot; per-slot only, never pooled."""
    if not isinstance(clean_by_slot, Mapping) or not clean_by_slot:
        raise ValueError("clean_by_slot must be a non-empty mapping keyed by slot")
    if not isinstance(extracted_by_slot, Mapping):
        raise ValueError("extracted_by_slot must be a mapping keyed by slot")
    missing_slots = [slot for slot in clean_by_slot if slot not in extracted_by_slot]
    if missing_slots:
        raise ValueError(f"extracted_by_slot is missing slots: {missing_slots}")
    extra_slots = [slot for slot in extracted_by_slot if slot not in clean_by_slot]
    if extra_slots:
        raise ValueError(f"extracted_by_slot has slots without clean predictions: {extra_slots}")
    return {
        slot: evaluate_pair(clean_by_slot[slot], extracted_by_slot[slot], align_rows, n, gold=gold)
        for slot in clean_by_slot
    }


def _unit_text(unit: Any) -> str:
    if isinstance(unit, Mapping):
        value = unit.get("text")
    else:
        value = getattr(unit, "text", None)
    if not isinstance(value, str):
        raise ValueError("unit text must be a string")
    return value


def _extracted_text_from_lookup(example_id: str, value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, Mapping):
        text = value.get("extracted_text", value.get("text"))
    elif isinstance(value, (tuple, list)) and len(value) == 2:
        text = value[1]
    else:
        text = value
    if text is None:
        return None
    if not isinstance(text, str):
        raise ValueError(f"extracted text for {example_id!r} must be a string")
    return text


def build_extracted_examples(
    examples: Sequence[Example],
    align_rows: Sequence[Any],
    units_by_id: Mapping[str, Any] | None = None,
    *,
    text_by_example: Mapping[str, Any] | None = None,
) -> list[Example]:
    """Build Examples for aligned rows using the RAW extracted unit text.

    The normalised text is never fed to a model: the text comes from
    ``units_by_id[unit_id].text`` (or ``text_by_example`` when units are not
    loaded, e.g. from the gitignored alignment CSV text column). Example IDs,
    labels, years and meta are preserved; missing examples are excluded so no
    classifier call is made for them.
    """
    if units_by_id is None and text_by_example is None:
        raise ValueError("either units_by_id or text_by_example is required")
    aligned_unit: dict[str, str] = {}
    for idx, row in enumerate(align_rows):
        example_id, aligned = _row_identity(row, idx)
        if not aligned:
            continue
        if example_id in aligned_unit:
            raise ValueError(f"duplicate aligned example_id {example_id!r} in align_rows")
        unit_id = row.get("unit_id") if isinstance(row, Mapping) else getattr(row, "unit_id", None)
        if unit_id is None:
            raise ValueError(f"aligned row {example_id!r} is missing unit_id")
        aligned_unit[example_id] = str(unit_id)

    out: list[Example] = []
    seen: set[str] = set()
    for ex in examples:
        if ex.example_id not in aligned_unit:
            continue
        seen.add(ex.example_id)
        unit_id = aligned_unit[ex.example_id]
        text: str | None = None
        if units_by_id is not None:
            unit = units_by_id.get(unit_id)
            if unit is None:
                raise ValueError(f"unit_id {unit_id!r} for {ex.example_id!r} not found in parsed units")
            text = _unit_text(unit)
        elif text_by_example is not None:
            if ex.example_id not in text_by_example:
                raise ValueError(f"no extracted text for aligned example {ex.example_id!r}")
            text = _extracted_text_from_lookup(ex.example_id, text_by_example[ex.example_id])
        if text is None or not text.strip():
            raise ValueError(f"empty extracted text for aligned example {ex.example_id!r} (unit {unit_id!r})")
        out.append(
            Example(
                example_id=ex.example_id,
                index=ex.index,
                text=text,
                label=ex.label,
                label_name=ex.label_name,
                year=ex.year,
                split=ex.split,
                meta=dict(ex.meta),
            )
        )
    missing_examples = sorted(set(aligned_unit) - seen)
    if missing_examples:
        raise ValueError(f"aligned rows reference examples not in examples list: {missing_examples[:5]}")
    return out


def predictions_to_map(
    path: str | Path,
    *,
    slot: str | None = None,
    config_id: str | None = None,
    with_gold: bool = False,
) -> dict[str, Any]:
    """Read an orchestrator ``predictions.jsonl`` into a map keyed by example_id.

    Rows are optionally filtered by ``slot`` and ``config_id``. The value is the
    predicted label (``None`` when unparsed) or, with ``with_gold=True``, a
    ``{"gold_label": int, "predicted_label": int | None}`` mapping.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"predictions file not found: {p}")
    out: dict[str, Any] = {}
    slots_seen: set[str] = set()
    rows_seen = 0
    with p.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            text = line.strip()
            if not text:
                continue
            row = json.loads(text)
            if not isinstance(row, dict):
                raise ValueError(f"{p}:{lineno}: expected a JSON object")
            row_slot = row.get("slot")
            if slot is not None and row_slot != slot:
                continue
            if config_id is not None and row.get("config_id") != config_id:
                continue
            rows_seen += 1
            if row_slot is not None:
                slots_seen.add(str(row_slot))
            example_id = row.get("example_id")
            if not example_id:
                raise ValueError(f"{p}:{lineno}: row has no example_id")
            example_id = str(example_id)
            if example_id in out:
                raise ValueError(f"{p}:{lineno}: duplicate example_id {example_id!r}")
            parsed = row.get("parsed")
            pred_raw = row.get("predicted_label")
            if parsed is not None and not _bool(parsed, "parsed"):
                pred: int | None = None
            else:
                pred = _check_label_value(pred_raw, allow_none=True, name=f"predicted_label for {example_id!r}")
            if with_gold:
                if "gold_label" not in row or row.get("gold_label") is None:
                    raise ValueError(f"{p}:{lineno}: row has no gold_label")
                gold = _check_label_value(row["gold_label"], allow_none=False, name=f"gold_label for {example_id!r}")
                out[example_id] = {"gold_label": int(gold), "predicted_label": pred}
            else:
                out[example_id] = pred
    if len(slots_seen) > 1:
        raise ValueError(f"{p}: predictions mix slots {sorted(slots_seen)}; pass slot= to filter")
    if rows_seen == 0:
        raise ValueError(f"{p}: no prediction rows matched the filter")
    return out


__all__ = [
    "Decomposition",
    "build_extracted_examples",
    "evaluate_all",
    "evaluate_pair",
    "predictions_to_map",
]
