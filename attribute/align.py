"""Fuzzy alignment between clean FOMC sentences and parsed Fed units.

Contract: docs/DESIGN.md §4.7, §5; planning artifact 04 §5, §7–§8.

The alignment is deterministic:

- Normalisation (for matching and CER only) is :func:`report.metrics.normalize_for_matching`.
- Similarity is the normalised indel ratio ``rapidfuzz.fuzz.ratio / 100``.
- Candidate pool = all parsed units (all document types) for the protocol
  primary (the library default ``ignore_year=True``, selected by
  ``configs/parser.yaml`` ``candidate_pool: all`` and ``scripts/run_part_b.py``).
  Aligned rows whose chosen document year differs from the example year (or
  whose example has no year) are flagged ``year_fallback=True``. The dataset
  ``year`` column does not match source-document years (pre-run amendment
  2026-12-18), so ``ignore_year=False`` searches same-year units as a diagnostic
  only; missing rows carry the search-mode flag.
- Best candidate with similarity >= ``tau`` is accepted; otherwise the example
  is ``missing`` with a reason (``below threshold`` / ``no candidate`` /
  ``fetch failure`` / ``parse failure``).
- Tie-break: higher similarity -> exact normalised match -> ``sentence`` before
  ``clause`` -> lower ``doc_id`` -> lower ``char_start`` -> lower ``unit_id``.
- ``ambiguous_candidates`` counts the other eligible candidates in the searched
  pool with similarity >= ``tau``.

Clean text and extracted text are never written to tracked files; alignment
CSVs with text live under gitignored ``runs/``.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import tempfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

from report.metrics import cer as _cer
from report.metrics import cer_summary, normalize_for_matching, recovery_rate
from report.stats import wilson_ci

AUDIT_SEED = 20261219
ALIGN_SAMPLE_TAGS: tuple[str, ...] = ("A", "B", "missing")

ALIGNMENT_COLUMNS: tuple[str, ...] = (
    "example_id",
    "year",
    "status",
    "reason",
    "doc_id",
    "unit_id",
    "unit_kind",
    "similarity",
    "aligned",
    "tau",
    "ambiguous_candidates",
    "cer",
    "edits_ins",
    "edits_del",
    "edits_sub",
    "clean_norm_len",
    "ext_norm_len",
    "best_doc_id",
    "best_unit_id",
    "year_fallback",
)
TEXT_COLUMNS: tuple[str, ...] = ("clean_text", "extracted_text")
AUDIT_COLUMNS: tuple[str, ...] = (
    "sample",
    "example_id",
    "tau",
    "similarity",
    "cer",
    "doc_id",
    "unit_id",
    "unit_kind",
    "reason",
    "clean_text",
    "extracted_text",
    "confirmed",
    "note",
)

MISSING_BELOW_THRESHOLD = "below threshold"
MISSING_NO_CANDIDATE = "no candidate"
MISSING_FETCH_FAILURE = "fetch failure"
MISSING_PARSE_FAILURE = "parse failure"
ALIGNED_REASON = "matched"
VALID_STATUSES = ("aligned", "missing")


# --------------------------------------------------------------------- records


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("true", "1", "yes"):
            return True
        if low in ("false", "0", "no", ""):
            return False
    raise ValueError(f"cannot read boolean value {value!r}")


def _opt_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ValueError(f"expected integer or null, got {value!r}")
    return int(value)


def _opt_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ValueError(f"expected number or null, got {value!r}")
    return float(value)


def _opt_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value)
    return text if text != "" else None


@dataclass
class AlignmentRow:
    """One clean-sentence alignment result (DESIGN §4.7)."""

    example_id: str
    year: int | None
    status: str
    reason: str | None
    doc_id: str | None
    unit_id: str | None
    unit_kind: str | None
    similarity: float | None
    aligned: bool
    tau: float
    ambiguous_candidates: int
    cer: float | None
    edits_ins: int | None
    edits_del: int | None
    edits_sub: int | None
    clean_norm_len: int | None
    ext_norm_len: int | None
    best_doc_id: str | None = None
    best_unit_id: str | None = None
    year_fallback: bool = False

    def __post_init__(self) -> None:
        if self.status not in VALID_STATUSES:
            raise ValueError(f"status must be one of {VALID_STATUSES}; got {self.status!r}")
        self.aligned = bool(self.aligned)
        if self.aligned != (self.status == "aligned"):
            raise ValueError("aligned flag must match status == 'aligned'")
        self.tau = float(self.tau)
        if not (0.0 < self.tau <= 1.0):
            raise ValueError(f"tau must be in (0, 1]; got {self.tau!r}")
        self.similarity = _opt_float(self.similarity)
        self.cer = _opt_float(self.cer)
        self.edits_ins = _opt_int(self.edits_ins)
        self.edits_del = _opt_int(self.edits_del)
        self.edits_sub = _opt_int(self.edits_sub)
        self.clean_norm_len = _opt_int(self.clean_norm_len)
        self.ext_norm_len = _opt_int(self.ext_norm_len)
        self.year = _opt_int(self.year)
        self.ambiguous_candidates = int(self.ambiguous_candidates)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AlignmentRow:
        if "example_id" not in data or "status" not in data:
            raise ValueError("AlignmentRow requires example_id and status")
        aligned_raw = data.get("aligned")
        status = str(data["status"])
        aligned = (status == "aligned") if aligned_raw in (None, "") else _as_bool(aligned_raw)
        known = {f.name for f in fields(cls)}
        payload: dict[str, Any] = {}
        for name in known:
            if name in data:
                payload[name] = data[name]
        payload["aligned"] = aligned
        payload["reason"] = _opt_str(payload.get("reason"))
        payload["doc_id"] = _opt_str(payload.get("doc_id"))
        payload["unit_id"] = _opt_str(payload.get("unit_id"))
        payload["unit_kind"] = _opt_str(payload.get("unit_kind"))
        payload["best_doc_id"] = _opt_str(payload.get("best_doc_id"))
        payload["best_unit_id"] = _opt_str(payload.get("best_unit_id"))
        if "tau" not in payload or payload["tau"] in (None, ""):
            raise ValueError("AlignmentRow requires tau")
        payload["tau"] = float(payload["tau"])
        payload["similarity"] = _opt_float(payload.get("similarity"))
        payload["cer"] = _opt_float(payload.get("cer"))
        for name in ("edits_ins", "edits_del", "edits_sub", "clean_norm_len", "ext_norm_len", "year"):
            payload[name] = _opt_int(payload.get(name))
        payload["ambiguous_candidates"] = int(payload.get("ambiguous_candidates") or 0)
        payload["year_fallback"] = _as_bool(payload.get("year_fallback", False))
        return cls(**payload)


# --------------------------------------------------------------------- helpers


def _unit_attr(unit: Any, name: str) -> Any:
    if isinstance(unit, Mapping):
        return unit.get(name)
    return getattr(unit, name)


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_csv_atomic(path: str | Path, header: Sequence[str], rows: Iterable[Sequence[Any]]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh, lineterminator="\n")
            writer.writerow(list(header))
            for row in rows:
                writer.writerow([_csv_cell(v) for v in row])
        os.replace(tmp_name, target)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
    return target


def _csv_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value)
    return str(value)


def _validate_tau(tau: Any) -> float:
    if isinstance(tau, bool) or not isinstance(tau, (int, float)):
        raise ValueError(f"tau must be a number in (0, 1]; got {tau!r}")
    value = float(tau)
    if not (0.0 < value <= 1.0):
        raise ValueError(f"tau must be in (0, 1]; got {value!r}")
    return value


def _normalise_failures(failures: Mapping[Any, Any] | None) -> dict[int, dict[str, int]]:
    """Return ``{year: {"fetch": n, "parse": n}}`` from a loose failure mapping."""
    out: dict[int, dict[str, int]] = {}
    if not failures:
        return out
    if not isinstance(failures, Mapping):
        raise ValueError("failures must be a mapping keyed by year")
    for year, counts in failures.items():
        try:
            y = int(year)
        except (TypeError, ValueError):
            continue
        if isinstance(counts, Mapping):
            fetch = int(counts.get("fetch", counts.get("fetch_failures", 0)) or 0)
            parse = int(counts.get("parse", counts.get("parse_failures", 0)) or 0)
        elif isinstance(counts, (list, tuple, set)):
            fetch = 0
            parse = int(len(counts))
        else:
            fetch = 0
            parse = int(counts or 0)
        if fetch < 0 or parse < 0:
            raise ValueError(f"failure counts for year {y} must be non-negative")
        out[y] = {"fetch": fetch, "parse": parse}
    return out


def _failure_reason(failures: Mapping[int, Mapping[str, int]], year: int | None) -> str:
    if year is None:
        return MISSING_NO_CANDIDATE
    counts = failures.get(int(year)) or {}
    if int(counts.get("parse", 0) or 0) > 0:
        return MISSING_PARSE_FAILURE
    if int(counts.get("fetch", 0) or 0) > 0:
        return MISSING_FETCH_FAILURE
    return MISSING_NO_CANDIDATE


# ------------------------------------------------------------------ corpus IO


def _load_master_year_map(master_dir: str | Path | None) -> dict[str, int]:
    if master_dir is None:
        return {}
    path = Path(master_dir)
    if not path.is_dir():
        return {}
    try:
        from attribute.fetch_sources import load_master_documents
    except Exception:  # pragma: no cover - import failure is not fatal here
        return {}
    try:
        docs = load_master_documents(path)
    except (FileNotFoundError, ValueError, KeyError, OSError):
        return {}
    out: dict[str, int] = {}
    for doc in docs:
        doc_id = _unit_attr(doc, "doc_id")
        year = _unit_attr(doc, "doc_year")
        if doc_id is not None and year is not None:
            out[str(doc_id)] = int(year)
    return out


def load_parsed_units(
    parsed_dir: str | Path,
    *,
    master_dir: str | Path | None = None,
) -> tuple[list[Any], dict[int, dict[str, int]]]:
    """Load parsed corpus units and a per-year failure index.

    Returns ``(units, failures)`` where ``units`` is a deterministically sorted
    list of :class:`attribute.parse_fed.Unit` objects and ``failures`` maps a
    year to ``{"fetch": n, "parse": n}`` counts taken from the corpus manifest
    (plus any units file that is missing or fails its checksum).
    """
    from attribute.parse_fed import Unit

    base = Path(parsed_dir)
    if not base.is_dir():
        raise FileNotFoundError(f"parsed corpus directory not found: {base}")
    manifest_path = base / "manifest.json"
    manifest: dict[str, Any] | None = None
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError(f"{manifest_path}: expected a JSON object")

    units: list[Any] = []
    seen_doc_ids: set[str] = set()
    failure_counts: dict[int, dict[str, int]] = defaultdict(lambda: {"fetch": 0, "parse": 0})

    def _read_units_file(path: Path, expected_sha: str | None) -> list[Any]:
        if expected_sha and _sha256_path(path) != expected_sha:
            raise ValueError(f"checksum mismatch for parsed units file {path}")
        loaded: list[Any] = []
        with path.open("r", encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, start=1):
                text = line.strip()
                if not text:
                    continue
                rec = json.loads(text)
                if not isinstance(rec, dict):
                    raise ValueError(f"{path}:{lineno}: expected a JSON object")
                loaded.append(
                    Unit(
                        unit_id=str(rec["unit_id"]),
                        doc_id=str(rec["doc_id"]),
                        doc_type=str(rec["doc_type"]),
                        doc_year=int(rec["doc_year"]),
                        url=str(rec.get("url") or ""),
                        unit_kind=str(rec["unit_kind"]),
                        char_start=int(rec["char_start"]),
                        char_end=int(rec["char_end"]),
                        text=str(rec["text"]),
                    )
                )
        return loaded

    if manifest is not None and isinstance(manifest.get("docs"), list):
        for entry in manifest["docs"]:
            if not isinstance(entry, dict):
                continue
            doc_id = str(entry.get("doc_id") or "")
            if not doc_id or doc_id in seen_doc_ids:
                continue
            seen_doc_ids.add(doc_id)
            year_raw = entry.get("doc_year")
            units_name = entry.get("units_file") or f"{doc_id}.jsonl"
            units_path = base / str(units_name)
            try:
                if not units_path.is_file():
                    raise FileNotFoundError(f"units file missing: {units_path.name}")
                loaded = _read_units_file(units_path, entry.get("units_sha256"))
            except (FileNotFoundError, ValueError) as exc:
                if year_raw is not None:
                    failure_counts[int(year_raw)]["parse"] += 1
                else:  # pragma: no cover - manifest entries always carry doc_year
                    raise ValueError(f"{doc_id}: {exc}") from exc
                continue
            units.extend(loaded)
    else:
        jsonl_files = sorted(p for p in base.glob("*.jsonl") if p.is_file())
        if not jsonl_files:
            raise FileNotFoundError(f"no parsed corpus units found in {base}")
        for units_path in jsonl_files:
            loaded = _read_units_file(units_path, None)
            if not loaded:
                continue
            doc_id = loaded[0].doc_id
            if doc_id in seen_doc_ids:
                continue
            seen_doc_ids.add(doc_id)
            units.extend(loaded)

    if manifest is not None:
        raw_failures = manifest.get("failures") or {}
        master_years: dict[str, int] | None = None
        for kind, key in (("fetch", "fetch"), ("parse", "parse")):
            items = raw_failures.get(key) or []
            if not isinstance(items, list):
                continue
            for item in items:
                if not isinstance(item, Mapping):
                    continue
                year_raw = item.get("doc_year", item.get("year"))
                year: int | None
                if year_raw is not None:
                    year = int(year_raw)
                else:
                    if master_years is None:
                        master_years = _load_master_year_map(master_dir)
                    year = master_years.get(str(item.get("doc_id") or ""))
                if year is not None:
                    failure_counts[year][kind] += 1

    sorted_units = sorted(
        units,
        key=lambda u: (
            u.doc_year,
            u.doc_id,
            u.char_start,
            u.char_end,
            0 if u.unit_kind == "sentence" else 1,
            u.unit_id,
        ),
    )
    failure_index = {year: dict(counts) for year, counts in sorted(failure_counts.items())}
    return sorted_units, failure_index


# ------------------------------------------------------------------- scoring


def _iter_score_rows(clean_norms: Sequence[str], unit_norms: Sequence[str]):
    """Yield one similarity row (list of floats in [0, 1]) per query.

    ``rapidfuzz.fuzz.ratio / 100`` is computed in bounded chunks of queries and
    rows are consumed immediately, so memory stays small even when the
    candidate pool spans the whole corpus (year fallback).
    """
    n_q = len(clean_norms)
    n_c = len(unit_norms)
    if n_q == 0:
        return
    if n_c == 0:
        for _ in range(n_q):
            yield []
        return
    import numpy as np
    from rapidfuzz import fuzz, process

    choices = list(unit_norms)
    nonempty = np.asarray([bool(x) for x in unit_norms], dtype=bool)
    all_nonempty = bool(nonempty.all())
    chunk_rows = max(1, 2_000_000 // max(1, n_c))
    for start in range(0, n_q, chunk_rows):
        block = list(clean_norms[start : start + chunk_rows])
        matrix = process.cdist(block, choices, scorer=fuzz.ratio, workers=1, dtype=np.float64)
        for i, clean in enumerate(block):
            if not clean:
                yield np.zeros(n_c, dtype=np.float64)
                continue
            row = np.asarray(matrix[i], dtype=np.float64) / 100.0
            if not all_nonempty:
                row = row.copy()
                row[~nonempty] = 0.0
            yield row


class _Entry:
    __slots__ = ("doc_id", "unit_id", "unit_kind", "doc_year", "char_start", "raw_text", "norm")

    def __init__(self, unit: Any) -> None:
        self.doc_id = str(_unit_attr(unit, "doc_id"))
        self.unit_id = str(_unit_attr(unit, "unit_id"))
        self.unit_kind = str(_unit_attr(unit, "unit_kind"))
        self.doc_year = int(_unit_attr(unit, "doc_year"))
        self.char_start = int(_unit_attr(unit, "char_start"))
        raw_text = _unit_attr(unit, "text")
        if not isinstance(raw_text, str):
            raise ValueError(f"unit {self.unit_id!r} text must be a string")
        self.raw_text = raw_text
        self.norm = normalize_for_matching(raw_text)

    def sort_key(self) -> tuple[Any, ...]:
        return (
            self.doc_id,
            self.char_start,
            0 if self.unit_kind == "sentence" else 1,
            self.unit_id,
        )


def _prepare_entries(units: Iterable[Any]) -> list[_Entry]:
    entries = [_Entry(u) for u in units]
    entries.sort(key=_Entry.sort_key)
    return entries


def _candidate_key(sim: float, clean_norm: str, entry: _Entry) -> tuple[Any, ...]:
    exact = 0 if (clean_norm != "" and clean_norm == entry.norm) else 1
    kind_rank = 0 if entry.unit_kind == "sentence" else 1
    return (-sim, exact, kind_rank, entry.doc_id, entry.char_start, entry.unit_id)


def _missing_row(
    example: Any,
    clean_norm: str,
    tau: float,
    *,
    similarity: float,
    reason: str,
    best: _Entry | None,
    year_fallback: bool,
) -> AlignmentRow:
    return AlignmentRow(
        example_id=str(example.example_id),
        year=example.year,
        status="missing",
        reason=reason,
        doc_id=None,
        unit_id=None,
        unit_kind=None,
        similarity=float(similarity),
        aligned=False,
        tau=tau,
        ambiguous_candidates=0,
        cer=None,
        edits_ins=None,
        edits_del=None,
        edits_sub=None,
        clean_norm_len=len(clean_norm),
        ext_norm_len=None,
        best_doc_id=best.doc_id if best is not None else None,
        best_unit_id=best.unit_id if best is not None else None,
        year_fallback=year_fallback,
    )


def _row_from_scores(
    example: Any,
    clean_norm: str,
    entries: Sequence[_Entry],
    scores: Any,
    tau: float,
    failures: Mapping[int, Mapping[str, int]],
    year_fallback: bool,
) -> AlignmentRow:
    import numpy as np

    n = len(entries)
    if n == 0:
        reason = _failure_reason(failures, example.year)
        return _missing_row(
            example, clean_norm, tau, similarity=0.0, reason=reason, best=None, year_fallback=year_fallback
        )
    arr = np.asarray(scores, dtype=np.float64)
    if arr.shape != (n,):
        raise ValueError(f"score row has length {arr.size}, expected {n}")
    eligible_count = int(np.count_nonzero(arr >= tau))
    if eligible_count == 0:
        best_sim = float(arr.max())
        tied_best = np.flatnonzero(arr == best_sim)
        best_idx = min(
            (int(j) for j in tied_best), key=lambda j: _candidate_key(best_sim, clean_norm, entries[j])
        )
        return _missing_row(
            example,
            clean_norm,
            tau,
            similarity=best_sim,
            reason=MISSING_BELOW_THRESHOLD,
            best=entries[best_idx],
            year_fallback=year_fallback,
        )
    chosen_sim = float(arr.max())
    tied = np.flatnonzero(arr == chosen_sim)
    chosen_idx = min(
        (int(j) for j in tied), key=lambda j: _candidate_key(chosen_sim, clean_norm, entries[j])
    )
    chosen = entries[chosen_idx]
    cer_value, ins, dels, subs = _cer(str(example.text), chosen.raw_text)
    return AlignmentRow(
        example_id=str(example.example_id),
        year=example.year,
        status="aligned",
        reason=ALIGNED_REASON,
        doc_id=chosen.doc_id,
        unit_id=chosen.unit_id,
        unit_kind=chosen.unit_kind,
        similarity=float(chosen_sim),
        aligned=True,
        tau=tau,
        ambiguous_candidates=eligible_count - 1,
        cer=float(cer_value),
        edits_ins=int(ins),
        edits_del=int(dels),
        edits_sub=int(subs),
        clean_norm_len=len(clean_norm),
        ext_norm_len=len(chosen.norm),
        best_doc_id=None,
        best_unit_id=None,
        year_fallback=bool(
            example.year is None or int(chosen.doc_year) != int(example.year)
        ),
    )


def _align_multi(
    examples: Sequence[Any],
    units: Sequence[Any],
    tau_list: Sequence[float],
    failures: Mapping[Any, Any] | None,
    ignore_year: bool,
) -> dict[float, list[AlignmentRow]]:
    """Score each candidate pool once and derive rows for every tau in ``tau_list``."""
    failure_index = _normalise_failures(failures)
    examples_list = list(examples)
    if not examples_list:
        return {tau: [] for tau in tau_list}
    entries = _prepare_entries(units)
    by_year: dict[int, list[_Entry]] = defaultdict(list)
    for entry in entries:
        by_year[entry.doc_year].append(entry)

    # Batch scoring per candidate pool: all units by default (ignore_year=True)
    # and for year=None examples; same-year units only when ignore_year=False
    # (diagnostic). Cross-year search is recorded by year_fallback.
    groups: dict[int | None, list[int]] = defaultdict(list)
    for idx, ex in enumerate(examples_list):
        key: int | None = None if (ignore_year or ex.year is None) else int(ex.year)
        groups[key].append(idx)

    rows: dict[float, list[AlignmentRow | None]] = {tau: [None] * len(examples_list) for tau in tau_list}
    for key, indices in groups.items():
        pool: list[_Entry] = entries if key is None else by_year.get(int(key), [])
        clean_norms = [normalize_for_matching(str(examples_list[i].text)) for i in indices]
        fallback = key is None
        if not pool:
            reason = _failure_reason(failure_index, key)
            for pos, idx in enumerate(indices):
                for tau in tau_list:
                    rows[tau][idx] = _missing_row(
                        examples_list[idx],
                        clean_norms[pos],
                        tau,
                        similarity=0.0,
                        reason=reason,
                        best=None,
                        year_fallback=fallback,
                    )
            continue
        unit_norms = [e.norm for e in pool]
        for pos, scores in enumerate(_iter_score_rows(clean_norms, unit_norms)):
            idx = indices[pos]
            example = examples_list[idx]
            for tau in tau_list:
                rows[tau][idx] = _row_from_scores(
                    example, clean_norms[pos], pool, scores, tau, failure_index, fallback
                )
    return {tau: [row for row in rows[tau] if row is not None] for tau in tau_list}


def align_examples(
    examples: Sequence[Any],
    units: Sequence[Any],
    tau: float,
    *,
    failures: Mapping[Any, Any] | None = None,
    ignore_year: bool = True,
) -> list[AlignmentRow]:
    """Align every example; one row per example in input order, no silent drops.

    Candidate pool = all parsed units (primary protocol, ``ignore_year=True``).
    Aligned rows on a different document year carry ``year_fallback=True``.
    ``ignore_year=False`` restricts the search to same-year units (diagnostic).
    """
    tau = _validate_tau(tau)
    return _align_multi(examples, units, [tau], failures, ignore_year)[tau]


def align_example(
    example: Any,
    units: Sequence[Any],
    tau: float,
    *,
    failures: Mapping[Any, Any] | None = None,
    ignore_year: bool = True,
) -> AlignmentRow:
    """Align one example (DESIGN §5 interface)."""
    return align_examples([example], units, tau, failures=failures, ignore_year=ignore_year)[0]


def threshold_sweep(
    examples: Sequence[Any],
    units: Sequence[Any],
    taus: Sequence[float],
    *,
    failures: Mapping[Any, Any] | None = None,
    ignore_year: bool = True,
) -> dict[float, list[AlignmentRow]]:
    """Align at each threshold in ``taus``; results equal independent runs."""
    tau_list = [_validate_tau(t) for t in taus]
    if not tau_list:
        raise ValueError("taus must contain at least one threshold")
    if len(set(tau_list)) != len(tau_list):
        raise ValueError(f"taus contains duplicates: {tau_list}")
    return _align_multi(examples, units, tau_list, failures, ignore_year)


# ------------------------------------------------------------------ summaries


def summarize_alignment(rows: Sequence[AlignmentRow], tau: float | None = None) -> dict[str, Any]:
    """Aggregate alignment summary (aggregate values only, never text)."""
    row_list = list(rows)
    if not row_list:
        raise ValueError("summarize_alignment needs at least one row")
    rec = recovery_rate([bool(r.aligned) for r in row_list])
    cers = [float(r.cer) for r in row_list if r.aligned and r.cer is not None]
    if cers:
        cs = cer_summary(cers)
        cer_block = {"mean": float(cs["mean"]), "median": float(cs["median"]), "p90": float(cs["p90"])}
        cer_n = int(cs["n"])
    else:
        cer_block = {"mean": None, "median": None, "p90": None}
        cer_n = 0
    reasons = Counter(r.reason or "unknown" for r in row_list if not r.aligned)
    tau_value = float(tau) if tau is not None else float(row_list[0].tau)
    return {
        "n": int(rec["n"]),
        "aligned": int(rec["aligned"]),
        "missing": int(rec["missing"]),
        "recovery": float(rec["recovery"]),
        "recovery_ci95": [float(x) for x in rec["ci95"]],
        "cer": cer_block,
        "cer_n": cer_n,
        "ambiguous_total": int(sum(int(r.ambiguous_candidates) for r in row_list)),
        "missing_reasons": {k: int(v) for k, v in sorted(reasons.items())},
        "tau": tau_value,
    }


def sweep_summary(rows_by_tau: Mapping[float, Sequence[AlignmentRow]]) -> dict[str, dict[str, Any]]:
    """Summaries keyed by formatted tau (``'0.80'``, ``'0.90'``, ``'0.95'``)."""
    out: dict[str, dict[str, Any]] = {}
    for tau in rows_by_tau:
        key = f"{float(tau):.2f}"
        out[key] = summarize_alignment(rows_by_tau[tau], tau=float(tau))
    return out


# --------------------------------------------------------------------- CSV IO


def _lookup_text(
    text_lookup: Mapping[str, Any] | None, example_id: str, key: str
) -> str | None:
    if not text_lookup:
        return None
    entry = text_lookup.get(example_id)
    if entry is None:
        return None
    if isinstance(entry, Mapping):
        value = entry.get(key)
    elif isinstance(entry, (tuple, list)) and len(entry) == 2:
        value = entry[0] if key == "clean_text" else entry[1]
    else:
        value = entry if key == "clean_text" else None
    return None if value is None else str(value)


def write_alignment_csv(
    rows: Sequence[AlignmentRow],
    path: str | Path,
    *,
    include_text: bool = True,
    text_lookup: Mapping[str, Any] | None = None,
) -> Path:
    """Write deterministic alignment CSV (text columns only under gitignored runs/)."""
    header = ALIGNMENT_COLUMNS + (TEXT_COLUMNS if include_text else ())
    out_rows: list[list[Any]] = []
    for row in rows:
        data = row.to_dict()
        cells = [data[name] for name in ALIGNMENT_COLUMNS]
        if include_text:
            cells.append(_lookup_text(text_lookup, row.example_id, "clean_text") or "")
            cells.append(_lookup_text(text_lookup, row.example_id, "extracted_text") or "")
        out_rows.append(cells)
    return _write_csv_atomic(path, header, out_rows)


def read_alignment_csv(
    path: str | Path, *, with_text: bool = False
) -> list[AlignmentRow] | tuple[list[AlignmentRow], dict[str, dict[str, str | None]]]:
    """Read an alignment CSV; optionally return ``(rows, texts_by_example)``."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"alignment CSV not found: {p}")
    rows: list[AlignmentRow] = []
    texts: dict[str, dict[str, str | None]] = {}
    with p.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = reader.fieldnames or []
        required = {"example_id", "status", "tau"}
        missing = sorted(required - set(fieldnames))
        if missing:
            raise ValueError(f"{p}: missing columns {missing}")
        for lineno, raw in enumerate(reader, start=2):
            try:
                row = AlignmentRow.from_dict(raw)
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"{p}:{lineno}: {exc}") from exc
            rows.append(row)
            if "clean_text" in raw or "extracted_text" in raw:
                ext = raw.get("extracted_text") or None
                texts[row.example_id] = {"clean_text": raw.get("clean_text") or "", "extracted_text": ext}
    if with_text:
        return rows, texts
    return rows


# ---------------------------------------------------------------------- audit


def _sample_item(sample: str, row: AlignmentRow, text_by_example: Mapping[str, Any] | None) -> dict[str, Any]:
    item = row.to_dict()
    item["sample"] = sample
    item["clean_text"] = _lookup_text(text_by_example, row.example_id, "clean_text") or ""
    item["extracted_text"] = _lookup_text(text_by_example, row.example_id, "extracted_text") or ""
    return item


def draw_audit_samples(
    rows: Sequence[AlignmentRow],
    *,
    seed: int = AUDIT_SEED,
    n_primary: int = 50,
    n_low: int = 20,
    n_missing: int = 10,
    text_by_example: Mapping[str, Any] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Draw audit samples A (uniform), B (lowest similarity) and missing checks.

    - ``A``: ``n_primary`` aligned pairs drawn uniformly without replacement
      (seed 20261219) from aligned rows sorted by ``example_id``.
    - ``B``: the ``n_low`` lowest-similarity aligned pairs not already in ``A``
      (flagged separately; never part of the precision estimate).
    - ``missing``: ``n_missing`` missing rows drawn uniformly (or all if fewer).
    """
    row_list = list(rows)
    if not row_list:
        raise ValueError("draw_audit_samples needs at least one row")
    for name, value in (("seed", seed), ("n_primary", n_primary), ("n_low", n_low), ("n_missing", n_missing)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} must be an integer; got {value!r}")
    if n_primary < 0 or n_low < 0 or n_missing < 0:
        raise ValueError("sample sizes must be non-negative")

    aligned = sorted((r for r in row_list if r.aligned), key=lambda r: r.example_id)
    missing = sorted((r for r in row_list if not r.aligned), key=lambda r: r.example_id)
    rng = random.Random(seed)

    k_a = min(n_primary, len(aligned))
    sample_a = rng.sample(aligned, k_a) if k_a else []
    seen = {r.example_id for r in sample_a}

    remaining = [r for r in aligned if r.example_id not in seen]
    remaining.sort(
        key=lambda r: (float(r.similarity if r.similarity is not None else 1.0), r.example_id)
    )
    sample_b = remaining[: min(n_low, len(remaining))]

    k_m = min(n_missing, len(missing))
    sample_missing = rng.sample(missing, k_m) if k_m else []

    return {
        "A": [_sample_item("A", r, text_by_example) for r in sample_a],
        "B": [_sample_item("B", r, text_by_example) for r in sample_b],
        "missing": [_sample_item("missing", r, text_by_example) for r in sample_missing],
    }


def write_audit_worksheet(
    path: str | Path,
    samples: Mapping[str, Sequence[Mapping[str, Any]]],
    text_lookup: Mapping[str, Any] | None = None,
) -> Path:
    """Write the manual audit worksheet CSV (blank ``confirmed`` / ``note``)."""
    out_rows: list[list[Any]] = []
    for tag in ALIGN_SAMPLE_TAGS:
        for item in samples.get(tag, []) or []:
            example_id = str(item["example_id"])
            clean = item.get("clean_text") or _lookup_text(text_lookup, example_id, "clean_text") or ""
            extracted = (
                item.get("extracted_text") or _lookup_text(text_lookup, example_id, "extracted_text") or ""
            )
            out_rows.append(
                [
                    tag,
                    example_id,
                    item.get("tau"),
                    item.get("similarity"),
                    item.get("cer"),
                    item.get("doc_id"),
                    item.get("unit_id"),
                    item.get("unit_kind"),
                    item.get("reason"),
                    clean,
                    extracted,
                    "",
                    "",
                ]
            )
    return _write_csv_atomic(path, AUDIT_COLUMNS, out_rows)


def score_audit_worksheet(
    path: str | Path,
    *,
    alignment_rows: Sequence[AlignmentRow] | Mapping[str, AlignmentRow] | None = None,
) -> dict[str, Any]:
    """Score a filled audit worksheet and return precision with a Wilson 95% CI.

    Only sample ``A`` answers count towards precision (``confirmed`` must be
    ``yes`` or ``no``; blanks raise). When ``alignment_rows`` is given, the
    worksheet is joined to the alignment pairs by ``example_id`` and rows must
    exist, sample A must be aligned, and doc/unit ids must match.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"audit worksheet not found: {p}")
    with p.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = reader.fieldnames or []
        required = {"sample", "example_id", "confirmed"}
        missing_cols = sorted(required - set(fieldnames))
        if missing_cols:
            raise ValueError(f"{p}: missing columns {missing_cols}")
        raw_rows = list(reader)
    if not raw_rows:
        raise ValueError(f"{p}: audit worksheet has no rows")

    join_map: dict[str, AlignmentRow] | None = None
    if alignment_rows is not None:
        if isinstance(alignment_rows, Mapping):
            join_map = {str(k): v for k, v in alignment_rows.items()}
        else:
            join_map = {}
            for row in alignment_rows:
                if isinstance(row, AlignmentRow):
                    r = row
                elif isinstance(row, Mapping):
                    r = AlignmentRow.from_dict(row)
                else:
                    raise ValueError("alignment_rows must contain AlignmentRow objects or mappings")
                if r.example_id in join_map:
                    raise ValueError(f"duplicate alignment example_id {r.example_id!r}")
                join_map[r.example_id] = r

    n_a = 0
    confirmed = 0
    n_b = 0
    n_missing = 0
    seen_a: set[str] = set()
    seen_any: set[str] = set()
    for lineno, raw in enumerate(raw_rows, start=2):
        tag = (raw.get("sample") or "").strip().lower()
        example_id = (raw.get("example_id") or "").strip()
        if not example_id:
            raise ValueError(f"{p}:{lineno}: empty example_id")
        if tag not in ("a", "b", "missing"):
            raise ValueError(f"{p}:{lineno}: unknown sample tag {raw.get('sample')!r}")
        if example_id in seen_any:
            raise ValueError(f"{p}:{lineno}: duplicate example_id {example_id!r} in worksheet")
        seen_any.add(example_id)
        if join_map is not None:
            pair = join_map.get(example_id)
            if pair is None:
                raise ValueError(f"{p}:{lineno}: example_id {example_id!r} not in alignment rows")
            if tag == "a" and not pair.aligned:
                raise ValueError(f"{p}:{lineno}: sample A example {example_id!r} is not aligned")
            if tag == "missing" and pair.aligned:
                raise ValueError(f"{p}:{lineno}: sample 'missing' example {example_id!r} is aligned")
            if tag == "a":
                ws_doc = (raw.get("doc_id") or "").strip()
                ws_unit = (raw.get("unit_id") or "").strip()
                if ws_doc and pair.doc_id and ws_doc != pair.doc_id:
                    raise ValueError(f"{p}:{lineno}: doc_id mismatch for {example_id!r}")
                if ws_unit and pair.unit_id and ws_unit != pair.unit_id:
                    raise ValueError(f"{p}:{lineno}: unit_id mismatch for {example_id!r}")
        if tag == "a":
            if example_id in seen_a:
                raise ValueError(f"{p}:{lineno}: duplicate sample A example_id {example_id!r}")
            seen_a.add(example_id)
            answer = (raw.get("confirmed") or "").strip().lower()
            if answer not in ("yes", "no"):
                raise ValueError(
                    f"{p}:{lineno}: sample A row {example_id!r} needs confirmed = yes or no; "
                    f"got {raw.get('confirmed')!r}"
                )
            n_a += 1
            if answer == "yes":
                confirmed += 1
        elif tag == "b":
            n_b += 1
        else:
            n_missing += 1

    if n_a == 0:
        raise ValueError(f"{p}: no sample A rows to score")
    precision = confirmed / n_a
    lo, hi = wilson_ci(confirmed, n_a)
    return {
        "n": int(n_a),
        "confirmed": int(confirmed),
        "precision": float(precision),
        "ci95": [float(lo), float(hi)],
        "low_similarity_flagged": int(n_b),
        "missing_checked": int(n_missing),
    }


__all__ = [
    "ALIGNED_REASON",
    "ALIGNMENT_COLUMNS",
    "AUDIT_COLUMNS",
    "AUDIT_SEED",
    "AlignmentRow",
    "MISSING_BELOW_THRESHOLD",
    "MISSING_FETCH_FAILURE",
    "MISSING_NO_CANDIDATE",
    "MISSING_PARSE_FAILURE",
    "TEXT_COLUMNS",
    "align_example",
    "align_examples",
    "draw_audit_samples",
    "load_parsed_units",
    "read_alignment_csv",
    "score_audit_worksheet",
    "summarize_alignment",
    "sweep_summary",
    "threshold_sweep",
    "write_alignment_csv",
    "write_audit_worksheet",
]
