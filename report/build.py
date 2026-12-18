"""Report builder for finprompt (DESIGN §7, §9; artifact 11 §5–§8).

Turns frozen prediction files into ``metrics.json``, ``REPORT.md``, the twelve
CSV tables and the four SVG figures. Numbers are never typed by hand.

Units
-----
``metrics.json`` stores full-precision fractions in [0, 1] for accuracies, F1,
shares, error rates, recovery and CER. Every key ending in ``_pp`` (and
``spread_ci95`` / ``delta_ci95``) is in percentage points. Tables and
``REPORT.md`` round only for display (accuracies/shares in % with 1 decimal,
spreads/deltas in pp with 1 decimal, weighted F1 with 3 decimals, p-values with
4 decimals or ``<0.0001``).

Inputs
------
A *runs tree* holds one directory per run: ``<runs_dir>/<run_id>/manifest.json``
and ``predictions.jsonl`` (17-field prediction rows, DESIGN §4.4). Only complete
runs with ``git_dirty == false`` are used. Run kinds are recognised from the
``run_id`` and manifest: ``*_parta_<slot>_all56`` runs (L1–L3, 56 configs),
``*_parta_A0_bare`` (anchor, config_id ``anchor-bare``, expanded to all configs
after an invariance check), and ``*_partb_<slot>_base`` runs (extracted side,
aligned examples only). The latest full run per slot is selected.

Part B side inputs live in ``<part_b_dir>`` (default ``runs/partb``; fixture
inputs: ``tests/fixtures/report_inputs/part_b``): ``alignment.csv`` (one row per
primary test example with DESIGN §4.7 AlignmentRow fields), ``audit.json``
(``n``, ``confirmed``, optional ``precision``, ``ci95``,
``low_similarity_flagged``, ``missing_checked``, ``notes``) and
``thresholds.json`` (keys ``0.80``, ``0.90``, ``0.95``; each value has
``aligned``, ``missing``, ``recovery``, ``cer_mean`` and ``classifiers``).

Clean-side Part B predictions come from the Part A base config
(``cfg-cef9e7ea`` for LLMs, ``anchor-bare`` for A0); they are never recomputed.
An optional ``gpu_hours.json`` (``{"total": 0.0}`` or a number) sits next to the
runs tree.

The fixture tree is ``tests/fixtures/report_inputs/`` with a miniature ``runs/``
tree, ``part_b/`` files and ``gpu_hours.json``. It is synthetic only.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from report import metrics as m
from report import stats as st

ROOT = Path(__file__).resolve().parents[1]
PLANNED_CALLS = 85808
PLACEHOLDER_HEADLINE = "Headline pending real runs — see report/REPORT.md."
FOMC_ROBERTA_ID = "gtfintechlab/FOMC-RoBERTa"
ANCHOR_SLOT = "A0"
LOCAL_SLOTS: tuple[str, ...] = ("L1", "L2", "L3")
GRID_NAMES: tuple[str, ...] = ("all56", "ofat", "random40")
MANIFEST_KEYS: tuple[str, ...] = (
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
FIXTURE_SUBDIR = "report_inputs"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class RunBundle:
    """One complete, clean run selected for the report."""

    run_id: str
    slot: str
    kind: str  # "part_a_llm" | "part_a_anchor" | "part_b"
    model_id: str
    model_revision: str
    manifest: dict[str, Any]
    rows: list[dict[str, Any]]
    source_dir: Path


@dataclass
class ReportInputs:
    runs: list[RunBundle]
    alignment_rows: list[dict[str, Any]]
    audit: dict[str, Any]
    thresholds: dict[str, Any]
    gpu_hours: float = 0.0
    warnings: list[str] = field(default_factory=list)


def load_base_config(path: Path | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path else ROOT / "configs" / "base.yaml"
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"base config at {cfg_path} is not a mapping")
    return data


def load_grids(config_dir: Path | None = None) -> dict[str, Any]:
    """Load the frozen OFAT + random-40 grids (56 local configs)."""
    cdir = Path(config_dir) if config_dir else ROOT / "configs"
    ofat = json.loads((cdir / "grid_ofat.json").read_text(encoding="utf-8"))
    rand = json.loads((cdir / "grid_random40.json").read_text(encoding="utf-8"))
    ofat_entries = ofat.get("configs") or []
    rand_entries = rand.get("configs") or []
    if len(ofat_entries) != 16 or len(rand_entries) != 40:
        raise ValueError(
            f"expected 16 OFAT and 40 random configs; got {len(ofat_entries)} and {len(rand_entries)}"
        )
    ofat_ids = [str(e["config_id"]) for e in ofat_entries]
    rand_ids = [str(e["config_id"]) for e in rand_entries]
    local_order = ofat_ids + rand_ids
    if len(set(local_order)) != 56:
        raise ValueError("grid config ids are not unique")
    config_by_id: dict[str, dict[str, str]] = {}
    for entry in ofat_entries + rand_entries:
        config_by_id[str(entry["config_id"])] = {str(k): str(v) for k, v in entry["config"].items()}
    base_entry = ofat_entries[0]
    return {
        "base_config_id": str(ofat.get("base_config_id", base_entry["config_id"])),
        "ofat_ids": ofat_ids,
        "random_ids": rand_ids,
        "local_order": local_order,
        "ofat_entries": ofat_entries,
        "random_entries": rand_entries,
        "config_by_id": config_by_id,
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                obj = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON ({exc})") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{lineno}: prediction row is not an object")
            rows.append(obj)
    return rows


def _pred_value(row: dict[str, Any]) -> int | None:
    """Predicted label id, or None when unparsed / missing."""
    if row.get("parsed") is False:
        return None
    value = row.get("predicted_label")
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value not in m.LABELS:
        raise ValueError(f"invalid predicted_label {value!r} for {row.get('example_id')!r}")
    return int(value)


def _gold_value(row: dict[str, Any]) -> int:
    value = row.get("gold_label")
    if isinstance(value, bool) or not isinstance(value, int) or value not in m.LABELS:
        raise ValueError(f"invalid gold_label {value!r} for {row.get('example_id')!r}")
    return int(value)


def _validate_manifest(manifest: dict[str, Any], where: str) -> list[str]:
    problems = [f"{where}: missing manifest key {key!r}" for key in MANIFEST_KEYS if key not in manifest]
    if manifest.get("schema_version") != "1.0":
        problems.append(f"{where}: schema_version must be '1.0'")
    if manifest.get("status") not in ("complete", "failed"):
        problems.append(f"{where}: status must be 'complete' or 'failed'")
    dataset = manifest.get("dataset")
    if not isinstance(dataset, dict) or not isinstance(dataset.get("n"), int) or dataset.get("n", 0) < 1:
        problems.append(f"{where}: dataset.n must be a positive integer")
    counts = manifest.get("counts")
    if not isinstance(counts, dict):
        problems.append(f"{where}: counts must be an object")
    files = manifest.get("files")
    if not isinstance(files, dict) or not isinstance(files.get("predictions_sha256"), str):
        problems.append(f"{where}: files.predictions_sha256 is missing")
    models = manifest.get("models")
    if not isinstance(models, list) or not models or not isinstance(models[0], dict):
        problems.append(f"{where}: models must be a non-empty list")
    return problems


def discover_runs(runs_dir: Path) -> tuple[list[RunBundle], list[str]]:
    """Read every run directory, keep the latest complete clean run per slot/kind."""
    runs_dir = Path(runs_dir)
    if not runs_dir.is_dir():
        raise ValueError(f"runs directory not found: {runs_dir}")
    warnings: list[str] = []
    candidates: list[RunBundle] = []
    for child in sorted(runs_dir.iterdir()):
        if not child.is_dir():
            continue
        manifest_path = child / "manifest.json"
        pred_path = child / "predictions.jsonl"
        if not manifest_path.is_file() or not pred_path.is_file():
            continue
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            warnings.append(f"{child.name}: unreadable manifest ({exc})")
            continue
        if not isinstance(manifest, dict):
            warnings.append(f"{child.name}: manifest is not an object")
            continue
        problems = _validate_manifest(manifest, child.name)
        if problems:
            raise ValueError("; ".join(problems[:5]))
        run_id = str(manifest["run_id"])
        if run_id != child.name:
            raise ValueError(f"{child.name}: manifest run_id {run_id!r} does not match folder name")
        if manifest["status"] != "complete":
            warnings.append(f"{run_id}: skipped (status={manifest['status']!r})")
            continue
        if manifest.get("git_dirty") is not False:
            warnings.append(f"{run_id}: skipped (git_dirty is not false)")
            continue
        actual_sha = sha256_file(pred_path)
        expected_sha = str(manifest["files"]["predictions_sha256"])
        if actual_sha != expected_sha:
            raise ValueError(f"{run_id}: predictions sha256 mismatch ({actual_sha} != {expected_sha})")
        model_entry = manifest["models"][0]
        slot = str(model_entry.get("slot", ""))
        if not slot:
            raise ValueError(f"{run_id}: models[0].slot is empty")
        if "_partb_" in run_id:
            kind = "part_b"
        elif slot == ANCHOR_SLOT:
            kind = "part_a_anchor"
        else:
            kind = "part_a_llm"
        rows = _read_jsonl(pred_path)
        candidates.append(
            RunBundle(
                run_id=run_id,
                slot=slot,
                kind=kind,
                model_id=str(model_entry.get("model_id") or ""),
                model_revision=str(model_entry.get("model_revision") or ""),
                manifest=manifest,
                rows=rows,
                source_dir=child,
            )
        )
    groups: dict[tuple[str, str], list[RunBundle]] = {}
    for bundle in candidates:
        groups.setdefault((bundle.kind, bundle.slot), []).append(bundle)
    selected: list[RunBundle] = []
    order_rank = {slot: i for i, slot in enumerate(LOCAL_SLOTS)}

    def _sort_key(bundle: RunBundle) -> tuple[int, str, str]:
        n = int(bundle.manifest["dataset"]["n"])
        return (n, str(bundle.manifest.get("started_utc", "")), bundle.run_id)

    def _group_order(item: tuple[tuple[str, str], list[RunBundle]]) -> tuple[int, int, str]:
        (kind, slot), _ = item
        kind_rank = {"part_a_llm": 0, "part_a_anchor": 1, "part_b": 2}[kind]
        return (kind_rank, order_rank.get(slot, 99), slot)

    for (kind, slot), bundles in sorted(groups.items(), key=_group_order):
        best = sorted(bundles, key=_sort_key, reverse=True)[0]
        if kind == "part_a_llm":
            n_configs = int(best.manifest.get("config_set", {}).get("n_configs", 0))
            if n_configs != 56:
                raise ValueError(f"{best.run_id}: Part A LLM run must cover 56 configs; got {n_configs}")
        if kind == "part_a_anchor":
            n_configs = int(best.manifest.get("config_set", {}).get("n_configs", 0))
            if n_configs != 1:
                raise ValueError(f"{best.run_id}: anchor run must have n_configs == 1; got {n_configs}")
        selected.append(best)
    if not selected:
        raise ValueError(f"no complete clean runs found in {runs_dir}")
    ns = {int(b.manifest["dataset"]["n"]) for b in selected}
    if len(ns) != 1:
        raise ValueError(f"selected runs disagree on dataset.n: {sorted(ns)}")
    return selected, warnings


def _read_gpu_hours(path: Path | None) -> float:
    if path is None or not Path(path).is_file():
        return 0.0
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, (int, float)) and not isinstance(data, bool):
        value = float(data)
    elif isinstance(data, dict):
        if "total" in data:
            value = float(data["total"])
        else:
            value = float(sum(v for v in data.values() if isinstance(v, (int, float)) and not isinstance(v, bool)))
    else:
        raise ValueError(f"{path}: gpu_hours must be a number or an object")
    if value < 0 or not math.isfinite(value):
        raise ValueError(f"{path}: gpu_hours must be a finite non-negative number")
    return value


def load_alignment_csv(path: Path) -> list[dict[str, Any]]:
    """Read the 496-row Part B alignment table (DESIGN §4.7 AlignmentRow)."""
    path = Path(path)
    required = (
        "example_id",
        "status",
        "aligned",
        "reason",
        "similarity",
        "cer",
        "doc_id",
        "unit_id",
        "unit_kind",
        "tau",
        "ambiguous_candidates",
    )
    rows: list[dict[str, Any]] = []
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"{path}: empty alignment CSV")
        missing_cols = [c for c in required if c not in reader.fieldnames]
        if missing_cols:
            raise ValueError(f"{path}: alignment CSV missing columns: {missing_cols}")
        for lineno, raw in enumerate(reader, start=2):
            if not any((v or "").strip() for v in raw.values()):
                continue
            status = (raw["status"] or "").strip()
            if status not in ("aligned", "missing"):
                raise ValueError(f"{path}:{lineno}: invalid status {status!r}")
            aligned_text = (raw["aligned"] or "").strip().lower()
            if aligned_text in ("true", "1", "yes"):
                aligned = True
            elif aligned_text in ("false", "0", "no"):
                aligned = False
            else:
                raise ValueError(f"{path}:{lineno}: invalid aligned value {raw['aligned']!r}")
            if aligned != (status == "aligned"):
                raise ValueError(f"{path}:{lineno}: status {status!r} disagrees with aligned={aligned}")

            def _opt_float(name: str) -> float | None:
                text = (raw.get(name) or "").strip()
                return None if text == "" else float(text)

            def _opt_int(name: str) -> int | None:
                text = (raw.get(name) or "").strip()
                return None if text == "" else int(float(text))

            cer_value = _opt_float("cer")
            if aligned and cer_value is None:
                raise ValueError(f"{path}:{lineno}: aligned row needs a cer value")
            row = {
                "example_id": (raw["example_id"] or "").strip(),
                "year": _opt_int("year"),
                "status": status,
                "aligned": aligned,
                "reason": (raw.get("reason") or "").strip(),
                "doc_id": (raw.get("doc_id") or "").strip() or None,
                "unit_id": (raw.get("unit_id") or "").strip() or None,
                "unit_kind": (raw.get("unit_kind") or "").strip() or None,
                "similarity": _opt_float("similarity"),
                "tau": _opt_float("tau"),
                "ambiguous_candidates": _opt_int("ambiguous_candidates") or 0,
                "cer": cer_value,
                "edits_ins": _opt_int("edits_ins"),
                "edits_del": _opt_int("edits_del"),
                "edits_sub": _opt_int("edits_sub"),
                "clean_norm_len": _opt_int("clean_norm_len"),
                "ext_norm_len": _opt_int("ext_norm_len"),
            }
            rows.append(row)
    if not rows:
        raise ValueError(f"{path}: alignment CSV has no data rows")
    ids = [r["example_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate example_id in alignment CSV")
    return rows


def load_audit_json(path: Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: audit JSON must be an object")
    for key in ("n", "confirmed"):
        if key not in data:
            raise ValueError(f"{path}: audit JSON missing key {key!r}")
    n = int(data["n"])
    confirmed = int(data["confirmed"])
    if n < 1 or not (0 <= confirmed <= n):
        raise ValueError(f"{path}: audit needs n >= 1 and 0 <= confirmed <= n; got n={n}, confirmed={confirmed}")
    precision = confirmed / n
    if "precision" in data and abs(float(data["precision"]) - precision) > 1e-9:
        raise ValueError(f"{path}: audit precision {data['precision']!r} != confirmed/n {precision!r}")
    ci = data.get("ci95")
    if ci is None:
        ci = list(st.wilson_ci(confirmed, n))
    else:
        if not isinstance(ci, (list, tuple)) or len(ci) != 2:
            raise ValueError(f"{path}: audit ci95 must be [lo, hi]")
        ci = [float(ci[0]), float(ci[1])]
    return {
        "n": n,
        "confirmed": confirmed,
        "precision": float(precision),
        "ci95": ci,
        "low_similarity_flagged": int(data.get("low_similarity_flagged", 0)),
        "missing_checked": int(data.get("missing_checked", 0)),
        "notes": str(data.get("notes", "")),
    }


def load_thresholds_json(path: Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: thresholds JSON must be an object")
    out: dict[str, Any] = {}
    for key, value in data.items():
        try:
            label = f"{float(key):.2f}"
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{path}: bad threshold key {key!r}") from exc
        if not isinstance(value, dict):
            raise ValueError(f"{path}: threshold {label} must be an object")
        for key in ("n", "aligned", "missing", "recovery", "cer_mean", "classifiers"):
            if key not in value:
                raise ValueError(f"{path}: threshold {label} missing {key!r}")
        clfs = value["classifiers"]
        if not isinstance(clfs, dict) or not clfs:
            raise ValueError(f"{path}: threshold {label} needs a non-empty 'classifiers' object")
        for slot, c in clfs.items():
            if not isinstance(c, dict):
                raise ValueError(f"{path}: threshold {label} classifier {slot!r} must be an object")
            for key in ("e_clean", "e2e", "delta_pp", "delta_ci95", "missing", "missing_clean_right", "identity_ok"):
                if key not in c:
                    raise ValueError(f"{path}: threshold {label} classifier {slot!r} missing {key!r}")
        out[label] = value
    for label in ("0.80", "0.90", "0.95"):
        if label not in out:
            raise ValueError(f"{path}: thresholds JSON missing '{label}'")
    return {label: out[label] for label in sorted(out)}


def load_part_b_inputs(part_b_dir: Path) -> dict[str, Any]:
    part_b_dir = Path(part_b_dir)
    for name in ("alignment.csv", "audit.json", "thresholds.json"):
        if not (part_b_dir / name).is_file():
            raise ValueError(f"Part B input missing: {part_b_dir / name}")
    return {
        "alignment_rows": load_alignment_csv(part_b_dir / "alignment.csv"),
        "audit": load_audit_json(part_b_dir / "audit.json"),
        "thresholds": load_thresholds_json(part_b_dir / "thresholds.json"),
    }


def _resolve_fixture_root(fixtures_dir: Path) -> Path:
    base = Path(fixtures_dir)
    sub = base / FIXTURE_SUBDIR
    return sub if sub.is_dir() else base


def load_fixture_inputs(fixtures_dir: Path) -> ReportInputs:
    root = _resolve_fixture_root(fixtures_dir)
    runs, warnings = discover_runs(root / "runs")
    part_b = load_part_b_inputs(root / "part_b")
    return ReportInputs(
        runs=runs,
        alignment_rows=part_b["alignment_rows"],
        audit=part_b["audit"],
        thresholds=part_b["thresholds"],
        gpu_hours=_read_gpu_hours(root / "gpu_hours.json"),
        warnings=warnings,
    )


def load_run_inputs(
    runs_dir: Path,
    part_b_dir: Path | None = None,
    gpu_hours_path: Path | None = None,
) -> ReportInputs:
    runs_dir = Path(runs_dir)
    pb_dir = Path(part_b_dir) if part_b_dir else runs_dir / "partb"
    runs, warnings = discover_runs(runs_dir)
    part_b = load_part_b_inputs(pb_dir)
    if gpu_hours_path:
        gh_path = Path(gpu_hours_path)
    else:
        gh_path = runs_dir / "gpu_hours.json"
        for cand in (runs_dir / "gpu_hours.json", runs_dir.parent / "gpu_hours.json"):
            if cand.is_file():
                gh_path = cand
                break
    return ReportInputs(
        runs=runs,
        alignment_rows=part_b["alignment_rows"],
        audit=part_b["audit"],
        thresholds=part_b["thresholds"],
        gpu_hours=_read_gpu_hours(gh_path),
        warnings=warnings,
    )


def _run_predictions(rows: list[dict[str, Any]], slot: str, example_ids: list[str]) -> dict[str, list[int | None]]:
    """Group one run's rows into ``{config_id: [prediction per example_id]}``."""
    index = {eid: i for i, eid in enumerate(example_ids)}
    seen: dict[str, list[int | None]] = {}
    filled: dict[str, set[int]] = {}
    for row in rows:
        if str(row.get("slot")) != slot:
            raise ValueError(f"prediction row slot {row.get('slot')!r} != run slot {slot!r}")
        cid = str(row.get("config_id"))
        eid = str(row.get("example_id"))
        if eid not in index:
            raise ValueError(f"unknown example_id {eid!r} in run rows for slot {slot}")
        if cid not in seen:
            seen[cid] = [None] * len(example_ids)
            filled[cid] = set()
        pos = index[eid]
        if pos in filled[cid]:
            raise ValueError(f"duplicate prediction for example {eid!r} in config {cid!r}")
        seen[cid][pos] = _pred_value(row)
        filled[cid].add(pos)
    for cid, positions in filled.items():
        if len(positions) != len(example_ids):
            raise ValueError(
                f"config {cid!r} (slot {slot}) has {len(positions)} rows for {len(example_ids)} examples"
            )
    return seen


def _ofat_factor_level(base_cfg: dict[str, str], cfg: dict[str, str], config_id: str) -> tuple[str, str]:
    diffs = [(k, base_cfg[k], cfg[k]) for k in base_cfg if cfg.get(k) != base_cfg[k]]
    if len(diffs) != 1:
        raise ValueError(f"OFAT config {config_id!r} must differ from base in exactly one factor; got {diffs}")
    factor, _, level = diffs[0]
    return str(factor), str(level)


def _model_analytics(
    run: RunBundle,
    *,
    slot: str,
    kind: str,
    example_ids: list[str],
    gold: list[int],
    grid: dict[str, Any],
    base_cfg: dict[str, Any],
    indices: Any,
) -> dict[str, Any]:
    n = len(example_ids)
    config_order: list[str] = list(grid["local_order"])
    ofat_ids: list[str] = list(grid["ofat_ids"])
    random_ids: list[str] = list(grid["random_ids"])
    base_id: str = str(base_cfg["base_config_id"])
    if base_id != grid["base_config_id"]:
        raise ValueError(f"base_config_id {base_id!r} != grid base {grid['base_config_id']!r}")
    raw = _run_predictions(run.rows, run.slot, example_ids)
    if kind == "part_a_anchor":
        allowed = set(grid["local_order"]) | {"anchor-bare"}
        unknown = [cid for cid in raw if cid not in allowed]
        if unknown:
            raise ValueError(f"anchor run has unexpected config ids: {unknown}")
        vectors = list(raw.values())
        if not vectors:
            raise ValueError("anchor run has no prediction rows")
        shared = list(m.anchor_invariance(vectors))
        preds_by_config = {cid: list(shared) for cid in config_order}
    else:
        missing_cfgs = [cid for cid in config_order if cid not in raw]
        extra_cfgs = [cid for cid in raw if cid not in set(config_order)]
        if missing_cfgs or extra_cfgs:
            raise ValueError(
                f"{run.run_id}: config set mismatch (missing {len(missing_cfgs)}, extra {len(extra_cfgs)})"
            )
        preds_by_config = {cid: raw[cid] for cid in config_order}

    # Per-config accuracy, weighted F1 and per-class PRF.
    per_config: list[dict[str, Any]] = []
    for cid in config_order:
        pred = preds_by_config[cid]
        corr = sum(1 for g, p in zip(gold, pred, strict=True) if p is not None and p == g)
        prf = m.per_class_prf(gold, pred)
        per_config.append(
            {
                "config_id": cid,
                "n": n,
                "accuracy": float(corr / n),
                "correct": int(corr),
                "unparsed": int(sum(1 for p in pred if p is None)),
                "weighted_f1": float(m.weighted_f1(gold, pred)),
                "prf": {
                    int(k): {
                        kk: float(vv) if kk != "support" else int(vv) for kk, vv in v.items()
                    }
                    for k, v in prf.items()
                },
            }
        )
    pc_by_id = {row["config_id"]: row for row in per_config}

    # Spread summaries per grid subset (all56 / ofat / random40).
    grid_summaries: dict[str, Any] = {}
    for gname, ids in (("all56", config_order), ("ofat", ofat_ids), ("random40", random_ids)):
        subset = {cid: preds_by_config[cid] for cid in ids}
        ss = m.spread_summary(gold, subset, ids, indices)
        wf1 = [pc_by_id[cid]["weighted_f1"] for cid in ids]
        best_row = pc_by_id[ss["best"]["config_id"]]
        worst_row = pc_by_id[ss["worst"]["config_id"]]
        grid_summaries[gname] = {
            "n": n,
            "n_configs": len(ids),
            "best": {
                "config_id": ss["best"]["config_id"],
                "accuracy": float(ss["best"]["accuracy"]),
                "correct": int(best_row["correct"]),
                "ci95": list(st.wilson_ci(int(best_row["correct"]), n)),
                "tie_count": int(ss["best"]["tie_count"]),
                "tied_config_ids": list(ss["best"]["tied_config_ids"]),
            },
            "worst": {
                "config_id": ss["worst"]["config_id"],
                "accuracy": float(ss["worst"]["accuracy"]),
                "correct": int(worst_row["correct"]),
                "ci95": list(st.wilson_ci(int(worst_row["correct"]), n)),
                "tie_count": int(ss["worst"]["tie_count"]),
                "tied_config_ids": list(ss["worst"]["tied_config_ids"]),
            },
            "spread_pp": float(ss["spread_pp"]),
            "spread_ci95": [float(x) for x in ss["spread_ci95"]],
            "mean_accuracy": float(ss["mean_accuracy"]),
            "weighted_f1_min": float(min(wf1)),
            "weighted_f1_max": float(max(wf1)),
        }

    # OFAT contrasts and factor ranges.
    ofat_base_cfg = {str(k): str(v) for k, v in base_cfg["base_config"].items()}
    contrasts_input: list[tuple[str, str, str, list[int | None]]] = []
    for entry in grid["ofat_entries"]:
        cid = str(entry["config_id"])
        if cid == base_id:
            continue
        factor, level = _ofat_factor_level(ofat_base_cfg, grid["config_by_id"][cid], cid)
        contrasts_input.append((factor, level, cid, preds_by_config[cid]))
    if len(contrasts_input) != 15:
        raise ValueError(f"expected 15 OFAT contrasts, got {len(contrasts_input)}")
    contrasts = m.ofat_contrasts(gold, preds_by_config[base_id], contrasts_input, alpha=0.05)
    levels_by_factor = {str(k): [str(x) for x in v] for k, v in base_cfg["levels"].items()}
    base_level_by_factor = {str(k): str(v) for k, v in base_cfg["base_config"].items()}
    ranges = m.factor_ranges(contrasts, levels_by_factor, base_level_by_factor)
    range_by_factor = {row["factor"]: row for row in ranges}
    contrast_by_key = {(row["factor"], row["level"]): row for row in contrasts}
    per_factor: dict[str, Any] = {}
    for factor, levels in levels_by_factor.items():
        level_out: dict[str, Any] = {}
        for level in levels:
            if level == base_level_by_factor[factor]:
                level_out[level] = {"delta_pp": 0.0, "p_raw": 1.0, "p_holm": 1.0}
            else:
                crow = contrast_by_key[(factor, level)]
                level_out[level] = {
                    "delta_pp": float(crow["delta_pp"]),
                    "p_raw": float(crow["p_raw"]),
                    "p_holm": float(crow["p_holm"]),
                }
        per_factor[factor] = {"range_pp": float(range_by_factor[factor]["range_pp"]), "levels": level_out}

    # Label-distribution shift (full analytics; metrics keeps the schema subset).
    label_shift_full = m.label_shift(gold, preds_by_config[base_id], preds_by_config, config_order)

    # Headline McNemar: best vs worst config of the full grid (A=best, B=worst).
    all56 = grid_summaries["all56"]
    best_id = all56["best"]["config_id"]
    worst_id = all56["worst"]["config_id"]
    best_pred = preds_by_config[best_id]
    worst_pred = preds_by_config[worst_id]
    best_corr = [1 if (p is not None and p == g) else 0 for g, p in zip(gold, best_pred, strict=True)]
    worst_corr = [1 if (p is not None and p == g) else 0 for g, p in zip(gold, worst_pred, strict=True)]
    mcn_b = sum(1 for bc, wc in zip(best_corr, worst_corr, strict=True) if bc == 0 and wc == 1)
    mcn_c = sum(1 for bc, wc in zip(best_corr, worst_corr, strict=True) if bc == 1 and wc == 0)
    mcnemar_bw = {"b": int(mcn_b), "c": int(mcn_c), "p": float(st.exact_mcnemar(mcn_b, mcn_c))}

    # Random-40 additive residuals (descriptive).
    deltas_by_fl: dict[str, dict[str, float]] = {}
    for crow in contrasts:
        deltas_by_fl.setdefault(crow["factor"], {})[crow["level"]] = float(crow["delta_pp"])
    acc_by_random = {cid: float(pc_by_id[cid]["accuracy"]) for cid in random_ids}
    random_cfgs = {cid: grid["config_by_id"][cid] for cid in random_ids}
    base_acc = float(pc_by_id[base_id]["accuracy"])
    residuals = m.random_grid_residuals(base_acc, acc_by_random, deltas_by_fl, random_cfgs)
    ordered_res = sorted(residuals, key=lambda r: (-abs(float(r["residual_pp"])), str(r["config_id"])))
    rank_by_id = {row["config_id"]: rank for rank, row in enumerate(ordered_res, start=1)}
    residual_rows = [dict(row, ranking=rank_by_id[row["config_id"]]) for row in residuals]
    random_summary = m.residual_summary(residuals)
    r40 = grid_summaries["random40"]

    return {
        "slot": slot,
        "kind": kind,
        "run_id": run.run_id,
        "model_id": run.model_id,
        "model_revision": run.model_revision,
        "n": n,
        "n_configs": len(config_order),
        "base_config": base_id,
        "base_accuracy": base_acc,
        "config_order": config_order,
        "grid_summaries": grid_summaries,
        "accuracy_spread_pp": all56["spread_pp"],
        "spread_ci95": all56["spread_ci95"],
        "best": all56["best"],
        "worst": all56["worst"],
        "mean_accuracy": all56["mean_accuracy"],
        "weighted_f1_spread_pp": float((all56["weighted_f1_max"] - all56["weighted_f1_min"]) * 100.0),
        "weighted_f1_min": all56["weighted_f1_min"],
        "weighted_f1_max": all56["weighted_f1_max"],
        "per_config": per_config,
        "ofat": {
            "contrasts": contrasts,
            "ranges": ranges,
            "levels_by_factor": levels_by_factor,
            "base_level_by_factor": base_level_by_factor,
        },
        "per_factor": per_factor,
        "label_shift": label_shift_full,
        "mcnemar_best_worst": mcnemar_bw,
        "random_grid": {
            "n_configs": len(random_ids),
            "rows": residual_rows,
            "summary": random_summary,
            "spread_pp": float(r40["spread_pp"]),
            "top": {"config_id": r40["best"]["config_id"], "accuracy": r40["best"]["accuracy"]},
            "bottom": {"config_id": r40["worst"]["config_id"], "accuracy": r40["worst"]["accuracy"]},
        },
        "_base_pred": list(preds_by_config[base_id]),
    }


def compute_analytics(inputs: ReportInputs, config_dir: Path | None = None) -> dict[str, Any]:
    """Compute every analytics structure used by tables, figures and metrics."""
    cdir = Path(config_dir) if config_dir else ROOT / "configs"
    base_cfg = load_base_config(cdir / "base.yaml")
    grid = load_grids(cdir)
    parta_runs = [r for r in inputs.runs if r.kind in ("part_a_llm", "part_a_anchor")]
    partb_runs = [r for r in inputs.runs if r.kind == "part_b"]
    if not parta_runs:
        raise ValueError("no Part A runs found")
    if not partb_runs:
        raise ValueError("no Part B extracted runs found (run_id must contain '_partb_')")

    # Example set and gold labels from every Part A run (must agree).
    gold_map: dict[str, int] | None = None
    for run in parta_runs:
        seen: dict[str, int] = {}
        for row in run.rows:
            eid = str(row.get("example_id"))
            g = _gold_value(row)
            if eid in seen and seen[eid] != g:
                raise ValueError(f"{run.run_id}: inconsistent gold_label for {eid!r}")
            seen[eid] = g
        if gold_map is None:
            gold_map = seen
        elif seen != gold_map:
            raise ValueError(f"{run.run_id}: example set or gold labels differ from other runs")
    assert gold_map is not None
    example_ids = sorted(gold_map)
    n = len(example_ids)
    gold = [gold_map[eid] for eid in example_ids]
    ids = st.bootstrap_indices(n, st.BOOTSTRAP_RESAMPLES, st.BOOTSTRAP_SEED)

    model_order: list[str] = [s for s in LOCAL_SLOTS if any(r.slot == s for r in parta_runs)]
    model_order += sorted(
        r.slot for r in parta_runs if r.slot not in model_order and r.slot != ANCHOR_SLOT
    )
    if ANCHOR_SLOT in {r.slot for r in parta_runs}:
        model_order.append(ANCHOR_SLOT)
    if ANCHOR_SLOT not in model_order:
        raise ValueError(f"anchor run (slot {ANCHOR_SLOT}) is required for the report")

    models: dict[str, Any] = {}
    for slot in model_order:
        run = next(r for r in parta_runs if r.slot == slot)
        models[slot] = _model_analytics(
            run,
            slot=slot,
            kind=run.kind,
            example_ids=example_ids,
            gold=gold,
            grid=grid,
            base_cfg=base_cfg,
            indices=ids,
        )

    # ---- Part B ----
    tau_primary = float(base_cfg["part_b"]["alignment_tau_primary"])
    alignment_rows = sorted(inputs.alignment_rows, key=lambda r: str(r["example_id"]))
    if len(alignment_rows) != n:
        raise ValueError(f"alignment table has {len(alignment_rows)} rows; expected n={n}")
    if [str(r["example_id"]) for r in alignment_rows] != example_ids:
        raise ValueError("alignment example_ids do not match the Part A example set")
    for row in alignment_rows:
        if row["tau"] is not None and abs(float(row["tau"]) - tau_primary) > 1e-9:
            raise ValueError(f"alignment row tau {row['tau']!r} != primary tau {tau_primary}")
    aligned_flags = [bool(row["aligned"]) for row in alignment_rows]
    recovery = m.recovery_rate(aligned_flags)
    cers = [float(row["cer"]) for row in alignment_rows if row["aligned"] and row["cer"] is not None]
    if not cers:
        raise ValueError("no aligned Part B pairs: CER and decomposition are undefined")
    cer_stats = m.cer_summary(cers)
    missing_reasons: dict[str, int] = {}
    for row in alignment_rows:
        if not row["aligned"]:
            reason = str(row["reason"] or "unspecified")
            missing_reasons[reason] = missing_reasons.get(reason, 0) + 1

    partb_order = [s for s in LOCAL_SLOTS if any(r.slot == s for r in partb_runs)]
    partb_order += sorted(r.slot for r in partb_runs if r.slot not in partb_order and r.slot != ANCHOR_SLOT)
    if ANCHOR_SLOT in {r.slot for r in partb_runs}:
        partb_order.append(ANCHOR_SLOT)
    classifiers: dict[str, Any] = {}
    for slot in partb_order:
        if slot not in models:
            raise ValueError(f"Part B classifier {slot} has no Part A clean predictions")
        clean_vec = list(models[slot]["_base_pred"])
        run = next(r for r in partb_runs if r.slot == slot)
        extracted_map: dict[str, int | None] = {}
        for row in run.rows:
            if str(row.get("slot")) != slot:
                raise ValueError(f"{run.run_id}: prediction slot mismatch")
            extracted_map[str(row.get("example_id"))] = _pred_value(row)
        ext_vec = [extracted_map.get(eid) if aligned_flags[i] else None for i, eid in enumerate(example_ids)]
        decomp = m.decomposition(gold, clean_vec, ext_vec, aligned_flags, ids)
        if not decomp["identity_ok"]:
            raise RuntimeError(f"Part B decomposition identity failed for {slot}")
        decomp["slot"] = slot
        decomp["run_id"] = run.run_id
        decomp["extracted_rows"] = len(run.rows)
        classifiers[slot] = decomp

    audit = dict(inputs.audit)
    thresholds = dict(inputs.thresholds)
    part_b = {
        "n": n,
        "tau": tau_primary,
        "aligned": int(recovery["aligned"]),
        "missing": int(recovery["missing"]),
        "recovery": float(recovery["recovery"]),
        "recovery_ci95": [float(x) for x in recovery["ci95"]],
        "cer": {
            "n": int(cer_stats["n"]),
            "mean": float(cer_stats["mean"]),
            "median": float(cer_stats["median"]),
            "p90": float(cer_stats["p90"]),
        },
        "audit": audit,
        "thresholds": thresholds,
        "classifiers": classifiers,
        "classifier_order": partb_order,
        "missing_reasons": dict(sorted(missing_reasons.items())),
        "alignment_aligned": sum(1 for x in aligned_flags if x),
    }

    # ---- Cost and provenance ----
    runs_used = [models[s].get("run_id") for s in model_order]
    run_lookup = {r.run_id: r for r in inputs.runs}
    run_rows: list[dict[str, Any]] = []
    realized_calls = 0
    api_spend = 0.0
    all_dirty_false = True
    for rid in runs_used:
        run = run_lookup[rid]
        man = run.manifest
        counts = man.get("counts") or {}
        new_calls = int(counts.get("new_calls", 0))
        realized_calls += new_calls
        spend = man.get("spend_usd") or {}
        api_spend += float(spend.get("actual", 0.0) or 0.0)
        all_dirty_false = all_dirty_false and (man.get("git_dirty") is False)
        run_rows.append(
            {
                "run_id": rid,
                "slot": run.slot,
                "scope": run.kind,
                "n_examples": int(man["dataset"]["n"]),
                "planned": int(counts.get("planned", 0)),
                "attempted": int(counts.get("attempted", 0)),
                "new_calls": new_calls,
                "cache_hits": int(counts.get("cache_hits", 0)),
                "unparsed": int(counts.get("unparsed", 0)),
                "status": str(man.get("status", "")),
                "git_dirty": bool(man.get("git_dirty", True)),
                "spend_usd_actual": float(spend.get("actual", 0.0) or 0.0),
            }
        )
    # Part B classifiers' runs (ordered by classifier order).
    partb_run_ids: list[str] = []
    for slot in partb_order:
        rid = classifiers[slot]["run_id"]
        if rid in partb_run_ids:
            continue
        partb_run_ids.append(rid)
        run = run_lookup[rid]
        man = run.manifest
        counts = man.get("counts") or {}
        new_calls = int(counts.get("new_calls", 0))
        realized_calls += new_calls
        spend = man.get("spend_usd") or {}
        api_spend += float(spend.get("actual", 0.0) or 0.0)
        all_dirty_false = all_dirty_false and (man.get("git_dirty") is False)
        run_rows.append(
            {
                "run_id": rid,
                "slot": run.slot,
                "scope": run.kind,
                "n_examples": int(man["dataset"]["n"]),
                "planned": int(counts.get("planned", 0)),
                "attempted": int(counts.get("attempted", 0)),
                "new_calls": new_calls,
                "cache_hits": int(counts.get("cache_hits", 0)),
                "unparsed": int(counts.get("unparsed", 0)),
                "status": str(man.get("status", "")),
                "git_dirty": bool(man.get("git_dirty", True)),
                "spend_usd_actual": float(spend.get("actual", 0.0) or 0.0),
            }
        )
    manifests = [f"{rid}.json" for rid in runs_used + partb_run_ids]
    cap_usd = float((base_cfg.get("budget") or {}).get("cap_usd", 0.0))
    cost = {
        "planned_calls": PLANNED_CALLS,
        "realized_calls": int(realized_calls),
        "gpu_hours": float(inputs.gpu_hours),
        "api_spend_usd": round(float(api_spend), 10),
        "api_cap_usd": float(cap_usd),
        "runs": run_rows,
    }
    proven = {"manifests": manifests, "all_dirty_false": bool(all_dirty_false)}

    # Drop the private helper vectors from the public analytics payload.
    for slot in model_order:
        models[slot].pop("_base_pred", None)

    return {
        "dataset": {
            "repo": str(base_cfg["dataset"]["repo"]),
            "revision": str(base_cfg["dataset"]["revision"]),
            "split": str(base_cfg["dataset"]["split"]),
            "seed": int(base_cfg["dataset"]["primary_seed"]),
            "n": n,
            "example_ids": example_ids,
            "gold": gold,
            "label_counts": {m.LABEL_NAMES[k]: int(sum(1 for g in gold if g == k)) for k in m.LABELS},
        },
        "seeds": {
            "grid": int(base_cfg["grid"]["seeds"]["grid"]),
            "bootstrap": int(base_cfg["grid"]["seeds"]["bootstrap"]),
            "audit": int(base_cfg["grid"]["seeds"]["audit"]),
        },
        "model_order": model_order,
        "models": models,
        "part_b": part_b,
        "cost": cost,
        "provenance": proven,
    }


def compute_metrics(analytics: dict[str, Any], *, git_commit: str, generated_utc: str) -> dict[str, Any]:
    """Assemble the ``metrics.json`` schema 1.0 document (DESIGN §7)."""
    models_out: dict[str, Any] = {}
    for slot in analytics["model_order"]:
        mm = analytics["models"][slot]
        all56 = mm["grid_summaries"]["all56"]
        models_out[slot] = {
            "n": int(mm["n"]),
            "n_configs": int(mm["n_configs"]),
            "base_config": str(mm["base_config"]),
            "accuracy_spread_pp": float(mm["accuracy_spread_pp"]),
            "spread_ci95": [float(x) for x in mm["spread_ci95"]],
            "best": {"config_id": all56["best"]["config_id"], "accuracy": float(all56["best"]["accuracy"])},
            "worst": {"config_id": all56["worst"]["config_id"], "accuracy": float(all56["worst"]["accuracy"])},
            "mean_accuracy": float(mm["mean_accuracy"]),
            "weighted_f1_spread_pp": float(mm["weighted_f1_spread_pp"]),
            "per_config": [
                {
                    "config_id": pc["config_id"],
                    "accuracy": float(pc["accuracy"]),
                    "correct": int(pc["correct"]),
                    "unparsed": int(pc["unparsed"]),
                    "weighted_f1": float(pc["weighted_f1"]),
                }
                for pc in mm["per_config"]
            ],
            "per_factor": mm["per_factor"],
            "label_shift": {
                "per_config": [
                    {
                        "config_id": row["config_id"],
                        "shares": row["shares"],
                        "delta_pp": row["delta_pp"],
                        "tvd_pp": float(row["tvd_pp"]),
                        "flip_rate_pct": float(row["flip_rate_pct"]),
                    }
                    for row in mm["label_shift"]["per_config"]
                ],
                "max_tvd_pp": float(mm["label_shift"]["max_tvd_pp"]),
            },
            "mcnemar_best_worst": {
                "b": int(mm["mcnemar_best_worst"]["b"]),
                "c": int(mm["mcnemar_best_worst"]["c"]),
                "p": float(mm["mcnemar_best_worst"]["p"]),
            },
            "model_id": str(mm.get("model_id") or ""),
            "base_accuracy": float(mm["base_accuracy"]),
            "spread_ofat_pp": float(mm["grid_summaries"]["ofat"]["spread_pp"]),
            "spread_random40_pp": float(mm["grid_summaries"]["random40"]["spread_pp"]),
            "weighted_f1_min": float(mm["weighted_f1_min"]),
            "weighted_f1_max": float(mm["weighted_f1_max"]),
        }
    pb = analytics["part_b"]
    classifiers_out: dict[str, Any] = {}
    for slot in pb["classifier_order"]:
        c = pb["classifiers"][slot]
        classifiers_out[slot] = {
            "e_clean": float(c["e_clean"]),
            "e2e": float(c["e2e"]),
            "delta_pp": float(c["delta_pp"]),
            "delta_ci95": [float(x) for x in c["delta_ci95"]],
            "missing": int(c["missing"]),
            "missing_clean_right": int(c["missing_clean_right"]),
            "flips": {
                "clean_right_to_extracted_wrong": int(c["flips"]["clean_right_to_extracted_wrong"]),
                "clean_wrong_to_extracted_right": int(c["flips"]["clean_wrong_to_extracted_right"]),
            },
            "aligned_only_delta_pp": float(c["aligned_only"]["delta_pp"]),
            "identity_ok": bool(c["identity_ok"]),
        }
    ds = analytics["dataset"]
    metrics: dict[str, Any] = {
        "schema_version": "1.0",
        "generated_utc": str(generated_utc),
        "git_commit": str(git_commit),
        "dataset": {
            "repo": ds["repo"],
            "revision": ds["revision"],
            "split": ds["split"],
            "seed": int(ds["seed"]),
            "n": int(ds["n"]),
            "label_counts": {k: int(v) for k, v in ds["label_counts"].items()},
        },
        "seeds": {k: int(v) for k, v in analytics["seeds"].items()},
        "headline": PLACEHOLDER_HEADLINE,
        "part_a": {"models": models_out},
        "part_b": {
            "n": int(pb["n"]),
            "tau": float(pb["tau"]),
            "recovery": float(pb["recovery"]),
            "recovery_ci95": [float(x) for x in pb["recovery_ci95"]],
            "cer": {
                "mean": float(pb["cer"]["mean"]),
                "median": float(pb["cer"]["median"]),
                "p90": float(pb["cer"]["p90"]),
            },
            "audit": {
                "n": int(pb["audit"]["n"]),
                "confirmed": int(pb["audit"]["confirmed"]),
                "precision": float(pb["audit"]["precision"]),
                "ci95": [float(x) for x in pb["audit"]["ci95"]],
            },
            "thresholds": pb["thresholds"],
            "classifiers": classifiers_out,
        },
        "cost": {
            "planned_calls": PLANNED_CALLS,
            "realized_calls": int(analytics["cost"]["realized_calls"]),
            "gpu_hours": float(analytics["cost"]["gpu_hours"]),
            "api_spend_usd": float(analytics["cost"]["api_spend_usd"]),
            "api_cap_usd": float(analytics["cost"]["api_cap_usd"]),
        },
        "provenance": {
            "manifests": list(analytics["provenance"]["manifests"]),
            "all_dirty_false": bool(analytics["provenance"]["all_dirty_false"]),
        },
    }
    metrics["headline"] = headline_line(metrics)
    return metrics


def _model_label(slot: str, info: dict[str, Any]) -> str:
    model_id = str(info.get("model_id") or "")
    return f"{model_id} ({slot})" if model_id else slot


def headline_line(metrics: dict[str, Any]) -> str:
    """README-style headline built only from ``metrics.json`` values (artifact 11 §8)."""
    models = metrics["part_a"]["models"]
    if not models:
        raise ValueError("metrics has no Part A models")
    primary = "L1" if "L1" in models else next((s for s in models if s != ANCHOR_SLOT), next(iter(models)))
    info = models[primary]
    anchor_slot = ANCHOR_SLOT if ANCHOR_SLOT in models else None
    if anchor_slot is None:
        raise ValueError("metrics has no anchor model (slot A0)")
    anchor_info = models[anchor_slot]
    anchor_id = str(anchor_info.get("model_id") or "")
    if anchor_id == FOMC_ROBERTA_ID:
        anchor_label = "FOMC-RoBERTa"
    elif anchor_id:
        anchor_label = f"the fallback anchor {anchor_slot} ({anchor_id}, not FOMC-RoBERTa)"
    else:
        anchor_label = f"the fallback anchor {anchor_slot} (unknown model, not FOMC-RoBERTa)"
    classifiers = metrics["part_b"]["classifiers"]
    if not classifiers:
        raise ValueError("metrics has no Part B classifiers")
    delta_slot = primary if primary in classifiers else next(iter(classifiers))
    delta_pp = float(classifiers[delta_slot]["delta_pp"])
    best = info["best"]
    worst = info["worst"]
    return (
        f"Across {int(info['n_configs'])} cosmetic prompt-format configurations on "
        f"{int(metrics['dataset']['n'])} FOMC sentences, accuracy spans "
        f"**{float(info['accuracy_spread_pp']):.1f} points** for {_model_label(primary, info)} "
        f"(worst `{worst['config_id']}` {float(worst['accuracy']) * 100:.1f}% → "
        f"best `{best['config_id']}` {float(best['accuracy']) * 100:.1f}%), "
        f"while {anchor_label} spans **{float(anchor_info['accuracy_spread_pp']):.1f}**; "
        f"rebuilding the benchmark sentences from raw Fed documents adds "
        f"**{delta_pp:.1f} points** of end-to-end error (extraction + missing)."
    )


def validate_metrics_structure(metrics: dict[str, Any]) -> list[str]:
    """Schema checks for metrics.json that work for any n (fixture or real)."""
    problems: list[str] = []
    for key in (
        "schema_version",
        "generated_utc",
        "git_commit",
        "dataset",
        "seeds",
        "headline",
        "part_a",
        "part_b",
        "cost",
        "provenance",
    ):
        if key not in metrics:
            problems.append(f"missing top-level key {key!r}")
    if metrics.get("schema_version") != "1.0":
        problems.append("schema_version must be '1.0'")
    ds = metrics.get("dataset") if isinstance(metrics.get("dataset"), dict) else {}
    for key in ("repo", "revision", "split", "seed", "n", "label_counts"):
        if key not in ds:
            problems.append(f"dataset missing key {key!r}")
    seeds = metrics.get("seeds") if isinstance(metrics.get("seeds"), dict) else {}
    for key in ("grid", "bootstrap", "audit"):
        if key not in seeds:
            problems.append(f"seeds missing key {key!r}")
    headline = metrics.get("headline")
    if not isinstance(headline, str) or not headline.strip() or headline.startswith("Headline pending real runs"):
        problems.append("headline must be a generated non-placeholder string")
    parts = metrics.get("part_a") if isinstance(metrics.get("part_a"), dict) else {}
    models = parts.get("models") if isinstance(parts.get("models"), dict) else {}
    if not models:
        problems.append("part_a.models is empty")
    for slot, info in models.items():
        if not isinstance(info, dict):
            problems.append(f"part_a.models.{slot} must be an object")
            continue
        for key in (
            "n",
            "n_configs",
            "base_config",
            "accuracy_spread_pp",
            "spread_ci95",
            "best",
            "worst",
            "mean_accuracy",
            "weighted_f1_spread_pp",
            "per_config",
            "per_factor",
            "label_shift",
            "mcnemar_best_worst",
        ):
            if key not in info:
                problems.append(f"part_a.models.{slot} missing key {key!r}")
    pb = metrics.get("part_b") if isinstance(metrics.get("part_b"), dict) else {}
    for key in ("n", "tau", "recovery", "recovery_ci95", "cer", "audit", "thresholds", "classifiers"):
        if key not in pb:
            problems.append(f"part_b missing key {key!r}")
    cls = pb.get("classifiers") if isinstance(pb.get("classifiers"), dict) else {}
    if not cls:
        problems.append("part_b.classifiers is empty")
    for slot, info in cls.items():
        if not isinstance(info, dict):
            problems.append(f"part_b.classifiers.{slot} must be an object")
            continue
        for key in (
            "e_clean",
            "e2e",
            "delta_pp",
            "delta_ci95",
            "missing",
            "missing_clean_right",
            "flips",
            "aligned_only_delta_pp",
            "identity_ok",
        ):
            if key not in info:
                problems.append(f"part_b.classifiers.{slot} missing key {key!r}")
        if info.get("identity_ok") is not True:
            problems.append(f"part_b.classifiers.{slot}.identity_ok is not true")
    cost = metrics.get("cost") if isinstance(metrics.get("cost"), dict) else {}
    if cost.get("planned_calls") != PLANNED_CALLS:
        problems.append(f"cost.planned_calls must be {PLANNED_CALLS}")
    if cost.get("api_cap_usd") != 0.0:
        problems.append("cost.api_cap_usd must be 0.0")
    prov = metrics.get("provenance") if isinstance(metrics.get("provenance"), dict) else {}
    if not isinstance(prov.get("manifests"), list) or not prov.get("manifests"):
        problems.append("provenance.manifests must be a non-empty list")
    if prov.get("all_dirty_false") is not True:
        problems.append("provenance.all_dirty_false must be true")
    return problems


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    def esc(cell: Any) -> str:
        return str(cell).replace("|", "\\|").replace("\n", " ")

    lines = ["| " + " | ".join(esc(h) for h in headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        padded = list(row) + [""] * (len(headers) - len(row))
        lines.append("| " + " | ".join(esc(c) for c in padded[: len(headers)]) + " |")
    return "\n".join(lines)


TABLE_HEADINGS: tuple[tuple[str, str, str], ...] = (
    (
        "t1_spread",
        "T1 — Accuracy spread per model and grid",
        "Best/worst configs, spread in pp with paired-bootstrap 95% CI, mean accuracy and weighted F1 range.",
    ),
    (
        "t1_per_config",
        "T1 — Per-config accuracy",
        "Accuracy, unparsed count, weighted F1 and per-class precision/recall/F1/support for every config.",
    ),
    (
        "t2_ofat",
        "T2 — OFAT contrasts vs base",
        "Delta vs base (pp), discordant counts, exact McNemar p and Holm-adjusted p within the 15 contrasts.",
    ),
    ("t2_factor_range", "T2 — OFAT factor ranges", "Range across levels per factor (pp), ranked per model."),
    (
        "t3_label_shift",
        "T3 — Label-distribution shift",
        "Predicted label shares, change vs base (pp), total variation distance (pp) and flip rate per config.",
    ),
    (
        "t4_random_grid",
        "T4 — Random-40 grid summary",
        "Spread, top and bottom configs on the 40 seeded random configs.",
    ),
    (
        "t4_residuals",
        "T4 — Random-grid additive residuals",
        "Additive prediction from OFAT deltas and the residual per random config (exploratory).",
    ),
    (
        "t5_mcnemar",
        "T5 — Headline McNemar (best vs worst)",
        "Exact two-sided McNemar test per model for the best-vs-worst config pair.",
    ),
    (
        "t6_decomposition",
        "T6 — Part B error decomposition",
        "Per classifier: clean error, end-to-end error, delta with paired-bootstrap CI, missing counts, "
        "both flip directions and CER.",
    ),
    ("t6b_threshold_sweep", "T6b — Threshold sweep", "Alignment recovery and decomposition at tau = 0.80, 0.90, 0.95."),
    ("t7_audit", "T7 — Manual alignment audit", "Confirmed pairs out of the audit sample with Wilson 95% CI."),
    (
        "t8_cost",
        "T8 — Cost and compute",
        "Planned and realized calls per run, cache hits, GPU hours and API spend (zero-budget: cap $0.00).",
    ),
)


def render_report_md(
    metrics: dict[str, Any],
    analytics: dict[str, Any],
    rendered_tables: dict[str, tuple[list[str], list[list[str]]]],
) -> str:
    """Render ``REPORT.md`` from metrics, analytics and rendered tables (deterministic)."""
    ds = metrics["dataset"]
    cost = metrics["cost"]
    prov = metrics["provenance"]
    seeds = metrics["seeds"]
    pb = analytics["part_b"]
    lines: list[str] = [metrics["headline"], "", "# finprompt — Report", ""]
    lines.append(
        f"- **Dataset:** `{ds['repo']}` revision `{ds['revision']}`, split `{ds['split']}`, "
        f"seed {ds['seed']}, **n = {ds['n']}**. Label counts: {ds['label_counts']}."
    )
    lines.append(
        f"- **Seeds:** grid {seeds['grid']}, bootstrap {seeds['bootstrap']}, audit {seeds['audit']}."
    )
    lines.append(f"- **Git commit:** `{metrics['git_commit']}`.")
    lines.append(
        f"- **Compute:** {cost['planned_calls']} planned new calls; {cost['realized_calls']} realized calls; "
        f"GPU hours {cost['gpu_hours']}; API spend ${cost['api_spend_usd']:.2f} "
        f"(hard cap ${cost['api_cap_usd']:.2f})."
    )
    lines.append(
        "- **Scope:** zero-budget release. The API arm (A1/A2) is not run; compute uses free-tier GPUs only. "
        "Unparsed outputs count as incorrect; missing alignment counts as an error in primary Part B."
    )
    lines.append("")
    lines.append("## Part A — Prompt-format robustness")
    lines.append("")
    primary_models = metrics["part_a"]["models"]
    primary_info = primary_models.get("L1") or next(iter(primary_models.values()))
    lines.append(
        f"Per-model accuracy spread across {primary_info['n_configs']} configurations "
        "(16 OFAT + 40 seeded random); the anchor expands one bare-sentence vector after "
        "an invariance check. Every table reports n; models are never pooled."
    )
    lines.append("")
    lines.append("## Part B — Extraction error attribution")
    lines.append("")
    lines.append(
        f"Primary tau = {metrics['part_b']['tau']:.2f}; recovery {metrics['part_b']['recovery'] * 100:.1f}% "
        f"({pb['aligned']} aligned, {pb['missing']} missing of n = {pb['n']}); CER mean {pb['cer']['mean']:.3f}. "
        "Clean error uses Part A base-config predictions (bare input for the anchor); extracted error calls the same "
        "classifiers on the aligned extracted units. Exact identity: "
        "E2E − E_clean = (missing_clean_right + net_flips) / n."
    )
    lines.append("")
    lines.append("## Tables")
    lines.append("")
    for name, heading, blurb in TABLE_HEADINGS:
        if name not in rendered_tables:
            continue
        headers, rows = rendered_tables[name]
        lines.append(f"### {heading}")
        lines.append("")
        lines.append(blurb)
        lines.append("")
        lines.append(_md_table(headers, rows))
        lines.append("")
    lines.append("## Cost, compute and provenance")
    lines.append("")
    lines.append(
        f"- Planned new calls: {cost['planned_calls']} (local 84,816 + anchor 992). "
        f"Realized calls: {cost['realized_calls']}."
    )
    lines.append(f"- GPU hours: {cost['gpu_hours']} (free-tier GPU only; no rental).")
    lines.append(
        f"- API spend: ${cost['api_spend_usd']:.2f}; hard cap ${cost['api_cap_usd']:.2f}; API arm not run."
    )
    manifest_text = ", ".join(f"`{m}`" for m in prov["manifests"])
    lines.append(
        f"- Manifests ({len(prov['manifests'])}, all git_dirty=false: {prov['all_dirty_false']}): {manifest_text}"
    )
    lines.append("")
    lines.append("## Deviations and limitations")
    lines.append("")
    lines.append("- The API arm (slots A1, A2) is excluded from this zero-budget release.")
    lines.append(
        "- See `docs/LIMITATIONS.md` for threats to validity; tables and figures are "
        "rebuilt only by `scripts/build_report.py`."
    )
    lines.append("")
    return "\n".join(lines)


def build_report(
    inputs: ReportInputs,
    out_dir: Path,
    *,
    git_commit: str,
    generated_utc: str,
    config_dir: Path | None = None,
) -> dict[str, Any]:
    """Compute everything and write metrics.json, REPORT.md, tables, figures and manifests."""
    from report import figures as fig_mod
    from report import tables as tab_mod

    analytics = compute_analytics(inputs, config_dir=config_dir)
    metrics_doc = compute_metrics(analytics, git_commit=git_commit, generated_utc=generated_utc)
    problems = validate_metrics_structure(metrics_doc)
    if problems:
        raise ValueError("metrics schema problems: " + "; ".join(problems))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rendered = tab_mod.render_tables(analytics, metrics_doc)
    tab_mod.write_tables(rendered, out / "tables")
    fig_mod.build_figures(analytics, metrics_doc, out / "figures")
    manifest_dir = out / "run_manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    run_lookup = {r.run_id: r for r in inputs.runs}
    for name in metrics_doc["provenance"]["manifests"]:
        rid = name[: -len(".json")]
        if rid not in run_lookup:
            raise ValueError(f"provenance manifest {name} has no matching loaded run")
        text = json.dumps(run_lookup[rid].manifest, indent=2, ensure_ascii=False) + "\n"
        (manifest_dir / name).write_text(text, encoding="utf-8", newline="\n")
    report_md = render_report_md(metrics_doc, analytics, rendered)
    (out / "REPORT.md").write_text(report_md, encoding="utf-8", newline="\n")
    (out / "metrics.json").write_text(
        json.dumps(metrics_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    return metrics_doc

