#!/usr/bin/env python3
"""Part B runner CLI: align clean sentences to parsed Fed units, score audits, run paired evaluation.

Examples (from the repo root; real outputs stay under gitignored runs/):
    python scripts/run_part_b.py align
    python scripts/run_part_b.py align --parsed-dir cache/parsed --out-dir runs/partb
    python scripts/run_part_b.py audit-score --worksheet runs/audit/audit_worksheet.csv \\
        --alignment runs/partb/alignment.csv --out runs/partb/audit.json
    python scripts/run_part_b.py evaluate --alignment runs/partb/alignment.csv --slots L1,L2,L3,A0

Zero-budget release: only local slots (L1, L2, L3) and the anchor (A0) are run;
API slots are refused. Aggregate numbers only are printed (never sentence text).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from attribute.align import (  # noqa: E402
    AUDIT_SEED,
    align_examples,
    draw_audit_samples,
    load_parsed_units,
    read_alignment_csv,
    score_audit_worksheet,
    summarize_alignment,
    sweep_summary,
    threshold_sweep,
    write_alignment_csv,
    write_audit_worksheet,
)
from attribute.evaluate_pair import (  # noqa: E402
    build_extracted_examples,
    evaluate_pair,
    predictions_to_map,
)
from attribute.fetch_sources import write_atomic  # noqa: E402
from attribute.parse_fed import load_parser_config  # noqa: E402

DEFAULT_SLOTS = "L1,L2,L3,A0"
BASE_CONFIG_ID = "cfg-cef9e7ea"
ALLOWED_ROLES = ("local_llm", "anchor")


# --------------------------------------------------------------------- helpers


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: str | Path) -> str | None:
    p = Path(path)
    if not p.is_file():
        return None
    digest = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: str | Path, payload: Any) -> Path:
    target = Path(path)
    data = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    write_atomic(target, data)
    return target


def _load_yaml(path: Path) -> dict[str, Any]:
    import yaml

    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise SystemExit(f"{path}: expected a YAML mapping")
    return data


def _make_task(data_dir: str | Path) -> Any:
    from tasks.fomc import FomcTask

    return FomcTask(data_dir=str(data_dir))


def _worktree_dirty(repo_dir: str | Path) -> bool:
    try:
        proc = subprocess.run(
            ["git", "status", "--porcelain"], cwd=str(repo_dir), capture_output=True, text=True, timeout=30
        )
    except (OSError, subprocess.SubprocessError):
        return True
    return proc.returncode != 0 or bool(proc.stdout.strip())


def _resolve_demo_pairs(task: Any, configs_dir: Path) -> list[tuple[int, str]]:
    from perturb.demos import load_picks, read_split_csv, resolve_demos

    picks = load_picks(configs_dir / "demos_fomc.json")
    train_rows = read_split_csv(task.split_path("train"))
    return resolve_demos(picks, train_rows)


def _make_render_fn(configs: list[dict[str, Any]], task: Any, configs_dir: Path):
    def render_fn(config: dict[str, Any], sentence: str):
        from perturb.render import render

        shots = str(config.get("shots", "k0"))
        demos = None
        if shots != "k0":
            pairs = _resolve_demo_pairs(task, configs_dir)
            demos = pairs if shots == "k4_A" else list(reversed(pairs))
        return render(config, sentence, demos=demos)

    needed = any(str(cfg.get("shots", "k0")) != "k0" for cfg in configs)
    if needed:
        _resolve_demo_pairs(task, configs_dir)  # fail early if demos cannot be resolved
    return render_fn


def _text_lookup(examples: list[Any], rows: list[Any], units_by_id: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for ex in examples:
        out[ex.example_id] = {"clean_text": ex.text, "extracted_text": None}
    for row in rows:
        if row.aligned and row.unit_id is not None:
            unit = units_by_id.get(row.unit_id)
            if unit is not None:
                entry = out.setdefault(row.example_id, {"clean_text": "", "extracted_text": None})
                entry["extracted_text"] = unit.text
    return out


def find_clean_predictions(
    runs_dir: str | Path,
    slot: str,
    base_config_id: str,
    *,
    is_anchor: bool = False,
) -> Path | None:
    """Find the latest complete clean Part A predictions file for one slot.

    Rule: run directory under ``runs_dir`` with ``manifest.json`` +
    ``predictions.jsonl``; ``status == "complete"``; ``git_dirty is False``;
    model entry with ``slot``; config-set grid name ``bare`` for the anchor or
    ``all56`` / ``ofat`` for LLM slots; run_id contains neither ``_partb_`` nor
    ``_pilot_``. Latest ``finished_utc`` wins (tie-break: run_id).
    """
    base = Path(runs_dir)
    if not base.is_dir():
        return None
    accepted_grids = {"bare"} if is_anchor else {"all56", "ofat"}
    best: tuple[tuple[str, str], Path] | None = None
    for run_dir in sorted(base.iterdir()):
        if not run_dir.is_dir():
            continue
        manifest_path = run_dir / "manifest.json"
        pred_path = run_dir / "predictions.jsonl"
        if not (manifest_path.is_file() and pred_path.is_file()):
            continue
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(manifest, dict):
            continue
        run_id = str(manifest.get("run_id") or run_dir.name)
        if "_partb_" in run_id or "_pilot_" in run_id:
            continue
        if manifest.get("status") != "complete" or manifest.get("git_dirty") is not False:
            continue
        models = manifest.get("models") or []
        if not any(isinstance(m, dict) and m.get("slot") == slot for m in models):
            continue
        cs_name = str((manifest.get("config_set") or {}).get("name") or "")
        grid = cs_name.split("_", 1)[1] if "_" in cs_name else cs_name
        if grid not in accepted_grids:
            continue
        key = (str(manifest.get("finished_utc") or ""), run_id)
        if best is None or key > best[0]:
            best = (key, pred_path)
    return best[1] if best is not None else None


def _parse_clean_overrides(values: list[str] | None) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for item in values or []:
        if "=" not in item:
            raise ValueError(f"--clean-predictions expects SLOT=PATH; got {item!r}")
        slot, path = item.split("=", 1)
        slot = slot.strip()
        if not slot or not path.strip():
            raise ValueError(f"--clean-predictions expects SLOT=PATH; got {item!r}")
        out[slot] = Path(path.strip())
    return out


def _extracted_examples_for(
    examples: list[Any],
    rows: list[Any],
    texts_csv: dict[str, dict[str, Any]],
    parsed_dir: Path,
    master_dir: Path | None,
) -> list[Any]:
    aligned_ids = [r.example_id for r in rows if r.aligned]
    text_map: dict[str, str] = {}
    for example_id in aligned_ids:
        entry = texts_csv.get(example_id) or {}
        text = entry.get("extracted_text")
        if isinstance(text, str) and text.strip():
            text_map[example_id] = text
    if len(text_map) == len(aligned_ids):
        return build_extracted_examples(examples, rows, text_by_example=text_map)
    units, _failures = load_parsed_units(parsed_dir, master_dir=master_dir)
    units_by_id = {u.unit_id: u for u in units}
    return build_extracted_examples(examples, rows, units_by_id=units_by_id)


# --------------------------------------------------------------------- commands


def cmd_align(args: argparse.Namespace) -> int:
    from tasks.fomc import DATASET_REVISION

    if args.require_clean and _worktree_dirty(Path(args.repo_dir)):
        print("error: worktree is dirty (git status --porcelain is non-empty); commit before align", file=sys.stderr)
        return 2
    cfg = load_parser_config(args.config)
    task = _make_task(args.data_dir)
    examples = list(task.load_split("test", DATASET_REVISION))
    if not examples:
        print("error: no test examples loaded", file=sys.stderr)
        return 2
    missing_year = [ex.example_id for ex in examples if ex.year is None]
    if missing_year:
        print(
            f"error: {len(missing_year)} test examples have no year; year coverage is required for Part B",
            file=sys.stderr,
        )
        return 2
    master_dir = Path(args.master_dir) if args.master_dir else None
    units, failures = load_parsed_units(args.parsed_dir, master_dir=master_dir)
    if not units:
        print(
            f"error: parsed corpus in {args.parsed_dir} has no units; run scripts/build_corpus.py first",
            file=sys.stderr,
        )
        return 1
    tau_primary = float(args.tau) if args.tau is not None else float(cfg.get("tau_primary", 0.90))
    sweep_taus = [float(t) for t in (cfg.get("tau_sweep") or [tau_primary])]
    if tau_primary not in sweep_taus:
        sweep_taus = [*sweep_taus, tau_primary]

    pool = args.candidate_pool or str(cfg.get("candidate_pool") or "all")
    if pool not in {"same-year", "all"}:
        raise ValueError(f"candidate_pool must be 'same-year' or 'all'; got {pool!r}")
    ignore_year = pool == "all"
    rows = align_examples(examples, units, tau_primary, failures=failures, ignore_year=ignore_year)
    sweep_rows: dict[float, list[Any]] = {}
    if not args.no_sweep:
        sweep_rows = threshold_sweep(
            examples, units, sweep_taus, failures=failures, ignore_year=ignore_year
        )

    units_by_id = {u.unit_id: u for u in units}
    texts = _text_lookup(examples, rows, units_by_id)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    alignment_path = write_alignment_csv(rows, out_dir / "alignment.csv", include_text=True, text_lookup=texts)

    primary_summary = summarize_alignment(rows, tau=tau_primary)
    same_year_diag = None
    if ignore_year:
        same_year_rows = align_examples(
            examples, units, tau_primary, failures=failures, ignore_year=False
        )
        same_year_diag = summarize_alignment(same_year_rows, tau=tau_primary)
    summary = {
        "schema_version": "1.0",
        "generated_utc": utc_now(),
        "parser_ver": cfg.get("parser_ver"),
        "alignment_file": alignment_path.name,
        "n_examples": len(examples),
        "n_units": len(units),
        "tau_primary": tau_primary,
        "candidate_pool": pool,
        "primary": primary_summary,
        "sweep": sweep_summary(sweep_rows),
        "audit_seed": int(args.seed),
        "input_failures": {str(year): counts for year, counts in sorted(failures.items())},
    }
    if same_year_diag is not None:
        summary["same_year_diagnostic"] = same_year_diag
    summary_path = _write_json(out_dir / "summary.json", summary)

    audit_dir = Path(args.audit_dir)
    audit_dir.mkdir(parents=True, exist_ok=True)
    samples = draw_audit_samples(
        rows,
        seed=int(args.seed),
        n_primary=int(args.audit_pairs),
        n_low=int(args.audit_low),
        n_missing=int(args.audit_missing),
        text_by_example=texts,
    )
    worksheet_path = write_audit_worksheet(audit_dir / "audit_worksheet.csv", samples, texts)

    print(
        f"examples={len(examples)} units={len(units)} tau={tau_primary:.2f} "
        f"aligned={primary_summary['aligned']} missing={primary_summary['missing']} "
        f"recovery={primary_summary['recovery']:.4f}"
    )
    cer = primary_summary["cer"]
    print(
        "cer="
        + json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in cer.items()}, sort_keys=True)
        + f" ambiguous_total={primary_summary['ambiguous_total']} "
        + "missing_reasons="
        + json.dumps(primary_summary["missing_reasons"], sort_keys=True)
    )
    if sweep_rows:
        print("sweep=" + json.dumps({k: v["aligned"] for k, v in summary["sweep"].items()}, sort_keys=True))
    print(f"alignment: {alignment_path}")
    print(f"summary: {summary_path}")
    print(f"audit worksheet: {worksheet_path}")
    return 0


def cmd_audit_score(args: argparse.Namespace) -> int:
    alignment_rows = None
    if args.alignment:
        rows_or_tuple = read_alignment_csv(args.alignment)
        alignment_rows = rows_or_tuple if isinstance(rows_or_tuple, list) else rows_or_tuple[0]
    summary = score_audit_worksheet(args.worksheet, alignment_rows=alignment_rows)
    if args.out:
        _write_json(args.out, {"schema_version": "1.0", "generated_utc": utc_now(), **summary})
    print(json.dumps(summary, sort_keys=True))
    return 0


def _compressed_decomp(decomp: Any) -> dict[str, Any]:
    return {
        "e_clean": float(decomp.e_clean),
        "e2e": float(decomp.e2e),
        "delta_pp": float(decomp.delta_pp),
        "delta_ci95": [float(x) for x in decomp.delta_ci95],
        "missing": int(decomp.missing),
        "missing_clean_right": int(decomp.missing_clean_right),
        "identity_ok": bool(decomp.identity_ok),
    }


def _union_aligned_rows(sweep_rows: dict[float, list[Any]]) -> list[dict[str, Any]]:
    chosen: dict[str, str] = {}
    for rows_t in sweep_rows.values():
        for row in rows_t:
            if not row.aligned:
                continue
            eid = str(row.example_id)
            prev = chosen.get(eid)
            if prev is not None and prev != row.unit_id:
                raise ValueError(f"threshold sweep picked different units for {eid!r}")
            chosen[eid] = str(row.unit_id)
    return [
        {"example_id": eid, "status": "aligned", "aligned": True, "unit_id": unit_id}
        for eid, unit_id in chosen.items()
    ]


def _check_primary_alignment(rows: list[Any], recomputed: list[Any], tau: float) -> None:
    if len(rows) != len(recomputed):
        raise ValueError(
            f"alignment CSV has {len(rows)} rows but the parsed corpus gives {len(recomputed)} at tau={tau:.2f}"
        )
    by_id = {str(r.example_id): r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError("alignment CSV has duplicate example_id values")
    for new in recomputed:
        old = by_id.get(str(new.example_id))
        if old is None:
            raise ValueError(f"alignment CSV is missing example {new.example_id!r}")
        same = bool(old.aligned) == bool(new.aligned)
        if same and new.aligned:
            same = (
                old.doc_id == new.doc_id
                and old.unit_id == new.unit_id
                and abs(float(old.similarity) - float(new.similarity)) <= 1e-5
            )
        if not same:
            raise ValueError(
                f"alignment CSV disagrees with the parsed corpus at tau={tau:.2f} for {new.example_id!r}; "
                "rerun scripts/run_part_b.py align"
            )


def _eval_document(
    args: argparse.Namespace,
    *,
    tau: float,
    n: int,
    primary_rows: list[Any],
    results: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    summary_rows = summarize_alignment(primary_rows, tau=tau)
    classifiers_out: dict[str, Any] = {}
    for slot, info in results.items():
        decomp_obj = info["decomposition"]
        dd = decomp_obj.to_dict()
        dd["flips"] = {
            "clean_right_to_extracted_wrong": decomp_obj.flips_right_to_wrong,
            "clean_wrong_to_extracted_right": decomp_obj.flips_wrong_to_right,
        }
        dd.update(
            {
                "slot": slot,
                "model_id": info["model_id"],
                "model_revision": info["model_revision"],
                "run_id": info["run_id"],
                "manifest": info["manifest"],
                "predictions": info["predictions"],
                "clean_predictions": info["clean_predictions"],
                "counts": info["counts"],
                "spend_usd": info["spend_usd"],
            }
        )
        classifiers_out[slot] = dd
    return {
        "schema_version": "1.0",
        "generated_utc": utc_now(),
        "alignment": {
            "path": str(args.alignment),
            "sha256": _sha256_file(args.alignment),
            "n": int(summary_rows["n"]),
            "tau": tau,
            "recovery": float(summary_rows["recovery"]),
            "recovery_ci95": summary_rows["recovery_ci95"],
            "cer": summary_rows["cer"],
        },
        "n": int(n),
        "tau": tau,
        "recovery": float(summary_rows["recovery"]),
        "recovery_ci95": summary_rows["recovery_ci95"],
        "cer": summary_rows["cer"],
        "classifiers": classifiers_out,
    }


def cmd_evaluate(args: argparse.Namespace) -> int:
    import yaml

    from perturb.config import config_id as compute_config_id
    from runners.base import DecodeParams
    from runners.budget import Budget, BudgetExceeded
    from runners.cache import ResponseCache
    from runners.orchestrator import DirtyWorktreeError, run_grid
    from runners.registry import RegistryError, build_adapter, load_models, load_prices, select_slot

    configs_dir = Path(args.configs_dir)
    with open(configs_dir / "base.yaml", "r", encoding="utf-8") as fh:
        base = yaml.safe_load(fh)
    if not isinstance(base, dict):
        raise ValueError(f"{configs_dir / 'base.yaml'}: expected a YAML mapping")
    models = load_models(args.models)
    prices = load_prices(args.prices)
    revision = str(base["dataset"]["revision"])
    base_config_id = str(base.get("base_config_id") or BASE_CONFIG_ID)

    slots = [s.strip() for s in str(args.slots).split(",") if s.strip()]
    if not slots:
        print("error: --slots is empty", file=sys.stderr)
        return 2
    if len(set(slots)) != len(slots):
        print(f"error: duplicate slots in --slots: {slots}", file=sys.stderr)
        return 2
    if args.run_id and len(slots) > 1:
        print("error: --run-id is only valid with a single slot", file=sys.stderr)
        return 2

    entries: dict[str, dict[str, Any]] = {}
    for slot in slots:
        try:
            entry = select_slot(models, slot)
        except RegistryError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        role = entry.get("role")
        if role not in ALLOWED_ROLES:
            print(
                f"error: slot {slot!r} has role {role!r}; Part B runs only local_llm and anchor slots "
                "(the API arm is not run in this release)",
                file=sys.stderr,
            )
            return 2
        entries[slot] = entry

    rows, _texts_csv = read_alignment_csv(args.alignment, with_text=True)
    if not rows:
        print("error: alignment CSV has no rows", file=sys.stderr)
        return 2
    tau = float(rows[0].tau)
    task = _make_task(args.data_dir)
    examples = list(task.load_split("test", revision))
    if not examples:
        print("error: no test examples loaded", file=sys.stderr)
        return 2
    if len(rows) != len(examples):
        print(
            f"error: alignment CSV has {len(rows)} rows but the test split has {len(examples)} examples",
            file=sys.stderr,
        )
        return 2
    n = len(examples)

    parser_cfg = load_parser_config(args.parser_config)
    pool = str(parser_cfg.get("candidate_pool") or "all")
    if pool not in {"same-year", "all"}:
        raise ValueError(f"candidate_pool must be 'same-year' or 'all'; got {pool!r}")
    ignore_year = pool == "all"
    sweep_taus = sorted({float(t) for t in (parser_cfg.get("tau_sweep") or [tau])} | {tau})

    master_dir = Path(args.master_dir) if args.master_dir else None
    units, failures = load_parsed_units(args.parsed_dir, master_dir=master_dir)
    if not units:
        print(
            f"error: parsed corpus in {args.parsed_dir} has no units; run scripts/build_corpus.py first",
            file=sys.stderr,
        )
        return 2
    sweep_rows = threshold_sweep(examples, units, sweep_taus, failures=failures, ignore_year=ignore_year)
    _check_primary_alignment(rows, sweep_rows[tau], tau)
    units_by_id = {u.unit_id: u for u in units}
    extracted_examples = build_extracted_examples(
        examples, _union_aligned_rows(sweep_rows), units_by_id=units_by_id
    )
    if not extracted_examples:
        print("error: no aligned examples to evaluate", file=sys.stderr)
        return 2

    decode_cfg = dict(models.get("decode") or {})
    decode = DecodeParams.from_dict(decode_cfg) if decode_cfg else DecodeParams()
    clean_overrides = _parse_clean_overrides(args.clean_predictions)
    clean_runs_dir = Path(args.clean_runs_dir or args.runs_dir)
    runs_dir = Path(args.runs_dir)
    cache_path = Path(args.cache)
    stamp = args.run_id_prefix or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    cap_usd = float((base.get("budget") or {}).get("cap_usd", 0.0))
    used_argv = list(sys.argv[1:]) if not hasattr(args, "argv") else list(args.argv)
    command = "python scripts/run_part_b.py " + " ".join(used_argv)

    # Preflight: resolve every clean prediction source before any extracted-side inference.
    prepared: dict[str, dict[str, Any]] = {}
    for slot in slots:
        entry = entries[slot]
        role = entry.get("role")
        is_anchor = role == "anchor"
        if is_anchor:
            configs: list[dict[str, Any]] = []
            grid_label = "bare"
            cfg_set = {"name": f"{slot}_bare", "path": None, "sha256": None, "n_configs": 1}

            def render_fn(config: dict[str, Any], sentence: str):  # pragma: no cover - never called
                raise RuntimeError("render_fn must not be called for the anchor classifier")
        else:
            base_cfg = dict(base["base_config"])
            if compute_config_id(base_cfg) != base_config_id:
                raise ValueError(
                    f"base_config in configs/base.yaml has id {compute_config_id(base_cfg)!r}; "
                    f"expected {base_config_id!r}"
                )
            configs = [base_cfg]
            grid_label = "base"
            cfg_set = {
                "name": "partb_base",
                "path": str(configs_dir / "base.yaml"),
                "sha256": _sha256_file(configs_dir / "base.yaml"),
                "n_configs": 1,
            }
            render_fn = _make_render_fn(configs, task, configs_dir)

        clean_path = clean_overrides.get(slot)
        if clean_path is None:
            clean_path = find_clean_predictions(clean_runs_dir, slot, base_config_id, is_anchor=is_anchor)
        if clean_path is None:
            print(
                f"error: no complete clean Part A predictions found for slot {slot!r} under {clean_runs_dir}; "
                "run Part A first or pass --clean-predictions SLOT=PATH",
                file=sys.stderr,
            )
            return 1
        clean_config = "anchor-bare" if is_anchor else base_config_id
        clean_map = predictions_to_map(clean_path, slot=slot, config_id=clean_config, with_gold=True)
        missing_clean = [r.example_id for r in rows if r.example_id not in clean_map]
        if missing_clean:
            print(
                f"error: clean predictions at {clean_path} lack {len(missing_clean)} alignment examples "
                f"(first: {missing_clean[0]})",
                file=sys.stderr,
            )
            return 1
        prepared[slot] = {
            "entry": entry,
            "is_anchor": is_anchor,
            "configs": configs,
            "grid_label": grid_label,
            "cfg_set": cfg_set,
            "render_fn": render_fn,
            "clean_path": clean_path,
            "clean_map": clean_map,
        }

    threshold_meta: dict[float, dict[str, Any]] = {}
    for t in sweep_taus:
        s_t = summarize_alignment(sweep_rows[t], tau=t)
        threshold_meta[t] = {
            "n": int(s_t["n"]),
            "aligned": int(s_t["aligned"]),
            "missing": int(s_t["missing"]),
            "recovery": float(s_t["recovery"]),
            "cer_mean": s_t["cer"]["mean"],
        }
    threshold_slots: dict[float, dict[str, Any]] = {t: {} for t in sweep_taus}
    eval_path = Path(args.eval_out) if args.eval_out else runs_dir / "partb_eval.json"
    thresholds_path = (
        Path(args.thresholds_out)
        if args.thresholds_out
        else Path(args.alignment).parent / "thresholds.json"
    )

    def _thresholds_payload() -> dict[str, Any]:
        return {
            f"{t:.2f}": {**threshold_meta[t], "classifiers": dict(threshold_slots[t])}
            for t in sweep_taus
        }

    results: dict[str, dict[str, Any]] = {}
    for slot in slots:
        prep = prepared[slot]
        entry = prep["entry"]
        is_anchor = prep["is_anchor"]
        configs = prep["configs"]
        grid_label = prep["grid_label"]
        cfg_set = prep["cfg_set"]
        render_fn = prep["render_fn"]
        clean_path = prep["clean_path"]
        clean_map = prep["clean_map"]

        run_id = args.run_id or f"{stamp}_partb_{slot}_{grid_label}"
        cache = ResponseCache(cache_path)
        budget = Budget(cap_usd=cap_usd, prices=prices, db_path=cache_path)
        try:
            adapter = build_adapter(
                entry,
                parse_fn=task.parse_output,
                prices=prices,
                decode_params=decode,
                dtype=None if args.dtype in (None, "auto") else args.dtype,
                tensor_parallel_size=args.tensor_parallel_size,
                gpu_memory_utilization=args.gpu_memory_utilization,
                max_model_len=args.max_model_len,
            )
            result = run_grid(
                task=task,
                adapters=[adapter],
                configs=configs,
                split="test",
                dataset_revision=revision,
                run_id=run_id,
                runs_dir=runs_dir,
                cache=cache,
                budget=budget,
                render_fn=render_fn,
                require_clean=bool(args.require_clean),
                examples=extracted_examples,
                dataset_n=n,
                command=command,
                dataset_repo=str((base.get("dataset") or {}).get("repo", "gtfintechlab/fomc_communication")),
                dataset_seed=int((base.get("dataset") or {}).get("primary_seed", 944601)),
                dataset_sha256=_sha256_file(Path(args.data_dir) / "test.csv"),
                config_set=cfg_set,
                notes=(
                    f"Part B extracted side; alignment={args.alignment}; tau={tau}; "
                    f"sweep={sweep_taus}; pool={pool}"
                ),
            )
        except DirtyWorktreeError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        except BudgetExceeded as exc:
            print(f"budget refused: {exc}", file=sys.stderr)
            return 3
        finally:
            for obj in (cache, budget):
                close = getattr(obj, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:
                        pass

        extracted_map = predictions_to_map(result.predictions_path, slot=slot, with_gold=True)
        decomps: dict[float, Any] = {}
        for t in sweep_taus:
            decomps[t] = evaluate_pair(clean_map, extracted_map, sweep_rows[t], n)
            threshold_slots[t][slot] = _compressed_decomp(decomps[t])
        decomp = decomps[tau]
        results[slot] = {
            "decomposition": decomp,
            "model_id": entry.get("model_id"),
            "model_revision": entry.get("revision"),
            "run_id": run_id,
            "manifest": str(result.manifest_path),
            "predictions": str(result.predictions_path),
            "clean_predictions": str(clean_path),
            "counts": dict(result.counts),
            "spend_usd": dict(result.spend_usd),
        }
        print(
            f"{slot}: n={decomp.n} missing={decomp.missing} e_clean={decomp.e_clean:.4f} "
            f"e2e={decomp.e2e:.4f} delta_pp={decomp.delta_pp:.2f} identity_ok={decomp.identity_ok}"
        )
        if result.counts.get("missing", 1) != 0:
            print(f"error: extracted run for slot {slot!r} is incomplete", file=sys.stderr)
            return 1
        # Write incrementally so completed slots survive a later-slot failure.
        _write_json(thresholds_path, _thresholds_payload())
        _write_json(eval_path, _eval_document(args, tau=tau, n=n, primary_rows=sweep_rows[tau], results=results))

    written = _write_json(
        eval_path, _eval_document(args, tau=tau, n=n, primary_rows=sweep_rows[tau], results=results)
    )
    _write_json(thresholds_path, _thresholds_payload())
    print(f"partb evaluation: {written}")
    print(f"thresholds: {thresholds_path}")
    return 0


# --------------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Part B: align clean sentences to Fed docs and evaluate pairs.")
    sub = parser.add_subparsers(dest="command", required=True)

    align = sub.add_parser("align", help="align the 496 test sentences to parsed Fed units")
    align.add_argument("--data-dir", default="data/fomc_communication")
    align.add_argument("--parsed-dir", default="cache/parsed")
    align.add_argument("--master-dir", default="data/master_files", help="master files (for failure-year lookup)")
    align.add_argument("--config", default="configs/parser.yaml")
    align.add_argument("--out-dir", default="runs/partb")
    align.add_argument("--audit-dir", default="runs/audit")
    align.add_argument("--tau", type=float, default=None, help="primary threshold (default: parser.yaml tau_primary)")
    align.add_argument(
        "--candidate-pool",
        choices=["same-year", "all"],
        default=None,
        help=(
            "candidate units: all years (protocol default from configs/parser.yaml) "
            "or same-year (diagnostic only)"
        ),
    )
    align.add_argument("--no-sweep", action="store_true", help="skip the threshold sweep")
    align.add_argument("--seed", type=int, default=AUDIT_SEED)
    align.add_argument("--audit-pairs", type=int, default=50)
    align.add_argument("--audit-low", type=int, default=20)
    align.add_argument("--audit-missing", type=int, default=10)
    align.add_argument("--require-clean", action="store_true")
    align.add_argument("--repo-dir", default=str(ROOT))

    score = sub.add_parser("audit-score", help="score a filled manual audit worksheet")
    score.add_argument("--worksheet", default="runs/audit/audit_worksheet.csv")
    score.add_argument("--alignment", default=None, help="optional alignment CSV to join pairs")
    score.add_argument(
        "--out", default="runs/partb/audit.json", help="audit JSON output (default: runs/partb/audit.json)"
    )

    evaluate = sub.add_parser("evaluate", help="run extracted-side inference and paired evaluation")
    evaluate.add_argument("--alignment", default="runs/partb/alignment.csv")
    evaluate.add_argument(
        "--parser-config", default="configs/parser.yaml", help="parser config (candidate pool, tau sweep)"
    )
    evaluate.add_argument(
        "--thresholds-out", default=None, help="thresholds JSON (default: <alignment dir>/thresholds.json)"
    )
    evaluate.add_argument("--data-dir", default="data/fomc_communication")
    evaluate.add_argument("--parsed-dir", default="cache/parsed")
    evaluate.add_argument("--master-dir", default=None)
    evaluate.add_argument("--slots", default=DEFAULT_SLOTS)
    evaluate.add_argument("--runs-dir", default="runs")
    evaluate.add_argument("--clean-runs-dir", default=None, help="where clean Part A runs live (default: --runs-dir)")
    evaluate.add_argument(
        "--clean-predictions",
        action="append",
        default=None,
        metavar="SLOT=PATH",
        help="explicit clean predictions.jsonl for a slot (repeatable)",
    )
    evaluate.add_argument("--cache", default="cache/responses.sqlite")
    evaluate.add_argument("--configs-dir", default="configs")
    evaluate.add_argument("--models", default="configs/models.yaml")
    evaluate.add_argument("--prices", default="configs/prices.yaml")
    evaluate.add_argument("--require-clean", action="store_true")
    evaluate.add_argument("--run-id", default=None)
    evaluate.add_argument("--run-id-prefix", default=None)
    evaluate.add_argument("--eval-out", default=None)
    evaluate.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default=None)
    evaluate.add_argument("--tensor-parallel-size", type=int, default=1)
    evaluate.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    evaluate.add_argument("--max-model-len", type=int, default=2048)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.argv = list(argv) if argv is not None else sys.argv[1:]
    try:
        if args.command == "align":
            return cmd_align(args)
        if args.command == "audit-score":
            return cmd_audit_score(args)
        if args.command == "evaluate":
            return cmd_evaluate(args)
    except (ValueError, FileNotFoundError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"error: unknown command {args.command!r}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
