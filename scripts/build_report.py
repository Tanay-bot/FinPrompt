#!/usr/bin/env python3
"""Build report/metrics.json, report/REPORT.md, CSV tables and SVG figures.

Modes
-----
- Default (real runs): read the frozen runs tree (``--runs-dir``) and Part B
  inputs (``--part-b-dir``, default ``runs/partb``), write the report into
  ``--report-dir`` (default ``report``).
- ``--fixtures PATH``: build from the synthetic fixture tree
  (``tests/fixtures/report_inputs``) into a temporary directory (or ``--out-dir``);
  never overwrites ``report/`` by default.
- ``--check --fixtures PATH``: build twice with two different ``generated_utc``
  values, assert that every table, figure, REPORT.md and run manifest is
  byte-identical and that metrics.json is identical after dropping
  ``generated_utc``, and validate the metrics schema. This is the CI command.
- ``--check`` (real mode): rebuild from the runs tree into a temporary
  directory and compare with the committed ``--report-dir`` outputs, ignoring
  only ``generated_utc`` in metrics.json.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from report import build as rb  # noqa: E402

FIXTURE_UTC_A = "2026-12-18T00:00:00Z"
FIXTURE_UTC_B = "2026-12-18T12:34:56Z"
FIXTURE_COMMIT = "fixtures"


def _git_commit() -> str:
    proc = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    if proc.returncode == 0 and proc.stdout.strip():
        return proc.stdout.strip()
    return "unknown"


def _snapshot(out_dir: Path) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    for path in sorted(Path(out_dir).rglob("*")):
        if path.is_file():
            files[path.relative_to(out_dir).as_posix()] = path.read_bytes()
    return files


def _metrics_without_time(data: dict[str, Any]) -> dict[str, Any]:
    copy = json.loads(json.dumps(data))
    copy.pop("generated_utc", None)
    return copy


def _compare_snapshots(expected: dict[str, bytes], actual: dict[str, bytes]) -> list[str]:
    diffs: list[str] = []
    exp_keys = set(expected)
    act_keys = set(actual)
    for name in sorted(exp_keys - act_keys):
        diffs.append(f"missing output: {name}")
    for name in sorted(act_keys - exp_keys):
        diffs.append(f"unexpected output: {name}")
    for name in sorted(exp_keys & act_keys):
        if name == "metrics.json":
            try:
                a = _metrics_without_time(json.loads(expected[name].decode("utf-8")))
                b = _metrics_without_time(json.loads(actual[name].decode("utf-8")))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                diffs.append(f"metrics.json unreadable ({exc})")
                continue
            if a != b:
                diffs.append("metrics.json differs after ignoring generated_utc")
        elif expected[name] != actual[name]:
            diffs.append(f"{name} differs")
    return diffs


def _print_build_summary(metrics: dict[str, Any], out_dir: Path, label: str) -> None:
    counts = {
        "tables": len(list((out_dir / "tables").glob("*.csv"))) if (out_dir / "tables").is_dir() else 0,
        "figures": len(list((out_dir / "figures").glob("*.svg"))) if (out_dir / "figures").is_dir() else 0,
        "manifests": len(list((out_dir / "run_manifests").glob("*.json")))
        if (out_dir / "run_manifests").is_dir()
        else 0,
    }
    print(
        f"[{label}] wrote {out_dir}: metrics.json, REPORT.md, "
        f"{counts['tables']} tables, {counts['figures']} figures, {counts['manifests']} manifests"
    )
    print(f"[{label}] headline: {metrics['headline']}")


def _validate_or_report(metrics: dict[str, Any]) -> list[str]:
    return rb.validate_metrics_structure(metrics)


def run_fixture_check(fixtures_dir: Path) -> int:
    inputs = rb.load_fixture_inputs(fixtures_dir)
    with tempfile.TemporaryDirectory(prefix="finprompt_check_a_") as dir_a, tempfile.TemporaryDirectory(
        prefix="finprompt_check_b_"
    ) as dir_b:
        out_a, out_b = Path(dir_a), Path(dir_b)
        metrics_a = rb.build_report(inputs, out_a, git_commit=FIXTURE_COMMIT, generated_utc=FIXTURE_UTC_A)
        rb.build_report(inputs, out_b, git_commit=FIXTURE_COMMIT, generated_utc=FIXTURE_UTC_B)
        problems = _validate_or_report(metrics_a)
        snap_a = _snapshot(out_a)
        diffs = _compare_snapshots(snap_a, _snapshot(out_b))
        n_files = len(snap_a)
    if problems or diffs:
        for problem in problems:
            print(f"SCHEMA: {problem}", file=sys.stderr)
        for diff in diffs:
            print(f"DIFF: {diff}", file=sys.stderr)
        print(f"CHECK FAILED: {len(problems)} schema problem(s), {len(diffs)} difference(s)")
        return 1
    print(
        f"CHECK OK: deterministic fixture build ({n_files} files: metrics.json, REPORT.md, "
        f"12 tables, 4 figures, manifests); schema valid; headline: {metrics_a['headline']}"
    )
    return 0


def run_real_check(inputs: rb.ReportInputs, report_dir: Path, git_commit: str, generated_utc: str) -> int:
    if not (report_dir / "metrics.json").is_file():
        print(f"ERROR: {report_dir / 'metrics.json'} is missing; run scripts/build_report.py first", file=sys.stderr)
        return 1
    expected = _snapshot(report_dir)
    with tempfile.TemporaryDirectory(prefix="finprompt_check_real_") as tmp:
        out = Path(tmp)
        metrics = rb.build_report(inputs, out, git_commit=git_commit, generated_utc=generated_utc)
        problems = _validate_or_report(metrics)
        diffs = _compare_snapshots(expected, _snapshot(out))
    if problems or diffs:
        for problem in problems:
            print(f"SCHEMA: {problem}", file=sys.stderr)
        for diff in diffs:
            print(f"DIFF: {diff}", file=sys.stderr)
        print(f"CHECK FAILED: {len(problems)} schema problem(s), {len(diffs)} difference(s)")
        return 1
    print(f"CHECK OK: rebuild of {report_dir} is identical (ignoring generated_utc); schema valid")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build finprompt report outputs from frozen prediction files.")
    parser.add_argument("--runs-dir", default=str(ROOT / "runs"), help="runs tree (one folder per run_id)")
    parser.add_argument("--part-b-dir", default=None, help="Part B side inputs (default: <runs-dir>/partb)")
    parser.add_argument(
        "--gpu-hours", default=None, help="optional gpu_hours.json path (default: <runs-dir>/gpu_hours.json)"
    )
    parser.add_argument("--fixtures", default=None, help="fixture directory (tests/fixtures) for synthetic builds")
    parser.add_argument("--report-dir", default=str(ROOT / "report"), help="committed report directory (real mode)")
    parser.add_argument("--out-dir", default=None, help="explicit output directory (fixtures default: a new temp dir)")
    parser.add_argument(
        "--check", action="store_true", help="verify deterministic rebuild; write nothing to report dirs"
    )
    parser.add_argument("--git-commit", default=None, help="override git commit recorded in metrics.json")
    parser.add_argument("--generated-utc", default=None, help="override generated_utc (tests/determinism checks)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.fixtures:
            fixtures = Path(args.fixtures)
            if args.check:
                return run_fixture_check(fixtures)
            inputs = rb.load_fixture_inputs(fixtures)
            out_dir = (
                Path(args.out_dir)
                if args.out_dir
                else Path(tempfile.mkdtemp(prefix="finprompt_report_fixtures_"))
            )
            git_commit = args.git_commit or FIXTURE_COMMIT
            generated_utc = args.generated_utc or FIXTURE_UTC_A
            metrics = rb.build_report(inputs, out_dir, git_commit=git_commit, generated_utc=generated_utc)
            _print_build_summary(metrics, out_dir, "fixtures")
            return 0
        runs_dir = Path(args.runs_dir)
        inputs = rb.load_run_inputs(
            runs_dir,
            Path(args.part_b_dir) if args.part_b_dir else None,
            Path(args.gpu_hours) if args.gpu_hours else None,
        )
        report_dir = Path(args.report_dir)
        if args.check:
            existing_path = report_dir / "metrics.json"
            if not existing_path.is_file():
                print(
                    f"ERROR: {existing_path} is missing; run scripts/build_report.py first",
                    file=sys.stderr,
                )
                return 1
            existing = json.loads(existing_path.read_text(encoding="utf-8"))
            git_commit = args.git_commit or str(existing.get("git_commit") or _git_commit())
            generated_utc = args.generated_utc or str(existing.get("generated_utc") or rb.utc_now())
            return run_real_check(inputs, report_dir, git_commit, generated_utc)
        out_dir = Path(args.out_dir) if args.out_dir else report_dir
        git_commit = args.git_commit or _git_commit()
        generated_utc = args.generated_utc or rb.utc_now()
        metrics = rb.build_report(inputs, out_dir, git_commit=git_commit, generated_utc=generated_utc)
        _print_build_summary(metrics, out_dir, "real")
        return 0
    except (ValueError, FileNotFoundError, KeyError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
