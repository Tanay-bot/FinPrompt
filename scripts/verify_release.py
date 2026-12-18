#!/usr/bin/env python3
"""Release gate for finprompt (artifact 12 §6; DESIGN §7, §10).

Exit code 0 only when every check passes. Strict mode (default) requires the
complete release tree. ``--ci`` tolerates the pre-results state (no README,
report tables or run manifests yet) while keeping every structural check.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
PLACEHOLDER_PREFIX = "Headline pending real runs"
PLACEHOLDER_HEADLINE = "Headline pending real runs — see report/REPORT.md."
PLANNED_CALLS = 85808
MAX_TRACKED_BYTES = 1024 * 1024

TABLE_FILES: tuple[str, ...] = (
    "t1_spread.csv",
    "t1_per_config.csv",
    "t2_ofat.csv",
    "t2_factor_range.csv",
    "t3_label_shift.csv",
    "t4_random_grid.csv",
    "t4_residuals.csv",
    "t5_mcnemar.csv",
    "t6_decomposition.csv",
    "t6b_threshold_sweep.csv",
    "t7_audit.csv",
    "t8_cost.csv",
)
FIGURE_FILES: tuple[str, ...] = (
    "f1_spread.svg",
    "f2_ofat.svg",
    "f3_label_shift.svg",
    "f4_decomposition.svg",
)

STRICT_FILES: tuple[str, ...] = (
    "LICENSE",
    "README.md",
    "CITATION.cff",
    "pyproject.toml",
    ".gitignore",
    ".github/workflows/ci.yml",
    "docs/DESIGN.md",
    "docs/PRIOR-ART.md",
    "docs/LIMITATIONS.md",
    "docs/RUNBOOK.md",
    "configs/base.yaml",
    "configs/models.yaml",
    "configs/prices.yaml",
    "configs/parser.yaml",
    "configs/grid_ofat.json",
    "configs/grid_random40.json",
    "configs/demos_fomc.json",
    "scripts/verify_release.py",
    "report/REPORT.md",
    "report/metrics.json",
    *(f"report/tables/{name}" for name in TABLE_FILES),
    *(f"report/figures/{name}" for name in FIGURE_FILES),
)

CI_FILES: tuple[str, ...] = (
    "LICENSE",
    "pyproject.toml",
    ".gitignore",
    ".github/workflows/ci.yml",
    "docs/DESIGN.md",
    "configs/base.yaml",
    "configs/models.yaml",
    "configs/prices.yaml",
)
CI_OPTIONAL_FILES: tuple[str, ...] = (
    "configs/parser.yaml",
    "configs/grid_ofat.json",
    "configs/grid_random40.json",
    "configs/demos_fomc.json",
)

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
MANIFEST_DATASET_KEYS: tuple[str, ...] = ("repo", "revision", "split", "seed", "n", "sha256")
MANIFEST_COUNT_KEYS: tuple[str, ...] = (
    "planned",
    "attempted",
    "cache_hits",
    "new_calls",
    "parsed",
    "unparsed",
    "correct",
    "missing",
)
MANIFEST_FILE_KEYS: tuple[str, ...] = ("predictions", "predictions_sha256")
METRICS_TOP_KEYS: tuple[str, ...] = (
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
)
METRICS_DATASET_KEYS: tuple[str, ...] = ("repo", "revision", "split", "seed", "label_counts")

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("openai-style key", re.compile(r"(?<![A-Za-z0-9])sk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}")),
    ("huggingface token", re.compile(r"(?<![A-Za-z0-9])hf_[A-Za-z0-9]{20,}")),
    ("github classic token", re.compile(r"(?<![A-Za-z0-9])ghp_[A-Za-z0-9]{20,}")),
    ("github fine-grained token", re.compile(r"(?<![A-Za-z0-9])github_pat_[A-Za-z0-9_]{20,}")),
    ("private key header", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
)
API_KEY_ASSIGN = re.compile(r"(?<![A-Za-z0-9_])API_KEY\s*=\s*['\"]?([A-Za-z0-9_\-]{8,})")
PLACEHOLDER_VALUE_PREFIXES = ("$", "<", "your", "xxx", "example", "placeholder", "test", "dummy", "changeme")

FORBIDDEN_DIRS = ("data/", "cache/", "runs/")
FORBIDDEN_SUFFIXES = (
    ".sqlite",
    ".sqlite3",
    ".sqlite-wal",
    ".sqlite-shm",
    ".db",
    ".parquet",
    ".xlsx",
    ".xls",
    ".pdf",
    ".html",
    ".htm",
)
ALLOWED_CSV_DIRS = ("report/tables/", "tests/fixtures/")
ALLOWED_JSONL_DIRS = ("tests/fixtures/",)


@dataclass(frozen=True)
class Check:
    """One release-gate result: status is PASS, FAIL or SKIP."""

    status: str
    name: str
    detail: str


def _git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=False)


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _is_placeholder(headline: Any) -> bool:
    if not isinstance(headline, str) or not headline.strip():
        return True
    return headline.strip().startswith(PLACEHOLDER_PREFIX)


def validate_manifest(data: Any) -> list[str]:
    """Return schema problems for one run manifest (DESIGN §4.5)."""
    errors: list[str] = []
    if not isinstance(data, dict):
        return ["manifest is not a JSON object"]
    for key in MANIFEST_KEYS:
        if key not in data:
            errors.append(f"missing manifest key {key!r}")
    if data.get("schema_version") != "1.0":
        errors.append("schema_version must be '1.0'")
    if data.get("status") not in ("complete", "failed"):
        errors.append("status must be 'complete' or 'failed'")
    dataset = data.get("dataset")
    if isinstance(dataset, dict):
        for key in MANIFEST_DATASET_KEYS:
            if key not in dataset:
                errors.append(f"dataset missing key {key!r}")
    elif "dataset" in data:
        errors.append("dataset must be an object")
    counts = data.get("counts")
    if isinstance(counts, dict):
        for key in MANIFEST_COUNT_KEYS:
            if key not in counts:
                errors.append(f"counts missing key {key!r}")
    elif "counts" in data:
        errors.append("counts must be an object")
    files = data.get("files")
    if isinstance(files, dict):
        for key in MANIFEST_FILE_KEYS:
            if key not in files:
                errors.append(f"files missing key {key!r}")
    elif "files" in data:
        errors.append("files must be an object")
    return errors


def validate_metrics(data: Any) -> list[str]:
    """Return schema problems for report/metrics.json (DESIGN §7, schema 1.0)."""
    errors: list[str] = []
    if not isinstance(data, dict):
        return ["metrics.json is not a JSON object"]
    for key in METRICS_TOP_KEYS:
        if key not in data:
            errors.append(f"missing top-level key {key!r}")
    if data.get("schema_version") != "1.0":
        errors.append("schema_version must be '1.0'")
    dataset = data.get("dataset")
    if isinstance(dataset, dict):
        if dataset.get("n") != 496:
            errors.append(f"dataset.n must be 496, got {dataset.get('n')!r}")
        for key in METRICS_DATASET_KEYS:
            if key not in dataset:
                errors.append(f"dataset missing key {key!r}")
    else:
        errors.append("dataset must be an object")
    part_a = data.get("part_a")
    if not isinstance(part_a, dict) or not isinstance(part_a.get("models"), dict):
        errors.append("part_a.models must be an object")
    part_b = data.get("part_b")
    if not isinstance(part_b, dict) or not isinstance(part_b.get("classifiers"), dict):
        errors.append("part_b.classifiers must be an object")
    else:
        for slot, info in part_b["classifiers"].items():
            if not isinstance(info, dict):
                errors.append(f"part_b classifier {slot} must be an object")
                continue
            if info.get("identity_ok") is not True:
                errors.append(f"part_b classifier {slot}: identity_ok is not true")
    cost = data.get("cost")
    if not isinstance(cost, dict):
        errors.append("cost must be an object")
    else:
        if cost.get("planned_calls") != PLANNED_CALLS:
            errors.append(f"cost.planned_calls must be {PLANNED_CALLS}, got {cost.get('planned_calls')!r}")
        if cost.get("api_cap_usd") != 0.0:
            errors.append(f"cost.api_cap_usd must be 0.0, got {cost.get('api_cap_usd')!r}")
    provenance = data.get("provenance")
    if not isinstance(provenance, dict):
        errors.append("provenance must be an object")
    else:
        if not isinstance(provenance.get("manifests"), list):
            errors.append("provenance.manifests must be a list")
        if provenance.get("all_dirty_false") is not True:
            errors.append("provenance.all_dirty_false must be true")
    return errors


def _secret_hits(text: str) -> list[str]:
    hits: list[str] = []
    for label, pattern in SECRET_PATTERNS:
        if pattern.search(text):
            hits.append(label)
    for match in API_KEY_ASSIGN.finditer(text):
        value = match.group(1)
        if not value.lower().startswith(PLACEHOLDER_VALUE_PREFIXES):
            hits.append("API_KEY assignment")
            break
    return hits


def _forbidden_path(rel: str) -> str | None:
    lowered = rel.lower()
    if lowered.startswith(FORBIDDEN_DIRS):
        return "path under ignored data/cache/runs directory"
    name = lowered.rsplit("/", 1)[-1]
    if name == ".env" or name.startswith(".env."):
        return "environment file"
    if lowered.endswith(FORBIDDEN_SUFFIXES):
        return "forbidden file type"
    if lowered.endswith(".csv") and not lowered.startswith(ALLOWED_CSV_DIRS):
        return "CSV outside report/tables or tests/fixtures"
    if lowered.endswith(".jsonl") and not lowered.startswith(ALLOWED_JSONL_DIRS):
        return "JSONL outside tests/fixtures"
    return None


def scan_tracked_files(root: Path) -> tuple[list[str], list[str]]:
    """Return (tracked paths, leak errors) for the git repo at ``root``."""
    proc = _git(root, "ls-files", "-z")
    if proc.returncode != 0:
        return [], [f"git ls-files failed: {proc.stderr.strip() or 'not a git repository'}"]
    paths = [p for p in proc.stdout.split("\0") if p]
    errors: list[str] = []
    for rel in paths:
        reason = _forbidden_path(rel)
        if reason is not None:
            errors.append(f"{rel}: {reason}")
            continue
        fp = root / rel
        try:
            size = fp.stat().st_size
        except OSError:
            errors.append(f"{rel}: tracked file missing on disk")
            continue
        if size > MAX_TRACKED_BYTES:
            errors.append(f"{rel}: {size} bytes exceeds the 1 MB tracked-file limit")
            continue
        try:
            raw = fp.read_bytes()
        except OSError as exc:
            errors.append(f"{rel}: unreadable ({exc})")
            continue
        if b"\x00" in raw[:8192]:
            continue
        hits = _secret_hits(raw.decode("utf-8", errors="replace"))
        if hits:
            errors.append(f"{rel}: secret-like content ({', '.join(sorted(set(hits)))})")
    return paths, errors


def check_demos_file(path: Path) -> list[str]:
    """Validate configs/demos_fomc.json: IDs, labels and hashes only, never text."""
    errors: list[str] = []
    try:
        data = _load_json(path)
    except (OSError, json.JSONDecodeError) as exc:
        return [f"cannot read demos metadata: {exc}"]
    if not isinstance(data, dict):
        return ["demos metadata is not a JSON object"]
    if set(data.keys()) != {"version", "hash_rule", "picks"}:
        errors.append(f"unexpected top-level keys: {sorted(data.keys())}")
    picks = data.get("picks")
    if not isinstance(picks, list) or not picks:
        errors.append("picks must be a non-empty list")
    else:
        for index, pick in enumerate(picks):
            if not isinstance(pick, dict):
                errors.append(f"pick {index} is not an object")
                continue
            if set(pick.keys()) != {"tag", "example_id", "label", "sha256"}:
                errors.append(f"pick {index} keys must be tag/example_id/label/sha256, got {sorted(pick.keys())}")
            digest = pick.get("sha256")
            if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                errors.append(f"pick {index} has an invalid sha256")
            if pick.get("label") not in (0, 1, 2):
                errors.append(f"pick {index} has an invalid label")
            example_id = pick.get("example_id")
            if not isinstance(example_id, str) or not example_id.startswith("fomc-"):
                errors.append(f"pick {index} has an invalid example_id")

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if key.lower() in {"text", "sentence", "words", "word_count"}:
                    errors.append(f"forbidden key {key!r} in demos metadata")
                _walk(value)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(data)
    return errors


def check_table_file(path: Path) -> list[str]:
    """A table CSV needs a header, at least one data row and an n column or n note."""
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            rows = [row for row in csv.reader(handle) if any(cell.strip() for cell in row)]
    except OSError as exc:
        return [f"{path.name}: unreadable ({exc})"]
    if len(rows) < 2:
        return [f"{path.name}: needs a header row and at least one data row"]
    header = [cell.strip().lower() for cell in rows[0]]
    has_n = any(cell == "n" or cell.startswith("n_") for cell in header)
    if not has_n:
        has_n = any(re.search(r"\bn\s*=\s*\d+", cell) for row in rows for cell in row)
    if not has_n:
        return [f"{path.name}: no 'n' column or n note"]
    return []


def _check_required_files(root: Path, ci: bool) -> list[Check]:
    checks: list[Check] = []
    required = CI_FILES if ci else STRICT_FILES
    mode = "ci" if ci else "strict"
    missing = [rel for rel in required if not (root / rel).is_file()]
    if missing:
        checks.append(Check("FAIL", f"required files ({mode})", "missing: " + ", ".join(missing)))
    else:
        checks.append(Check("PASS", f"required files ({mode})", f"{len(required)} present"))
    if ci:
        for rel in CI_OPTIONAL_FILES:
            if (root / rel).is_file():
                checks.append(Check("PASS", f"optional file {rel}", "present"))
            else:
                checks.append(Check("SKIP", f"optional file {rel}", "not present yet (later wave)"))
    else:
        manifests_dir = root / "report" / "run_manifests"
        found = sorted(manifests_dir.glob("*.json")) if manifests_dir.is_dir() else []
        if found:
            checks.append(Check("PASS", "run manifests directory", f"{len(found)} manifest file(s)"))
        else:
            checks.append(Check("FAIL", "run manifests directory", "report/run_manifests/*.json is missing or empty"))
    return checks


def _check_license(root: Path) -> Check:
    path = root / "LICENSE"
    if not path.is_file():
        return Check("FAIL", "license", "LICENSE is missing")
    text = path.read_text(encoding="utf-8", errors="replace")
    missing = [
        bit
        for bit in ("MIT License", "Permission is hereby granted, free of charge", "finprompt contributors")
        if bit not in text
    ]
    if missing:
        return Check("FAIL", "license", "LICENSE missing: " + ", ".join(missing))
    return Check("PASS", "license", "MIT text, holder finprompt contributors")


def _check_readme(root: Path, ci: bool, metrics: dict[str, Any] | None) -> list[Check]:
    checks: list[Check] = []
    path = root / "README.md"
    if not path.is_file():
        if ci:
            checks.append(Check("SKIP", "README", "README.md arrives in W4"))
        else:
            checks.append(Check("FAIL", "README", "README.md is missing"))
        return checks
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    first_line = lines[0].strip() if lines else ""
    metrics_ready = metrics is not None and not _is_placeholder(metrics.get("headline"))
    if ci and not metrics_ready:
        checks.append(Check("SKIP", "README content", "pre-results state: content and headline checked in strict mode"))
        return checks
    missing_terms: list[str] = []
    if not re.search(r"\bMIT\b", text):
        missing_terms.append("MIT license statement")
    if not re.search(r"CC[- ]BY[- ]NC[- ]4\.0", text, re.IGNORECASE):
        missing_terms.append("CC BY-NC 4.0 statement")
    if "not redistributed" not in text.lower():
        missing_terms.append("'not redistributed' statement")
    if missing_terms:
        checks.append(Check("FAIL", "README license section", "missing: " + ", ".join(missing_terms)))
    else:
        checks.append(Check("PASS", "README license section", "MIT, CC BY-NC 4.0 and not-redistributed stated"))

    if _is_placeholder(first_line):
        if ci:
            checks.append(Check("SKIP", "README headline", "placeholder accepted in --ci mode"))
        else:
            checks.append(Check("FAIL", "README headline", "first line is still the placeholder"))
        return checks
    if metrics is None:
        checks.append(Check("SKIP" if ci else "FAIL", "README headline", "report/metrics.json is missing"))
        return checks
    expected = str(metrics.get("headline", "")).strip()
    if first_line == expected:
        checks.append(Check("PASS", "README headline", "first line equals metrics.json headline"))
    else:
        checks.append(Check("FAIL", "README headline", "first line does not equal metrics.json headline"))
    return checks


def _check_metrics_and_manifests(root: Path, ci: bool) -> list[Check]:
    checks: list[Check] = []
    path = root / "report" / "metrics.json"
    if not path.is_file():
        if ci:
            checks.append(Check("SKIP", "metrics.json", "no report/metrics.json yet (pre-results state)"))
        else:
            checks.append(Check("FAIL", "metrics.json", "report/metrics.json is missing"))
        return checks
    try:
        metrics = _load_json(path)
    except (OSError, json.JSONDecodeError) as exc:
        checks.append(Check("FAIL", "metrics.json", f"cannot parse: {exc}"))
        return checks
    if not isinstance(metrics, dict):
        checks.append(Check("FAIL", "metrics.json", "not a JSON object"))
        return checks
    if _is_placeholder(metrics.get("headline")):
        if ci:
            checks.append(Check("SKIP", "metrics.json", "placeholder headline (pre-results state)"))
        else:
            checks.append(Check("FAIL", "metrics.json", "headline is still the placeholder"))
        return checks
    errors = validate_metrics(metrics)
    detail = "; ".join(errors) if errors else "schema 1.0"
    checks.append(Check("FAIL" if errors else "PASS", "metrics.json schema", detail))
    provenance = metrics.get("provenance") if isinstance(metrics.get("provenance"), dict) else {}
    manifests = provenance.get("manifests")
    if not isinstance(manifests, list) or not manifests:
        checks.append(Check("FAIL" if not ci else "SKIP", "run manifests", "provenance.manifests is empty"))
        return checks
    problems: list[str] = []
    for entry in manifests:
        name = Path(str(entry)).name
        manifest_path = root / "report" / "run_manifests" / name
        if not manifest_path.is_file():
            problems.append(f"{name}: missing under report/run_manifests/")
            continue
        try:
            manifest = _load_json(manifest_path)
        except (OSError, json.JSONDecodeError) as exc:
            problems.append(f"{name}: invalid JSON ({exc})")
            continue
        errs = validate_manifest(manifest)
        if errs:
            problems.append(f"{name}: " + "; ".join(errs))
            continue
        if manifest.get("status") != "complete":
            problems.append(f"{name}: status is {manifest.get('status')!r}, expected 'complete'")
        if manifest.get("git_dirty") is not False:
            problems.append(f"{name}: git_dirty is not false")
        dataset = manifest.get("dataset") if isinstance(manifest.get("dataset"), dict) else {}
        if dataset.get("n") != 496:
            problems.append(f"{name}: dataset.n is not 496")
    if problems:
        checks.append(Check("FAIL", "run manifests", "; ".join(problems)))
    else:
        checks.append(Check("PASS", "run manifests", f"{len(manifests)} manifest(s) complete and clean"))
    return checks


def _check_report_assets(root: Path, ci: bool, metrics_ready: bool) -> list[Check]:
    checks: list[Check] = []
    if ci and not metrics_ready:
        checks.append(Check("SKIP", "report tables, figures and REPORT.md", "no real metrics yet (pre-results state)"))
        return checks
    table_problems: list[str] = []
    for name in TABLE_FILES:
        path = root / "report" / "tables" / name
        if not path.is_file():
            table_problems.append(f"{name}: missing")
        else:
            table_problems.extend(check_table_file(path))
    checks.append(
        Check(
            "FAIL" if table_problems else "PASS",
            "report tables",
            "; ".join(table_problems) if table_problems else f"{len(TABLE_FILES)} CSV tables with n present",
        )
    )
    figure_problems: list[str] = []
    for name in FIGURE_FILES:
        path = root / "report" / "figures" / name
        if not path.is_file():
            figure_problems.append(f"{name}: missing")
            continue
        content = path.read_text(encoding="utf-8", errors="replace")
        if "<svg" not in content:
            figure_problems.append(f"{name}: not an SVG")
    checks.append(
        Check(
            "FAIL" if figure_problems else "PASS",
            "report figures",
            "; ".join(figure_problems) if figure_problems else f"{len(FIGURE_FILES)} SVG figures present",
        )
    )
    report_md = root / "report" / "REPORT.md"
    if not report_md.is_file() or not report_md.read_text(encoding="utf-8", errors="replace").strip():
        checks.append(Check("FAIL", "report/REPORT.md", "missing or empty"))
    else:
        checks.append(Check("PASS", "report/REPORT.md", "present and non-empty"))
    return checks


def _check_demos(root: Path, ci: bool) -> Check:
    path = root / "configs" / "demos_fomc.json"
    if not path.is_file():
        if ci:
            return Check("SKIP", "demo metadata", "configs/demos_fomc.json not present yet")
        return Check("FAIL", "demo metadata", "configs/demos_fomc.json is missing")
    errors = check_demos_file(path)
    if errors:
        return Check("FAIL", "demo metadata", "; ".join(errors))
    return Check("PASS", "demo metadata", "tags, IDs, labels and hashes only")


def _check_leaks(root: Path) -> Check:
    paths, errors = scan_tracked_files(root)
    if errors:
        shown = "; ".join(errors[:8])
        if len(errors) > 8:
            shown += f" (+{len(errors) - 8} more)"
        return Check("FAIL", "no tracked data or secrets", shown)
    return Check("PASS", "no tracked data or secrets", f"{len(paths)} tracked files clean")


def _check_clean_tree(root: Path, ci: bool) -> Check:
    if ci:
        return Check("SKIP", "clean worktree", "not checked in --ci mode")
    proc = _git(root, "status", "--porcelain")
    if proc.returncode != 0:
        return Check("FAIL", "clean worktree", proc.stderr.strip() or "git status failed")
    if proc.stdout.strip():
        lines = proc.stdout.strip().splitlines()
        return Check("FAIL", "clean worktree", f"{len(lines)} uncommitted change(s), first: {lines[0][:80]}")
    return Check("PASS", "clean worktree", "git status --porcelain is empty")


def run_checks(root: Path, ci: bool = False) -> list[Check]:
    """Run every release-gate check for the repository at ``root``."""
    root = Path(root)
    checks: list[Check] = []
    checks.extend(_check_required_files(root, ci))
    checks.append(_check_license(root))

    metrics_path = root / "report" / "metrics.json"
    metrics: dict[str, Any] | None = None
    if metrics_path.is_file():
        try:
            loaded = _load_json(metrics_path)
        except (OSError, json.JSONDecodeError):
            loaded = None
        if isinstance(loaded, dict):
            metrics = loaded
    metrics_ready = metrics is not None and not _is_placeholder(metrics.get("headline"))
    checks.extend(_check_readme(root, ci, metrics))
    checks.extend(_check_metrics_and_manifests(root, ci))
    checks.extend(_check_report_assets(root, ci, metrics_ready))
    checks.append(_check_demos(root, ci))
    checks.append(_check_leaks(root))
    checks.append(_check_clean_tree(root, ci))
    return checks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(REPO_ROOT), help="repository root to verify")
    parser.add_argument(
        "--ci",
        action="store_true",
        help="pre-results mode: tolerate missing README, report and run manifests",
    )
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()
    checks = run_checks(root, ci=args.ci)
    failed = 0
    skipped = 0
    for check in checks:
        print(f"{check.status:<4}  {check.name}: {check.detail}")
        if check.status == "FAIL":
            failed += 1
        elif check.status == "SKIP":
            skipped += 1
    passed = len(checks) - failed - skipped
    verdict = "PASS" if failed == 0 else "FAIL"
    mode = "ci" if args.ci else "strict"
    print(f"SUMMARY [{mode}]: {passed} passed, {failed} failed, {skipped} skipped -> RELEASE GATE {verdict}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
