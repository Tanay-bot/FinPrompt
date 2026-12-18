"""Tests T19-T20 (W2 part): release verifier, manifest schema and leak guards.

Every release candidate is a synthetic temp git repository built from small
placeholder text; no dataset sentences, demo text or Fed text is used.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import verify_release as vr  # noqa: E402

HEADLINE = "Synthetic candidate headline: 0.0 points over 56 configs (n=496)."
PLACEHOLDER = "Headline pending real runs — see report/REPORT.md."
MANIFEST_NAME = "20261218T000000Z_parta_L1_all56.json"
TABLES = (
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
FIGURES = ("f1_spread.svg", "f2_ofat.svg", "f3_label_shift.svg", "f4_decomposition.svg")
MIT_TEXT = (ROOT / "LICENSE").read_text(encoding="utf-8")


def _manifest(run_id: str = "20261218T000000Z_parta_L1_all56") -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "run_id": run_id,
        "status": "complete",
        "git_commit": "0" * 40,
        "git_dirty": False,
        "started_utc": "2026-12-18T00:00:00Z",
        "finished_utc": "2026-12-18T00:01:00Z",
        "command": "python scripts/run_part_a.py --slot L1 --grid all56",
        "python": "3.12.0",
        "package_versions": {"pytest": "9.2.0"},
        "dataset": {
            "repo": "gtfintechlab/fomc_communication",
            "revision": "6b0283f55f0005a6d38d49f271d795c21fccc1a3",
            "split": "test",
            "seed": 944601,
            "n": 496,
            "sha256": "0" * 64,
        },
        "models": [
            {
                "slot": "L1",
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "model_revision": "0" * 40,
                "tokenizer_revision": "0" * 40,
                "quantisation": "bf16",
                "adapter_version": "1.0",
            }
        ],
        "task_version": "fomc-task-1.0",
        "config_set": {
            "name": "all56",
            "path": "configs/grid_ofat.json",
            "sha256": "0" * 64,
            "n_configs": 56,
            "n_unique_prompts": 56,
        },
        "decode": {"temperature": 0.0, "max_new_tokens": 8, "do_sample": False, "truncation": False, "stop": None},
        "counts": {
            "planned": 10,
            "attempted": 10,
            "cache_hits": 0,
            "new_calls": 10,
            "parsed": 10,
            "unparsed": 0,
            "correct": 5,
            "missing": 0,
        },
        "spend_usd": {"estimate": 0.0, "actual": 0.0, "ledger_total": 0.0, "cap_usd": 0.0},
        "files": {"predictions": "predictions.jsonl", "predictions_sha256": "0" * 64},
        "notes": "synthetic test manifest",
    }


def _metrics(headline: str = HEADLINE) -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "generated_utc": "2026-12-18T00:00:00Z",
        "git_commit": "0" * 40,
        "dataset": {
            "repo": "gtfintechlab/fomc_communication",
            "revision": "6b0283f55f0005a6d38d49f271d795c21fccc1a3",
            "split": "test",
            "seed": 944601,
            "n": 496,
            "label_counts": {"dovish": 135, "hawkish": 114, "neutral": 247},
        },
        "seeds": {"grid": 20261217, "bootstrap": 20261218, "audit": 20261219},
        "headline": headline,
        "part_a": {"models": {"L1": {"n": 496, "n_configs": 56}}},
        "part_b": {"n": 496, "tau": 0.90, "classifiers": {"L1": {"identity_ok": True}}},
        "cost": {
            "planned_calls": 85808,
            "realized_calls": 0,
            "gpu_hours": 0.0,
            "api_spend_usd": 0.0,
            "api_cap_usd": 0.0,
        },
        "provenance": {"manifests": [MANIFEST_NAME], "all_dirty_false": True},
    }


def _demos() -> dict[str, Any]:
    picks = [
        {"tag": tag, "example_id": example_id, "label": label, "sha256": f"{index:064x}"}
        for index, (tag, example_id, label) in enumerate(
            (
                ("N1", "fomc-944601-train-1639", 2),
                ("H1", "fomc-944601-train-1497", 1),
                ("D1", "fomc-944601-train-0469", 0),
                ("N2", "fomc-944601-train-0557", 2),
            ),
            start=1,
        )
    ]
    return {"version": "1.0", "hash_rule": "synthetic hash rule", "picks": picks}


def _git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=False)


def _commit_all(root: Path, message: str = "update") -> None:
    _git(root, "add", "-A")
    proc = subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "commit",
            "-q",
            "-m",
            message,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def _write(root: Path, rel: str, text: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _readme(first_line: str = HEADLINE) -> str:
    return (
        first_line
        + "\n\nCode is MIT. Dataset and anchor model are CC BY-NC 4.0 and are not redistributed.\n"
    )


@pytest.fixture
def candidate(tmp_path):
    root = tmp_path / "release"
    root.mkdir()
    files: dict[str, str] = {
        "LICENSE": MIT_TEXT,
        "CITATION.cff": "cff-version: 1.2.0\nmessage: Synthetic citation\n",
        "pyproject.toml": '[project]\nname = "finprompt"\nversion = "0.1.0"\n',
        ".gitignore": "data/\ncache/\nruns/\n",
        ".github/workflows/ci.yml": "name: CI\n",
        "docs/DESIGN.md": "# Design\n",
        "docs/PRIOR-ART.md": "# Prior art\n",
        "docs/LIMITATIONS.md": "# Limitations\n",
        "docs/RUNBOOK.md": "# Runbook\n",
        "configs/base.yaml": 'version: "1.1"\n',
        "configs/models.yaml": 'version: "1.1"\n',
        "configs/prices.yaml": 'version: "1.1"\n',
        "configs/parser.yaml": "parser_ver: fedparse-1.0\n",
        "configs/grid_ofat.json": "{}\n",
        "configs/grid_random40.json": "{}\n",
        "configs/demos_fomc.json": json.dumps(_demos()) + "\n",
        "scripts/verify_release.py": "# synthetic placeholder for the release candidate\n",
        "report/REPORT.md": "# Synthetic report\n",
        "report/metrics.json": json.dumps(_metrics(), indent=2) + "\n",
        f"report/run_manifests/{MANIFEST_NAME}": json.dumps(_manifest(), indent=2) + "\n",
        "README.md": _readme(),
    }
    for name in TABLES:
        files[f"report/tables/{name}"] = "model,n,value\nL1,496,0.5\n"
    for name in FIGURES:
        files[f"report/figures/{name}"] = '<svg xmlns="http://www.w3.org/2000/svg"></svg>\n'
    for rel, text in files.items():
        _write(root, rel, text)
    _git(root, "init", "-q")
    _commit_all(root, "init")
    return root


def _failures(checks: list[vr.Check]) -> list[vr.Check]:
    return [check for check in checks if check.status == "FAIL"]


def _failed_text(checks: list[vr.Check]) -> str:
    return " | ".join(f"{check.name}: {check.detail}" for check in _failures(checks))


def _commit_json(root: Path, rel: str, obj: Any) -> None:
    _write(root, rel, json.dumps(obj, indent=2) + "\n")
    _commit_all(root)


# ---------------------------------------------------------------- T19 repo gate


def test_valid_candidate_passes_strict(candidate):
    checks = vr.run_checks(candidate, ci=False)
    assert _failures(checks) == [], _failed_text(checks)
    assert vr.main(["--root", str(candidate)]) == 0


def test_ci_mode_passes_on_real_repo():
    checks = vr.run_checks(ROOT, ci=True)
    assert _failures(checks) == [], _failed_text(checks)
    assert vr.main(["--root", str(ROOT), "--ci"]) == 0


def test_tracked_dataset_file_fails(candidate):
    _write(candidate, "data/leak.csv", "a,b\n1,2\n")
    _git(candidate, "add", "-f", "data/leak.csv")
    _commit_all(candidate, "leak dataset")
    checks = vr.run_checks(candidate)
    assert "data/leak.csv" in _failed_text(checks)


def test_tracked_raw_html_and_sqlite_fail(candidate):
    _write(candidate, "cache/raw_fed/mm-001.html", "<html></html>\n")
    _write(candidate, "notes.sqlite", "binary-ish\n")
    _git(candidate, "add", "-f", "cache/raw_fed/mm-001.html", "notes.sqlite")
    _commit_all(candidate, "leak raw")
    text = _failed_text(vr.run_checks(candidate))
    assert "cache/raw_fed/mm-001.html" in text
    assert "notes.sqlite" in text


def test_csv_outside_allowed_dirs_fails(candidate):
    _write(candidate, "docs/table.csv", "n,x\n1,2\n")
    _commit_all(candidate, "csv outside")
    assert "docs/table.csv" in _failed_text(vr.run_checks(candidate))


def test_csv_and_jsonl_in_tests_fixtures_allowed(candidate):
    _write(candidate, "tests/fixtures/synthetic.csv", "n,x\n1,2\n")
    _write(candidate, "tests/fixtures/synthetic.jsonl", '{"example_id": "fomc-944601-test-0000"}\n')
    _commit_all(candidate, "fixtures")
    checks = vr.run_checks(candidate)
    assert _failures(checks) == [], _failed_text(checks)


def test_missing_license_fails(candidate):
    (candidate / "LICENSE").unlink()
    _commit_all(candidate, "drop license")
    assert "LICENSE" in _failed_text(vr.run_checks(candidate))


def test_missing_required_file_fails(candidate):
    (candidate / "docs" / "RUNBOOK.md").unlink()
    _commit_all(candidate, "drop runbook")
    assert "docs/RUNBOOK.md" in _failed_text(vr.run_checks(candidate))


def test_missing_demo_file_fails(candidate):
    (candidate / "configs" / "demos_fomc.json").unlink()
    _commit_all(candidate, "drop demos")
    assert "demos_fomc.json" in _failed_text(vr.run_checks(candidate))


def test_demo_text_key_fails(candidate):
    demos = _demos()
    demos["picks"][0]["text"] = "Synthetic demo sentence text."
    _commit_json(candidate, "configs/demos_fomc.json", demos)
    text = _failed_text(vr.run_checks(candidate))
    assert "forbidden key 'text'" in text


def test_readme_headline_mismatch_fails(candidate):
    _write(candidate, "README.md", _readme("A different typed headline."))
    _commit_all(candidate, "change headline")
    text = _failed_text(vr.run_checks(candidate))
    assert "README headline" in text


def test_readme_missing_license_terms_fails(candidate):
    _write(candidate, "README.md", HEADLINE + "\n\nNo licence statements here.\n")
    _commit_all(candidate, "strip terms")
    text = _failed_text(vr.run_checks(candidate))
    assert "README license section" in text


def test_placeholder_headline_fails_strict_and_passes_ci(candidate):
    _write(candidate, "README.md", _readme(PLACEHOLDER))
    _commit_json(candidate, "report/metrics.json", _metrics(PLACEHOLDER))
    strict_failed = vr.run_checks(candidate, ci=False)
    assert _failed_text(strict_failed), "placeholder headline must be rejected in strict mode"
    ci_checks = vr.run_checks(candidate, ci=True)
    assert _failures(ci_checks) == [], _failed_text(ci_checks)


def test_dirty_manifest_fails(candidate):
    manifest = _manifest()
    manifest["git_dirty"] = True
    _commit_json(candidate, f"report/run_manifests/{MANIFEST_NAME}", manifest)
    text = _failed_text(vr.run_checks(candidate))
    assert "git_dirty" in text


def test_failed_manifest_status_fails(candidate):
    manifest = _manifest()
    manifest["status"] = "failed"
    _commit_json(candidate, f"report/run_manifests/{MANIFEST_NAME}", manifest)
    text = _failed_text(vr.run_checks(candidate))
    assert "status" in text


def test_missing_referenced_manifest_fails(candidate):
    (candidate / "report" / "run_manifests" / MANIFEST_NAME).unlink()
    _commit_all(candidate, "drop manifest")
    text = _failed_text(vr.run_checks(candidate))
    assert "missing under report/run_manifests" in text


def test_secret_like_string_fails(candidate):
    fake = "ghp_" + "a" * 36
    _write(candidate, "docs/notes.md", f"do not commit this token: {fake}\n")
    _commit_all(candidate, "add fake secret")
    text = _failed_text(vr.run_checks(candidate))
    assert "docs/notes.md" in text
    assert "secret-like content" in text


def test_api_key_assignment_detected_but_not_placeholder(candidate):
    _write(candidate, "docs/env_note.md", "API_KEY=$HF_TOKEN\nAPI_KEY=your-key-here\n")
    _commit_all(candidate, "placeholder env note")
    checks = vr.run_checks(candidate)
    assert _failures(checks) == [], _failed_text(checks)
    # Build the fake assignment at runtime so the tracked test file itself never
    # contains a secret-like literal (the verifier scans all tracked files).
    _write(candidate, "docs/env_note.md", "API_" + "KEY=abcd1234efgh5678\n")
    _commit_all(candidate, "real-looking value")
    assert "API_KEY assignment" in _failed_text(vr.run_checks(candidate))


def test_ordinary_words_do_not_trigger_secret_scan(candidate):
    _write(candidate, "docs/notes.md", "A risk-free task-level analysis with desk-level detail.\n")
    _commit_all(candidate, "ordinary words")
    checks = vr.run_checks(candidate)
    assert _failures(checks) == [], _failed_text(checks)


def test_dirty_worktree_fails_strict_only(candidate):
    _write(candidate, "scratch.txt", "untracked scratch file\n")
    strict_failed = vr.run_checks(candidate, ci=False)
    assert "clean worktree" in _failed_text(strict_failed)
    ci_checks = vr.run_checks(candidate, ci=True)
    assert _failures(ci_checks) == [], _failed_text(ci_checks)


def test_table_without_n_column_fails(candidate):
    _write(candidate, "report/tables/t8_cost.csv", "planned,realized\n1,2\n")
    _commit_all(candidate, "bad table")
    text = _failed_text(vr.run_checks(candidate))
    assert "t8_cost.csv" in text and "n" in text


def test_non_git_directory_reports_failures_not_crash(tmp_path):
    checks = vr.run_checks(tmp_path, ci=True)
    assert _failures(checks), "an empty directory must not pass the release gate"
    assert any("git ls-files failed" in check.detail for check in checks)
    assert vr.main(["--root", str(tmp_path), "--ci"]) == 1


# ----------------------------------------------------------- T20 manifest schema


def test_manifest_schema_valid_and_missing_keys():
    assert vr.validate_manifest(_manifest()) == []
    for key in ("files", "counts", "dataset", "spend_usd", "notes"):
        broken = _manifest()
        del broken[key]
        errors = vr.validate_manifest(broken)
        assert any(key in error for error in errors), (key, errors)


def test_manifest_schema_rejects_bad_status_and_wrong_types():
    bad = _manifest()
    bad["status"] = "finished"
    assert any("status" in error for error in vr.validate_manifest(bad))
    bad = _manifest()
    bad["dataset"] = "not-an-object"
    assert any("dataset" in error for error in vr.validate_manifest(bad))
    bad = _manifest()
    bad["counts"] = {"planned": 1}
    assert any("counts missing key" in error for error in vr.validate_manifest(bad))
    assert vr.validate_manifest([]) == ["manifest is not a JSON object"]


def test_metrics_schema_rejects_bad_identity_and_cost():
    assert vr.validate_metrics(_metrics()) == []
    bad = _metrics()
    bad["part_b"]["classifiers"]["L1"]["identity_ok"] = False
    assert any("identity_ok" in error for error in vr.validate_metrics(bad))
    bad = _metrics()
    bad["cost"]["planned_calls"] = 100
    assert any("planned_calls" in error for error in vr.validate_metrics(bad))
    bad = _metrics()
    bad["cost"]["api_cap_usd"] = 0.5
    assert any("api_cap_usd" in error for error in vr.validate_metrics(bad))
    bad = _metrics()
    bad["dataset"]["n"] = 495
    assert any("dataset.n" in error for error in vr.validate_metrics(bad))
    bad = _metrics()
    bad["provenance"]["all_dirty_false"] = False
    assert any("all_dirty_false" in error for error in vr.validate_metrics(bad))
