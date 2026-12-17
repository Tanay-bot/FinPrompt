"""T05, T06: grid counts, golden IDs, JSON shapes and make_grids CLI."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from perturb.config import config_id  # noqa: E402
from perturb.factors import KEYS  # noqa: E402
from perturb.sampling import (  # noqa: E402
    API_CONFIGS,
    LOCAL_CONFIGS,
    OFAT_COUNT,
    RANDOM_COUNT,
    api28_ids,
    build_ofat_document,
    build_random40_document,
    class_stats,
    equivalence_classes,
    ofat_configs,
    probe_key,
    random40_configs,
    vary_label,
)
from perturb.validate import assert_meaning_preserved  # noqa: E402

OFAT_IDS = [
    "cfg-cef9e7ea",
    "cfg-f003f2da",
    "cfg-022ad8d0",
    "cfg-4ec1d501",
    "cfg-23a438bf",
    "cfg-63cd8b70",
    "cfg-d012ca2e",
    "cfg-acb7922e",
    "cfg-9f2924bc",
    "cfg-3dce1e5e",
    "cfg-66ad3377",
    "cfg-c299d771",
    "cfg-bda534d5",
    "cfg-5cb70626",
    "cfg-560f8c9e",
    "cfg-5362c5c5",
]
RANDOM_IDS = [
    "cfg-32e0d56f",
    "cfg-0db91c25",
    "cfg-34af31aa",
    "cfg-50ce0819",
    "cfg-7381d11d",
    "cfg-338c351c",
    "cfg-62ace3d7",
    "cfg-555c04cc",
    "cfg-51503512",
    "cfg-1a79ad22",
    "cfg-7d5c1481",
    "cfg-a6a1cb34",
    "cfg-db8cf795",
    "cfg-6eba186b",
    "cfg-72609f4d",
    "cfg-b847a09b",
    "cfg-b682e5ff",
    "cfg-e8e2c7ef",
    "cfg-3196324d",
    "cfg-b871b4ec",
    "cfg-d61537b9",
    "cfg-e3a61a70",
    "cfg-11db4d79",
    "cfg-918b438e",
    "cfg-e63dd7e6",
    "cfg-a59ef577",
    "cfg-7e2cea8a",
    "cfg-d969cc1e",
    "cfg-bf028cd8",
    "cfg-ab311995",
    "cfg-313bc8fb",
    "cfg-7b4133f4",
    "cfg-1997c3b7",
    "cfg-9b2c798b",
    "cfg-d956f57f",
    "cfg-2f3bfb41",
    "cfg-56b2e0eb",
    "cfg-e164c3a1",
    "cfg-3b00f5d4",
    "cfg-5a5b581a",
]
EXPECTED_VARY = [
    "separator=pipe",
    "separator=colon",
    "order=text_first",
    "verbalizer=ten",
    "verbalizer=abc",
    "casing=title",
    "casing=upper",
    "whitespace=double",
    "whitespace=trailing",
    "delimiter=quoted",
    "delimiter=tagged",
    "enumeration=bulleted",
    "enumeration=numbered",
    "shots=k4_A",
    "shots=k4_B",
]


def _run_make_grids(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "make_grids.py"), *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )


# --- T05: counts and dedupe --------------------------------------------------


def test_counts_and_equivalence_classes() -> None:
    classes = equivalence_classes()
    stats = class_stats(classes)
    assert stats == {
        "raw_configs": 4374,
        "unique_classes": 3792,
        "singletons": 3234,
        "pairs": 546,
        "quads": 12,
        "max_members": 4,
    }
    assert (OFAT_COUNT, RANDOM_COUNT, LOCAL_CONFIGS, API_CONFIGS) == (16, 40, 56, 28)
    assert len(ofat_configs()) == 16
    assert len(random40_configs()) == 40
    assert len(api28_ids()) == 28


def test_grid_disjointness_and_determinism() -> None:
    ofat = ofat_configs()
    rnd = random40_configs()
    combined = ofat + rnd
    assert len(combined) == 56
    assert len({config_id(c) for c in combined}) == 56
    tuples = {tuple(c[k] for k in KEYS) for c in combined}
    assert len(tuples) == 56
    ofat_tuples = {tuple(c[k] for k in KEYS) for c in ofat}
    assert all(tuple(c[k] for k in KEYS) not in ofat_tuples for c in rnd)
    assert len({probe_key(c) for c in combined}) == 56
    assert random40_configs() == rnd
    assert all(list(c.keys()) == list(KEYS) for c in combined)


# --- T06: golden IDs ---------------------------------------------------------


def test_golden_ids_and_labels() -> None:
    ofat = ofat_configs()
    assert [config_id(c) for c in ofat] == OFAT_IDS
    assert [vary_label(c) for c in ofat] == ["base"] + EXPECTED_VARY
    assert [config_id(c) for c in random40_configs()] == RANDOM_IDS
    assert api28_ids() == OFAT_IDS + RANDOM_IDS[:12]


# --- JSON shapes -------------------------------------------------------------


def test_ofat_json_document() -> None:
    doc = json.loads((REPO_ROOT / "configs" / "grid_ofat.json").read_text(encoding="utf-8"))
    assert doc == build_ofat_document()
    assert list(doc.keys()) == ["version", "base_config_id", "configs"]
    assert doc["version"] == "1.0"
    assert doc["base_config_id"] == "cfg-cef9e7ea"
    assert len(doc["configs"]) == 16
    for i, entry in enumerate(doc["configs"]):
        assert list(entry.keys()) == ["index", "config_id", "label", "config"]
        assert entry["index"] == i
        assert entry["config_id"] == OFAT_IDS[i]
        assert entry["label"] == (["base"] + EXPECTED_VARY)[i]
        assert list(entry["config"].keys()) == list(KEYS)
        assert config_id(entry["config"]) == entry["config_id"]


def test_random40_json_document() -> None:
    doc = json.loads((REPO_ROOT / "configs" / "grid_random40.json").read_text(encoding="utf-8"))
    assert doc == build_random40_document()
    assert list(doc.keys()) == ["version", "seed", "configs"]
    assert doc["version"] == "1.0"
    assert doc["seed"] == 20261217
    assert len(doc["configs"]) == 40
    for i, entry in enumerate(doc["configs"]):
        assert list(entry.keys()) == ["sample_index", "config_id", "api_reduced", "config"]
        assert entry["sample_index"] == i
        assert entry["config_id"] == RANDOM_IDS[i]
        assert entry["api_reduced"] is (i < 12)
        assert list(entry["config"].keys()) == list(KEYS)
        assert config_id(entry["config"]) == entry["config_id"]


def test_demos_json_has_no_text() -> None:
    data = json.loads((REPO_ROOT / "configs" / "demos_fomc.json").read_text(encoding="utf-8"))
    assert list(data.keys()) == ["version", "hash_rule", "picks"]
    picks = data["picks"]
    assert len(picks) == 4
    for pick in picks:
        assert set(pick.keys()) == {"tag", "example_id", "label", "sha256"}
        assert len(pick["sha256"]) == 64
        assert not any(" " in str(v) for v in pick.values())
    # no tracked config file may contain dataset sentence text or word counts
    for name in ("grid_ofat.json", "grid_random40.json", "demos_fomc.json"):
        raw = (REPO_ROOT / "configs" / name).read_text(encoding="utf-8")
        assert '"tokens"' not in raw and '"words"' not in raw and '"sentence"' not in raw


def test_all_56_configs_preserve_meaning() -> None:
    for config in ofat_configs() + random40_configs():
        assert_meaning_preserved(config)


# --- make_grids CLI ----------------------------------------------------------


def test_make_grids_check_passes() -> None:
    proc = _run_make_grids("--check")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "OK" in proc.stdout
    assert '"raw": 4374' in proc.stdout and '"unique_classes": 3792' in proc.stdout


def test_make_grids_check_detects_tamper(tmp_path: Path) -> None:
    for name in ("grid_ofat.json", "grid_random40.json", "demos_fomc.json"):
        (tmp_path / name).write_text(
            (REPO_ROOT / "configs" / name).read_text(encoding="utf-8"), encoding="utf-8"
        )
    proc = _run_make_grids("--check", "--out-dir", str(tmp_path))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    path = tmp_path / "grid_random40.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["configs"][0]["api_reduced"] = False
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    proc = _run_make_grids("--check", "--out-dir", str(tmp_path))
    assert proc.returncode == 1
    assert "MISMATCH" in proc.stdout


def _sent(tag: str, words: int = 10) -> str:
    parts = [f"token{tag}x{k}" for k in range(words - 1)]
    return " ".join(parts + ["period."])


def test_make_grids_write_and_check_with_synthetic_csv(tmp_path: Path) -> None:
    header = ["index", "sentence", "year", "label", "orig_index"]
    rows: list[dict[str, str]] = []
    for label, tags in (("2", ["n1", "n2", "n3"]), ("1", ["h1", "h2"]), ("0", ["d1", "d2"])):
        for j, tag in enumerate(tags):
            rows.append(
                {
                    "index": str(j),
                    "sentence": _sent(tag),
                    "year": "2020",
                    "label": label,
                    "orig_index": str(j),
                }
            )
    train = tmp_path / "train.csv"
    test = tmp_path / "test.csv"
    with open(train, "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)
    with open(test, "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=header)
        writer.writeheader()
        writer.writerow(
            {"index": "0", "sentence": _sent("zz"), "year": "2020", "label": "2", "orig_index": "0"}
        )
    out = tmp_path / "out"
    proc = _run_make_grids(
        "--write",
        "--out-dir",
        str(out),
        "--train-csv",
        str(train),
        "--test-csv",
        str(test),
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    for name in ("grid_ofat.json", "grid_random40.json", "demos_fomc.json"):
        assert (out / name).is_file()
    proc = _run_make_grids(
        "--check",
        "--out-dir",
        str(out),
        "--train-csv",
        str(train),
        "--test-csv",
        str(test),
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    demos = json.loads((out / "demos_fomc.json").read_text(encoding="utf-8"))
    assert [p["tag"] for p in demos["picks"]] == ["N1", "H1", "D1", "N2"]
    assert [p["label"] for p in demos["picks"]] == [2, 1, 0, 2]
