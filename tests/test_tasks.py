"""Tests T08/T09: FOMC task loading, stable IDs and output parsing (synthetic data only)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from tasks.base import Example, ParseResult
from tasks.fomc import (
    DATASET_REVISION,
    EXPECTED_LABEL_COUNTS,
    FomcTask,
    load_csv,
    make_example_id,
)

HDN = {"hawkish": 1, "dovish": 0, "neutral": 2}
TEN = {"tightening": 1, "easing": 0, "neutral": 2}
ABC = {"a": 1, "b": 0, "c": 2}

HEADER = "index,sentence,year,label,orig_index\n"


def write_csv(path: Path, rows: list[tuple[int, str, str, int, int]], bom: bool = True) -> Path:
    text = HEADER + "".join(f"{i},\"{s}\",{y},{lab},{o}\n" for i, s, y, lab, o in rows)
    path.write_text(text, encoding="utf-8-sig" if bom else "utf-8")
    return path


SYNTH_ROWS = [
    (659, "Synthetic sentence alpha about policy.", "2004", 2, 625),
    (318, "Synthetic sentence beta about demand.", "2014", 0, 311),
    (584, "Synthetic sentence alpha about policy.", "", 1, 555),
]


def test_load_csv_ids_and_fields(tmp_path: Path):
    path = write_csv(tmp_path / "test.csv", SYNTH_ROWS)
    examples = load_csv(path, "test")
    assert [e.example_id for e in examples] == [
        "fomc-944601-test-0000",
        "fomc-944601-test-0001",
        "fomc-944601-test-0002",
    ]
    assert len({e.example_id for e in examples}) == 3  # unique per row despite duplicate text
    assert examples[0].text == "Synthetic sentence alpha about policy."
    assert examples[0].label == 2 and examples[0].label_name == "neutral"
    assert examples[0].year == 2004 and examples[0].index == 659
    assert examples[0].meta == {"orig_index": 625}
    assert examples[0].split == "test"
    assert examples[1].label == 0 and examples[1].label_name == "dovish"
    assert examples[2].label == 1 and examples[2].label_name == "hawkish"
    assert examples[2].year is None
    assert examples[2].meta == {"orig_index": 555}
    assert isinstance(examples[0], Example)


def test_train_seed_id_format(tmp_path: Path):
    path = write_csv(tmp_path / "train.csv", SYNTH_ROWS)
    examples = load_csv(path, "train")
    assert examples[0].example_id == "fomc-944601-train-0000"
    assert examples[-1].example_id == "fomc-944601-train-0002"
    assert make_example_id("train", 1497) == "fomc-944601-train-1497"


def test_load_csv_bad_label_raises(tmp_path: Path):
    path = write_csv(tmp_path / "test.csv", [(1, "Synthetic sentence.", "2020", 3, 1)])
    with pytest.raises(ValueError, match="outside 0/1/2"):
        load_csv(path, "test")


def test_load_csv_non_integer_label_raises(tmp_path: Path):
    path = tmp_path / "test.csv"
    path.write_text(HEADER + '1,"Synthetic sentence.",2020,happy,1\n', encoding="utf-8")
    with pytest.raises(ValueError, match="non-integer label"):
        load_csv(path, "test")


def test_load_csv_missing_columns_raises(tmp_path: Path):
    path = tmp_path / "test.csv"
    path.write_text("index,sentence\n1,Hello.\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing CSV columns"):
        load_csv(path, "test")


def test_load_csv_unknown_split_raises(tmp_path: Path):
    path = write_csv(tmp_path / "dev.csv", SYNTH_ROWS)
    with pytest.raises(ValueError, match="unknown split"):
        load_csv(path, "dev")


def test_classifier_input_is_bare_sentence():
    task = FomcTask()
    ex = Example(
        example_id="fomc-944601-test-0000",
        index=1,
        text="  Synthetic sentence with spaces.  ",
        label=2,
        label_name="neutral",
        year=2020,
        split="test",
        meta={"orig_index": 1},
    )
    assert task.classifier_input(ex) == "Synthetic sentence with spaces."


@pytest.mark.parametrize(
    ("raw", "tokens", "expected"),
    [
        ("hawkish", HDN, (True, 1, "hawkish")),
        ("Dovish.", HDN, (True, 0, "Dovish")),
        ("neutral", HDN, (True, 2, "neutral")),
        ("HAWKISH", HDN, (True, 1, "HAWKISH")),
        ("Hawkish, because inflation is high.", HDN, (True, 1, "Hawkish")),
        ("hawkish not dovish", HDN, (True, 1, "hawkish")),
        ("dovish, not hawkish", HDN, (True, 0, "dovish")),
        ("Answer with exactly one label.\nLabel: hawkish", HDN, (True, 1, "hawkish")),
        ("tightening", TEN, (True, 1, "tightening")),
        ("Easing.", TEN, (True, 0, "Easing")),
        ("neutral stance", TEN, (True, 2, "neutral")),
        ("A", ABC, (True, 1, "A")),
        ("b.", ABC, (True, 0, "b")),
        ("Answer: C", ABC, (True, 2, "C")),
        ("hawkishness", HDN, (False, None, None)),
        ("I cannot tell", HDN, (False, None, None)),
        ("", HDN, (False, None, None)),
        (None, HDN, (False, None, None)),
        ("hawkish", {}, (False, None, None)),
    ],
)
def test_parse_output(raw, tokens, expected):
    task = FomcTask()
    result = task.parse_output(raw, tokens)
    assert isinstance(result, ParseResult)
    assert (result.parsed, result.label, result.token) == expected


def test_parse_output_ignores_token_substrings():
    task = FomcTask()
    # "A" inside "Answer" or "a" inside "hawkish" must not match.
    assert task.parse_output("Answer: hawkish", ABC).parsed is False
    assert task.parse_output("a tightening stance", ABC) == ParseResult(True, 1, "a")


def test_wrong_revision_rejected(tmp_path: Path):
    task = FomcTask(tmp_path)
    with pytest.raises(ValueError, match="pinned"):
        task.load_split("test", "0" * 40)


def test_missing_file_hint(tmp_path: Path):
    task = FomcTask(tmp_path)
    with pytest.raises(FileNotFoundError, match="download_data.py"):
        task.load_split("test", DATASET_REVISION)


def test_manifest_checksum_verified(tmp_path: Path):
    write_csv(tmp_path / "test.csv", SYNTH_ROWS)
    data = (tmp_path / "test.csv").read_bytes()
    manifest = {
        "repo": "gtfintechlab/fomc_communication",
        "revision": DATASET_REVISION,
        "files": {"test.csv": {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}},
    }
    (tmp_path / "download_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    task = FomcTask(tmp_path)
    assert len(task.load_split("test", DATASET_REVISION)) == 3

    manifest["files"]["test.csv"]["sha256"] = "f" * 64
    (tmp_path / "download_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="checksum mismatch"):
        task.load_split("test", DATASET_REVISION)


REAL_TEST = Path("data/fomc_communication/test.csv")
REAL_TRAIN = Path("data/fomc_communication/train.csv")


@pytest.mark.skipif(not (REAL_TEST.is_file() and REAL_TRAIN.is_file()), reason="real dataset not downloaded")
def test_real_dataset_counts_if_present():
    task = FomcTask()
    for split, path in (("test", REAL_TEST), ("train", REAL_TRAIN)):
        examples = task.load_split(split, DATASET_REVISION)
        expected = EXPECTED_LABEL_COUNTS[split]
        assert len(examples) == sum(expected.values())
        counts = {0: 0, 1: 0, 2: 0}
        for e in examples:
            counts[e.label] += 1
        assert counts == expected
        assert len({e.example_id for e in examples}) == len(examples)
    test_examples = task.load_split("test", DATASET_REVISION)
    assert len({e.text for e in test_examples}) == 494  # 2 duplicate sentences, IDs still unique
