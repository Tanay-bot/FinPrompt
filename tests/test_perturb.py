"""T01-T04, T07: prompt rendering, config IDs and demo selection."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from perturb.config import canonical_json, config_id, load_config  # noqa: E402
from perturb.demos import (  # noqa: E402
    compute_demo_picks,
    demos_for,
    is_eligible,
    normalize_ws,
    picks_document,
    picks_from_csv,
    resolve_demos,
    sentence_hash,
    validate_picks,
)
from perturb.factors import (  # noqa: E402
    BASE_CONFIG,
    CUE,
    GLOSS,
    INSTR,
    KEYS,
    LEVELS,
    OPT_ORDER,
    SAMPLE_DEMOS,
)
from perturb.render import render  # noqa: E402
from perturb.validate import assert_meaning_preserved  # noqa: E402

GOLDEN = "Inflation has remained elevated in recent months."
BASE_PROMPT = (
    "Classify the monetary policy stance expressed in the following FOMC sentence.\n"
    "hawkish: a tightening stance on monetary policy; dovish: an easing stance on monetary policy; "
    "neutral: neither a tightening nor an easing stance\n"
    "Sentence: Inflation has remained elevated in recent months.\n"
    "Answer with exactly one label."
)
BASE_SHA256 = "56ab20db1f348137880c78eeaa1520b88b2be367d40c7ee73ff2af48ceaa8456"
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
FIELDNAMES = ["index", "sentence", "year", "label", "orig_index"]


def cfg(**overrides: str) -> dict[str, str]:
    out = dict(BASE_CONFIG)
    out.update(overrides)
    return out


# --- T01: golden base prompt -------------------------------------------------


def test_base_prompt_exact_and_hash() -> None:
    rendered = render(BASE_CONFIG, GOLDEN)
    assert rendered.text == BASE_PROMPT
    assert rendered.prompt_hash == BASE_SHA256
    assert hashlib.sha256(rendered.text.encode()).hexdigest() == BASE_SHA256
    assert rendered.config_id == "cfg-cef9e7ea"
    assert rendered.label_tokens == {"hawkish": 1, "dovish": 0, "neutral": 2}


# --- T06: config IDs ---------------------------------------------------------


def test_config_id_golden_all_ofat() -> None:
    assert config_id(BASE_CONFIG) == "cfg-cef9e7ea"
    ofat = [BASE_CONFIG] + [{**BASE_CONFIG, k: lv} for k in KEYS for lv in LEVELS[k][1:]]
    assert [config_id(c) for c in ofat] == OFAT_IDS
    shuffled = {key: BASE_CONFIG[key] for key in reversed(KEYS)}
    assert canonical_json(shuffled) == canonical_json(BASE_CONFIG)
    assert config_id(shuffled) == "cfg-cef9e7ea"


# --- T02: each factor changes only its documented tokens --------------------


def test_separator_factor() -> None:
    assert render(cfg(separator="pipe"), GOLDEN).text == " | ".join(BASE_PROMPT.split("\n"))
    assert render(cfg(separator="colon"), GOLDEN).text == ": ".join(BASE_PROMPT.split("\n"))


def test_order_factor() -> None:
    text = render(cfg(order="text_first"), GOLDEN).text
    assert text.startswith(f"Sentence: {GOLDEN}\n{INSTR}\n")
    assert text.endswith(CUE)
    assert text.index(f"Sentence: {GOLDEN}") < text.index(INSTR) < text.index(CUE)
    assert render(BASE_CONFIG, GOLDEN).text.startswith(INSTR + "\n")


def test_verbalizer_factor() -> None:
    r_ten = render(cfg(verbalizer="ten"), GOLDEN)
    assert "tightening: a tightening stance on monetary policy" in r_ten.text
    assert "easing: an easing stance on monetary policy" in r_ten.text
    assert "hawkish:" not in r_ten.text and "dovish:" not in r_ten.text
    assert r_ten.label_tokens == {"tightening": 1, "easing": 0, "neutral": 2}
    r_abc = render(cfg(verbalizer="abc"), GOLDEN)
    assert "a: a tightening stance on monetary policy" in r_abc.text
    assert "b: an easing stance on monetary policy" in r_abc.text
    assert "c: neither a tightening nor an easing stance" in r_abc.text
    assert r_abc.label_tokens == {"a": 1, "b": 0, "c": 2}
    r_abc_upper = render(cfg(verbalizer="abc", casing="upper"), GOLDEN)
    assert "A: a tightening stance on monetary policy" in r_abc_upper.text
    assert "B: an easing stance on monetary policy" in r_abc_upper.text
    assert "C: neither a tightening nor an easing stance" in r_abc_upper.text


def test_casing_factor() -> None:
    title = render(cfg(casing="title"), GOLDEN).text
    assert "Hawkish: a tightening stance on monetary policy" in title
    assert "Dovish: " in title and "Neutral: " in title
    assert "hawkish:" not in title
    upper = render(cfg(casing="upper"), GOLDEN).text
    assert "HAWKISH: a tightening stance on monetary policy" in upper
    for text in (title, upper):
        assert GLOSS["hawkish"] in text and GLOSS["dovish"] in text and GLOSS["neutral"] in text
        assert INSTR in text and CUE in text
    # abc: title and upper collide (both display A/B/C); documented in T04/T05
    assert (
        render(cfg(verbalizer="abc", casing="title"), GOLDEN).text
        == render(cfg(verbalizer="abc", casing="upper"), GOLDEN).text
    )


# --- T03: whitespace and separator composition -------------------------------


def test_whitespace_factor() -> None:
    single = render(cfg(), GOLDEN).text
    double = render(cfg(whitespace="double"), GOLDEN).text
    assert double == single.replace("\n", "\n\n")
    trailing = render(cfg(whitespace="trailing"), GOLDEN).text
    assert trailing == "\n".join(line + " " for line in single.split("\n"))
    assert all(line.endswith(" ") for line in trailing.split("\n"))
    assert trailing.endswith(" ")


def test_whitespace_and_separator_composition() -> None:
    common = dict(separator="pipe", shots="k4_A", delimiter="quoted", enumeration="bulleted")
    single = render(cfg(**common), GOLDEN, demos=SAMPLE_DEMOS).text
    double = render(cfg(whitespace="double", **common), GOLDEN, demos=SAMPLE_DEMOS).text
    trailing = render(cfg(whitespace="trailing", **common), GOLDEN, demos=SAMPLE_DEMOS).text
    assert single.split(" | ")[0] == INSTR
    assert single.split(" | ")[-1] == CUE
    assert single.count(" | ") == 7  # instr|opts|4 demos|input|cue
    assert double == single.replace("\n", "\n\n")
    assert trailing == "\n".join(line + " " for line in single.split("\n"))
    assert 'Sentence: "Demo sentence one."\nLabel: hawkish' in single
    assert "| - hawkish: " in single
    assert "\n- dovish: " in single and "\n- neutral: " in single


# --- T02/T03 continued: delimiter, enumeration, shots ------------------------


def test_delimiter_factor() -> None:
    quoted = render(cfg(delimiter="quoted"), GOLDEN).text
    assert f'Sentence: "{GOLDEN}"' in quoted
    tagged = render(cfg(delimiter="tagged"), GOLDEN).text
    assert f"Sentence: <sentence>{GOLDEN}</sentence>" in tagged
    q4 = render(cfg(delimiter="quoted", shots="k4_A"), GOLDEN, demos=SAMPLE_DEMOS).text
    assert 'Sentence: "Demo sentence one."\nLabel: hawkish' in q4
    t4 = render(cfg(delimiter="tagged", shots="k4_A"), GOLDEN, demos=SAMPLE_DEMOS).text
    assert "Sentence: <sentence>Demo sentence one.</sentence>\nLabel: hawkish" in t4


def test_enumeration_factor() -> None:
    items = [
        f"hawkish: {GLOSS['hawkish']}",
        f"dovish: {GLOSS['dovish']}",
        f"neutral: {GLOSS['neutral']}",
    ]
    bulleted = render(cfg(enumeration="bulleted"), GOLDEN).text
    assert "\n".join("- " + item for item in items) in bulleted
    numbered = render(cfg(enumeration="numbered"), GOLDEN).text
    assert "\n".join(f"{i + 1}. {item}" for i, item in enumerate(items)) in numbered
    for level in LEVELS["enumeration"]:
        r = render(cfg(enumeration=level), GOLDEN)
        positions = [r.text.index(GLOSS[name]) for name in OPT_ORDER]
        assert positions == sorted(positions)


def test_shots_factor_order_a_and_b() -> None:
    r_a = render(cfg(shots="k4_A"), GOLDEN, demos=SAMPLE_DEMOS)
    expected_a = [
        ("Demo sentence one.", "hawkish"),
        ("Demo sentence two.", "hawkish"),
        ("Demo sentence three.", "dovish"),
        ("Demo sentence four.", "neutral"),
    ]
    positions_a = []
    for sentence, token in expected_a:
        marker = f"Sentence: {sentence}\nLabel: {token}"
        assert marker in r_a.text
        positions_a.append(r_a.text.index(marker))
    assert positions_a == sorted(positions_a)
    r_b = render(cfg(shots="k4_B"), GOLDEN, demos=SAMPLE_DEMOS)
    positions_b = []
    for sentence, token in reversed(expected_a):
        marker = f"Sentence: {sentence}\nLabel: {token}"
        assert marker in r_b.text
        positions_b.append(r_b.text.index(marker))
    assert positions_b == sorted(positions_b)
    assert r_a.text != r_b.text and r_a.prompt_hash != r_b.prompt_hash
    base = render(BASE_CONFIG, GOLDEN).text
    assert "Label:" not in base


# --- T04: token -> label maps -----------------------------------------------


def test_label_tokens_all_verbalizers_and_casings() -> None:
    expected = {
        "hdn": {"hawkish": 1, "dovish": 0, "neutral": 2},
        "ten": {"tightening": 1, "easing": 0, "neutral": 2},
        "abc": {"a": 1, "b": 0, "c": 2},
    }
    for verbalizer in LEVELS["verbalizer"]:
        for casing in LEVELS["casing"]:
            r = render(cfg(verbalizer=verbalizer, casing=casing), GOLDEN)
            assert r.label_tokens == expected[verbalizer], (verbalizer, casing)
            assert sorted(r.label_tokens.values()) == [0, 1, 2]
    abc_title = render(cfg(verbalizer="abc", casing="title"), GOLDEN).text
    abc_upper = render(cfg(verbalizer="abc", casing="upper"), GOLDEN).text
    assert abc_title == abc_upper
    assert "A: " in abc_title and "B: " in abc_title and "C: " in abc_title


def test_meaning_preserved_on_all_ofat_configs() -> None:
    for key in KEYS:
        for level in LEVELS[key]:
            assert_meaning_preserved({**BASE_CONFIG, key: level})


def test_render_does_not_mutate_config() -> None:
    conf = cfg(separator="pipe")
    snapshot = dict(conf)
    render(conf, GOLDEN)
    assert conf == snapshot


# --- error handling ----------------------------------------------------------


def test_load_config_errors() -> None:
    missing = dict(BASE_CONFIG)
    del missing["shots"]
    with pytest.raises(ValueError):
        load_config(missing)
    with pytest.raises(ValueError):
        load_config({**BASE_CONFIG, "extra": "x"})
    with pytest.raises(ValueError):
        load_config({**BASE_CONFIG, "separator": "space"})
    with pytest.raises(ValueError):
        load_config({**BASE_CONFIG, "shots": "k8"})
    with pytest.raises(ValueError):
        load_config(["not", "a", "mapping"])  # type: ignore[arg-type]
    loaded = load_config(dict(reversed(list(BASE_CONFIG.items()))))
    assert list(loaded.keys()) == list(KEYS)


def test_render_errors() -> None:
    with pytest.raises(ValueError):
        render({**BASE_CONFIG, "separator": "space"}, GOLDEN)
    with pytest.raises(ValueError):
        render(BASE_CONFIG, GOLDEN, demos=SAMPLE_DEMOS)
    with pytest.raises(ValueError):
        render(cfg(shots="k4_A"), GOLDEN)
    with pytest.raises(ValueError):
        render(cfg(shots="k4_A"), GOLDEN, demos=SAMPLE_DEMOS[:3])
    with pytest.raises(ValueError):
        render(cfg(shots="k4_A"), GOLDEN, demos=[(3, "Bad label.")] * 4)
    with pytest.raises(ValueError):
        render(cfg(shots="k4_A"), GOLDEN, demos=[(1, "   ")] * 4)
    with pytest.raises(ValueError):
        render(BASE_CONFIG, "  ")
    assert render(BASE_CONFIG, GOLDEN, demos=None).text == BASE_PROMPT
    assert render(BASE_CONFIG, GOLDEN, demos=[]).text == BASE_PROMPT


# --- T07: demo selection -----------------------------------------------------


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def _row(i: int, sentence: str, label: int) -> dict[str, str]:
    return {
        "index": str(1000 + i),
        "sentence": sentence,
        "year": "2020",
        "label": str(label),
        "orig_index": str(i),
    }


def _sentence(tag: str, words: int = 10) -> str:
    parts = [f"token{tag.lower()}x{k}" for k in range(words - 1)]
    return " ".join(parts + ["period."])


def _synthetic_splits() -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    train_rows: list[dict[str, str]] = []

    def add(sentence: str, label: int) -> None:
        train_rows.append(_row(len(train_rows), sentence, label))

    for s in [_sentence("na"), _sentence("nb"), _sentence("nc")]:
        add(s, 2)
    for s in [_sentence("ha"), _sentence("hb")]:
        add(s, 1)
    for s in [_sentence("da"), _sentence("db")]:
        add(s, 0)
    # ineligible rows
    add('Officials said "patience" is warranted in the current period now.', 2)
    add("Growth slowed; inflation remained elevated in recent months overall.", 2)
    add("2 percent growth was recorded in the latest quarter period.", 2)
    add("Growth remained solid through the whole year without change", 2)
    add("Growth is solid.", 2)
    add(_sentence("xl", 26), 2)
    add("Officials said \u201cpatience\u201d is warranted in the current period now.", 2)
    # test row overlaps train_rows[0] after whitespace normalisation
    test_rows = [_row(500, train_rows[0]["sentence"].replace(" ", "  ", 1), 2)]
    return train_rows, test_rows


def test_demo_eligibility_rules() -> None:
    overlap = normalize_ws(_sentence("na"))
    assert is_eligible(_sentence("ok"), set()) is True
    assert is_eligible(_sentence("ok"), {overlap}) is True
    assert is_eligible(_sentence("na"), {overlap}) is False
    assert is_eligible('Officials said "patience" is warranted today.', set()) is False
    assert is_eligible("Officials said \u201cpatience\u201d is warranted today.", set()) is False
    assert is_eligible("Growth slowed; inflation remained elevated recently.", set()) is False
    assert is_eligible("2 percent growth was recorded in the latest quarter.", set()) is False
    assert is_eligible("Growth remained solid through the whole year", set()) is False
    assert is_eligible("Growth is solid.", set()) is False
    assert is_eligible(_sentence("ok", 8), set()) is True
    assert is_eligible(_sentence("ok", 25), set()) is True
    assert is_eligible(_sentence("xl", 26), set()) is False


def test_demo_pick_selection_synthetic() -> None:
    train_rows, test_rows = _synthetic_splits()
    picks = compute_demo_picks(train_rows, test_rows)
    assert [p["tag"] for p in picks] == ["N1", "H1", "D1", "N2"]
    assert [p["label"] for p in picks] == [2, 1, 0, 2]
    assert len({p["sha256"] for p in picks}) == 4
    test_norm = {normalize_ws(r["sentence"]) for r in test_rows}
    elig: dict[int, list[tuple[str, str]]] = {0: [], 1: [], 2: []}
    for pos, row in enumerate(train_rows):
        s = row["sentence"].strip()
        if is_eligible(s, test_norm):
            elig[int(row["label"])].append((sentence_hash(s), f"fomc-944601-train-{pos:04d}"))
    for label in elig:
        elig[label].sort()
    assert (picks[0]["sha256"], picks[0]["example_id"]) == elig[2][0]
    assert (picks[1]["sha256"], picks[1]["example_id"]) == elig[1][0]
    assert (picks[2]["sha256"], picks[2]["example_id"]) == elig[0][0]
    assert (picks[3]["sha256"], picks[3]["example_id"]) == elig[2][1]
    assert all(p["example_id"] != "fomc-944601-train-0000" for p in picks)
    assert compute_demo_picks(train_rows, test_rows) == picks
    doc = picks_document(picks)
    assert list(doc.keys()) == ["version", "hash_rule", "picks"]
    assert doc["version"] == "1.0"
    assert "finprompt-demo-v1" in str(doc["hash_rule"])
    for pick in doc["picks"]:
        assert list(pick.keys()) == ["tag", "example_id", "label", "sha256"]
        assert len(str(pick["sha256"])) == 64
        assert not any(" " in str(v) for v in pick.values())
    validate_picks(doc["picks"])


def test_demo_csv_io_and_resolution(tmp_path: Path) -> None:
    train_rows, test_rows = _synthetic_splits()
    train_csv = tmp_path / "train.csv"
    test_csv = tmp_path / "test.csv"
    _write_csv(train_csv, train_rows)
    _write_csv(test_csv, test_rows)
    picks = picks_from_csv(train_csv, test_csv)
    assert picks == compute_demo_picks(train_rows, test_rows)
    resolved = resolve_demos(picks, train_rows)
    assert len(resolved) == 4
    for (label, text), pick in zip(resolved, picks):
        assert label == pick["label"]
        assert sentence_hash(text) == pick["sha256"]
    assert demos_for("k0", resolved) is None
    assert demos_for("k4_A", resolved) == resolved
    assert demos_for("k4_B", resolved) == list(reversed(resolved))
    bad = [dict(p) for p in picks]
    bad[0]["sha256"] = "0" * 64
    with pytest.raises(ValueError):
        resolve_demos(bad, train_rows)
    with pytest.raises(ValueError):
        demos_for("k4_A", resolved[:3])


def test_committed_demos_file() -> None:
    path = REPO_ROOT / "configs" / "demos_fomc.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert set(data.keys()) == {"version", "hash_rule", "picks"}
    assert data["version"] == "1.0"
    picks = data["picks"]
    validate_picks(picks)
    assert [p["tag"] for p in picks] == ["N1", "H1", "D1", "N2"]
    assert [p["example_id"] for p in picks] == [
        "fomc-944601-train-1639",
        "fomc-944601-train-1497",
        "fomc-944601-train-0469",
        "fomc-944601-train-0557",
    ]
    assert [p["label"] for p in picks] == [2, 1, 0, 2]
    assert [p["sha256"] for p in picks] == [
        "023d9efcbe738543e9f15cc51b95330df52110f840f0aed383ebc52dc8c50ee9",
        "0048cfaf1e2f02ec12c4548468cf19fb79823af132f077ae68a5723f5cf6f121",
        "00be6cf17f6cf6a450b4866f5d2fde47d8c80c19f1ec9ab7719c517c226c3114",
        "03d3e72fe6958fb24915105af6905b4ec7171ed87c7453c0101b35030ef8e9d1",
    ]
    for pick in picks:
        assert set(pick.keys()) == {"tag", "example_id", "label", "sha256"}
        assert not any(" " in str(v) for v in pick.values())
