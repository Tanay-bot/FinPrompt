"""Offline tests for Part B alignment (T17, T22): synthetic text only.

No dataset sentences, no real Federal Reserve text, no network. All examples
and units are synthetic strings built in this file.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest
from rapidfuzz import fuzz

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from attribute.align import (  # noqa: E402
    ALIGNMENT_COLUMNS,
    AUDIT_COLUMNS,
    AlignmentRow,
    align_example,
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
from attribute.parse_fed import Unit  # noqa: E402
from report.metrics import normalize_for_matching  # noqa: E402
from report.stats import wilson_ci  # noqa: E402
from tasks.base import Example  # noqa: E402

# --------------------------------------------------------------------- helpers


def make_example(example_id: str, text: str, year: int | None = 2020, label: int = 0) -> Example:
    names = {0: "dovish", 1: "hawkish", 2: "neutral"}
    return Example(
        example_id=example_id,
        index=int(example_id.rsplit("-", 1)[-1]) if example_id.rsplit("-", 1)[-1].isdigit() else 0,
        text=text,
        label=label,
        label_name=names[label],
        year=year,
        split="test",
        meta={"orig_index": 0},
    )


def make_unit(
    unit_id: str,
    text: str,
    *,
    doc_id: str = "mm-001",
    year: int = 2020,
    kind: str = "sentence",
    char_start: int = 0,
) -> Unit:
    return Unit(
        unit_id=unit_id,
        doc_id=doc_id,
        doc_type="minutes",
        doc_year=year,
        url="https://example.invalid/doc",
        unit_kind=kind,
        char_start=char_start,
        char_end=char_start + len(text),
        text=text,
    )


def write_units_jsonl(path: Path, units: list[Unit]) -> str:
    payload = "".join(json.dumps(u.to_dict(), ensure_ascii=False) + "\n" for u in units).encode("utf-8")
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


# ------------------------------------------------------------------ alignment


def test_align_exact_normalised_match_and_same_year_filter():
    clean = make_example("e-0", "Policy rates will remain restrictive for some time.", year=2020)
    same_other_year = make_unit(
        "u-0", "Policy rates will remain restrictive for some time.", doc_id="mm-009", year=2019
    )
    near = make_unit(
        "u-1",
        "policy rates will remain restrictive for some time.",
        doc_id="mm-002",
        year=2020,
        char_start=120,
    )
    row = align_example(clean, [same_other_year, near], 0.90, ignore_year=False)
    assert row.aligned is True and row.status == "aligned"
    assert row.doc_id == "mm-002" and row.unit_id == "u-1" and row.unit_kind == "sentence"
    assert row.similarity == 1.0
    assert row.cer == 0.0 and row.edits_ins == 0 and row.edits_del == 0 and row.edits_sub == 0
    clean_norm = normalize_for_matching(clean.text)
    assert row.clean_norm_len == len(clean_norm) == row.ext_norm_len
    assert row.ambiguous_candidates == 0 and row.year == 2020 and row.tau == 0.90
    assert row.best_doc_id is None and row.best_unit_id is None and row.year_fallback is False


def test_below_threshold_missing_keeps_best_similarity_and_reason():
    clean = make_example("e-1", "Labor market conditions have tightened substantially this year.", year=2020)
    far = make_unit("u-1", "Inflation has remained elevated in recent months.", doc_id="mm-001", year=2020)
    closer = make_unit(
        "u-2", "Labor market conditions have improved somewhat this year.", doc_id="mm-003", year=2020, char_start=40
    )
    row = align_example(clean, [far, closer], 0.95)
    assert row.aligned is False and row.status == "missing"
    assert row.reason == "below threshold"
    expected_best = max(
        fuzz.ratio(normalize_for_matching(clean.text), normalize_for_matching(u.text)) / 100.0 for u in (far, closer)
    )
    assert row.similarity == pytest.approx(expected_best)
    assert row.similarity < 0.95
    assert row.best_doc_id == "mm-003" and row.best_unit_id == "u-2"
    assert row.doc_id is None and row.unit_id is None and row.unit_kind is None
    assert row.cer is None and row.edits_ins is None and row.edits_del is None and row.edits_sub is None
    assert row.ext_norm_len is None and row.clean_norm_len == len(normalize_for_matching(clean.text))
    assert row.ambiguous_candidates == 0


def test_missing_reasons_no_candidate_and_failure_precedence():
    clean = make_example("e-2", "Synthetic sentence about rates.", year=2022)
    other_year = make_unit("u-1", "Synthetic sentence about rates.", year=2020)
    row = align_example(clean, [other_year], 0.90, ignore_year=False)
    assert row.status == "missing" and row.reason == "no candidate" and row.similarity == 0.0
    assert row.best_doc_id is None

    row_fetch = align_example(
        clean, [other_year], 0.90, failures={2022: {"fetch": 2, "parse": 0}}, ignore_year=False
    )
    assert row_fetch.reason == "fetch failure"

    row_parse = align_example(
        clean, [other_year], 0.90, failures={2022: {"fetch": 1, "parse": 1}}, ignore_year=False
    )
    assert row_parse.reason == "parse failure"  # parse failure takes precedence over fetch failure

    # When a same-year candidate exists but is below threshold, the reason is below threshold.
    weak = make_unit("u-2", "Completely unrelated synthetic wording here.", year=2022)
    row_weak = align_example(
        clean, [weak], 0.90, failures={2022: {"fetch": 3, "parse": 0}}, ignore_year=False
    )
    assert row_weak.reason == "below threshold"


def test_tie_break_order_similarity_exact_kind_doc_char():
    clean = make_example("e-3", "Rates stayed unchanged.", year=2020)

    # Exact normalised matches in a clause and a sentence: sentence wins over clause.
    clause = make_unit("u-1", "Rates stayed unchanged", doc_id="mm-001", kind="clause", year=2020)
    sentence = make_unit("u-2", "rates stayed unchanged.", doc_id="sp-0001", kind="sentence", year=2020)
    row = align_example(clean, [clause, sentence], 0.90)
    assert row.unit_id == "u-2" and row.unit_kind == "sentence"
    assert row.ambiguous_candidates == 1

    # Same similarity, same kind: lower doc_id wins; 3 eligible -> 2 ambiguous.
    s_b = make_unit("u-b", "Rates stayed unchanged.", doc_id="mm-002", year=2020)
    s_a = make_unit("u-a", "Rates stayed unchanged.", doc_id="mm-001", year=2020)
    s_c = make_unit("u-c", "Rates stayed unchanged.", doc_id="sp-0005", year=2020)
    row2 = align_example(clean, [s_c, s_b, s_a], 0.90)
    assert row2.unit_id == "u-a" and row2.doc_id == "mm-001"
    assert row2.ambiguous_candidates == 2

    # Same doc_id, same kind, same similarity: lower char_start wins.
    later = make_unit("u-late", "Rates stayed unchanged.", doc_id="mm-001", char_start=50, year=2020)
    earlier = make_unit("u-early", "Rates stayed unchanged.", doc_id="mm-001", char_start=10, year=2020)
    row3 = align_example(clean, [later, earlier], 0.90)
    assert row3.unit_id == "u-early"

    # Similarity dominates kind: an exact clause beats a less-similar sentence.
    near_sentence = make_unit(
        "u-near", "Rates stayed mostly unchanged today.", doc_id="mm-001", kind="sentence", year=2020
    )
    exact_clause = make_unit("u-clause", "Rates stayed unchanged.", doc_id="mm-002", kind="clause", year=2020)
    row4 = align_example(clean, [near_sentence, exact_clause], 0.60)
    assert row4.similarity == 1.0 and row4.unit_id == "u-clause" and row4.unit_kind == "clause"
    assert row4.ambiguous_candidates == 1


def test_duplicate_clean_sentences_keep_distinct_ids_and_order():
    text = "Inflation has remained elevated in recent months."
    ex_a = make_example("e-2", text, year=2020)
    ex_b = make_example("e-0", "Synthetic unrelated wording about growth.", year=2020)
    ex_c = make_example("e-1", text, year=2020)
    unit = make_unit("u-1", text, year=2020)
    rows = align_examples([ex_a, ex_b, ex_c], [unit], 0.90)
    assert [r.example_id for r in rows] == ["e-2", "e-0", "e-1"]
    assert rows[0].aligned and rows[2].aligned
    assert rows[0].unit_id == rows[2].unit_id == "u-1"
    assert rows[1].status == "missing"
    assert align_examples([], [unit], 0.90) == []


def test_ignore_year_searches_all_years_and_flags_fallback():
    clean = make_example("e-0", "Policy rates will remain restrictive for some time.", year=2020)
    unit = make_unit("u-0", "Policy rates will remain restrictive for some time.", year=2019)
    same_year_row = align_example(clean, [unit], 0.90, ignore_year=False)
    assert same_year_row.status == "missing" and same_year_row.reason == "no candidate"
    row = align_example(clean, [unit], 0.90)  # all-years pool is the library default
    assert row.aligned is True and row.unit_id == "u-0"
    assert row.year == 2020 and row.year_fallback is True
    same_year_unit = make_unit("u-1", "Policy rates will remain restrictive for some time.", year=2020)
    same = align_example(clean, [same_year_unit], 0.90)
    assert same.aligned is True and same.year_fallback is False
    rows = align_examples([clean], [unit], 0.90)
    assert rows[0].to_dict() == row.to_dict()
    sweep = threshold_sweep([clean], [unit], [0.80, 0.90, 0.95])
    assert all(sweep[t][0].aligned for t in (0.80, 0.90, 0.95))


def test_threshold_sweep_matches_independent_runs_and_counts_monotonic():
    examples = [
        make_example("e-0", "Policy rates will remain restrictive for some time.", year=2020),
        make_example("e-1", "Policy rates will probably remain restrictive for a long time.", year=2020),
        make_example("e-2", "Completely different synthetic sentence about banking supervision.", year=2020),
    ]
    units = [
        make_unit("u-0", "Policy rates will remain restrictive for some time.", doc_id="mm-001", year=2020),
        make_unit("u-1", "Policy rates will likely remain restrictive for a long time.", doc_id="mm-002", year=2020),
    ]
    taus = [0.80, 0.90, 0.95]
    sweep = threshold_sweep(examples, units, taus)
    assert list(sweep.keys()) == taus
    for tau in taus:
        independent = align_examples(examples, units, tau)
        assert [r.to_dict() for r in sweep[tau]] == [r.to_dict() for r in independent]
    counts = {tau: sum(1 for r in sweep[tau] if r.aligned) for tau in taus}
    assert counts[0.95] <= counts[0.90] <= counts[0.80]
    assert counts[0.80] >= 1 and counts[0.95] >= 1
    summary = sweep_summary(sweep)
    assert list(summary.keys()) == ["0.80", "0.90", "0.95"]
    for key, tau in zip(summary, taus, strict=True):
        assert summary[key]["tau"] == pytest.approx(tau)
        assert summary[key]["n"] == 3
        assert summary[key]["aligned"] == counts[tau]
    with pytest.raises(ValueError):
        threshold_sweep(examples, units, [])
    with pytest.raises(ValueError):
        threshold_sweep(examples, units, [0.9, 0.9])
    with pytest.raises(ValueError):
        align_examples(examples, units, 1.5)


def test_cer_and_edit_counts_hand_checked():
    # Insertion: "policy rates remain high" -> "policy rates remain very high": 5 inserted chars.
    ex_ins = make_example("e-0", "Policy rates remain high.", year=2020)
    u_ins = make_unit("u-0", "Policy rates remain very high.", year=2020)
    row_ins = align_example(ex_ins, [u_ins], 0.80)
    clean_norm = "policy rates remain high"
    ext_norm = "policy rates remain very high"
    assert row_ins.aligned
    assert (row_ins.edits_ins, row_ins.edits_del, row_ins.edits_sub) == (5, 0, 0)
    assert row_ins.cer == pytest.approx(5 / len(ext_norm))
    assert row_ins.clean_norm_len == len(clean_norm) and row_ins.ext_norm_len == len(ext_norm)

    # Substitutions: "rates rise" -> "rates fall": 4 substitutions, CER 4/10.
    ex_sub = make_example("e-1", "Rates rise.", year=2020)
    u_sub = make_unit("u-1", "Rates fall.", year=2020)
    row_sub = align_example(ex_sub, [u_sub], 0.50)
    assert row_sub.aligned
    assert (row_sub.edits_ins, row_sub.edits_del, row_sub.edits_sub) == (0, 0, 4)
    assert row_sub.cer == pytest.approx(0.4)


def test_alignment_csv_roundtrip_and_determinism(tmp_path):
    clean = make_example("e-0", "Policy rates remain high.", year=2020)
    missing = make_example("e-1", "Synthetic sentence without any source.", year=2021)
    rows = align_examples(
        [clean, missing], [make_unit("u-0", "Policy rates remain high.", year=2020)], 0.90
    )
    texts = {
        "e-0": {"clean_text": clean.text, "extracted_text": "Policy rates remain high."},
        "e-1": {"clean_text": missing.text, "extracted_text": None},
    }
    p1 = tmp_path / "a1.csv"
    p2 = tmp_path / "sub" / "a2.csv"
    write_alignment_csv(rows, p1, include_text=True, text_lookup=texts)
    write_alignment_csv(rows, p2, include_text=True, text_lookup=texts)
    assert p1.read_bytes() == p2.read_bytes()
    with p1.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        first = next(reader)
    assert tuple(header) == ALIGNMENT_COLUMNS + ("clean_text", "extracted_text")
    assert len(first) == len(header)
    assert header.index("aligned") < len(ALIGNMENT_COLUMNS)

    loaded = read_alignment_csv(p1)
    assert isinstance(loaded, list)
    assert [r.to_dict() for r in loaded] == [r.to_dict() for r in rows]
    loaded2, texts2 = read_alignment_csv(p1, with_text=True)
    assert len(loaded2) == 2
    assert texts2["e-0"]["clean_text"] == clean.text
    assert texts2["e-0"]["extracted_text"] == "Policy rates remain high."
    assert texts2["e-1"]["extracted_text"] is None

    no_text = tmp_path / "no_text.csv"
    write_alignment_csv(rows, no_text, include_text=False)
    with no_text.open("r", encoding="utf-8", newline="") as fh:
        header2 = next(csv.reader(fh))
    assert tuple(header2) == ALIGNMENT_COLUMNS
    assert read_alignment_csv(no_text)[0].unit_id == "u-0"

    with pytest.raises(FileNotFoundError):
        read_alignment_csv(tmp_path / "missing.csv")
    bad = tmp_path / "bad.csv"
    bad.write_text("foo,bar\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing columns"):
        read_alignment_csv(bad)


def test_year_fallback_and_summaries():
    unit = make_unit("u-0", "Synthetic sentence about rates.", year=2020)
    ex_none = make_example("e-0", "Synthetic sentence about rates.", year=None)
    row = align_example(ex_none, [unit], 0.90)
    assert row.aligned and row.year_fallback is True and row.year is None
    row_no_year_miss = align_example(ex_none, [make_unit("u-9", "Other text entirely.", year=2020)], 0.90)
    assert row_no_year_miss.status == "missing" and row_no_year_miss.reason == "below threshold"
    assert row_no_year_miss.year_fallback is True

    rows = [
        AlignmentRow(
            example_id="e-0", year=2020, status="aligned", reason="matched", doc_id="mm-001", unit_id="u-0",
            unit_kind="sentence", similarity=1.0, aligned=True, tau=0.90, ambiguous_candidates=2,
            cer=0.0, edits_ins=0, edits_del=0, edits_sub=0, clean_norm_len=20, ext_norm_len=20,
        ),
        AlignmentRow(
            example_id="e-1", year=2020, status="aligned", reason="matched", doc_id="mm-002", unit_id="u-1",
            unit_kind="clause", similarity=0.92, aligned=True, tau=0.90, ambiguous_candidates=1,
            cer=0.2, edits_ins=1, edits_del=0, edits_sub=3, clean_norm_len=20, ext_norm_len=22,
        ),
        AlignmentRow(
            example_id="e-2", year=2021, status="missing", reason="below threshold", doc_id=None, unit_id=None,
            unit_kind=None, similarity=0.40, aligned=False, tau=0.90, ambiguous_candidates=0,
            cer=None, edits_ins=None, edits_del=None, edits_sub=None, clean_norm_len=18, ext_norm_len=None,
            best_doc_id="sp-0001", best_unit_id="u-7",
        ),
        AlignmentRow(
            example_id="e-3", year=2022, status="missing", reason="no candidate", doc_id=None, unit_id=None,
            unit_kind=None, similarity=0.0, aligned=False, tau=0.90, ambiguous_candidates=0,
            cer=None, edits_ins=None, edits_del=None, edits_sub=None, clean_norm_len=18, ext_norm_len=None,
        ),
    ]
    summary = summarize_alignment(rows, tau=0.90)
    assert summary["n"] == 4 and summary["aligned"] == 2 and summary["missing"] == 2
    assert summary["recovery"] == pytest.approx(0.5)
    assert summary["recovery_ci95"] == list(wilson_ci(2, 4))
    assert summary["cer"] == {"mean": pytest.approx(0.1), "median": pytest.approx(0.1), "p90": pytest.approx(0.18)}
    assert summary["cer_n"] == 2
    assert summary["ambiguous_total"] == 3
    assert summary["missing_reasons"] == {"below threshold": 1, "no candidate": 1}
    assert summary["tau"] == 0.90

    all_missing = [r for r in rows if not r.aligned]
    miss_summary = summarize_alignment(all_missing)
    assert miss_summary["cer"] == {"mean": None, "median": None, "p90": None} and miss_summary["cer_n"] == 0
    with pytest.raises(ValueError):
        summarize_alignment([])


def test_load_parsed_units_manifest_failures_and_fallback(tmp_path):
    parsed = tmp_path / "parsed"
    parsed.mkdir()
    u1 = make_unit("mm-001-s-0001", "First synthetic sentence.", doc_id="mm-001", year=2020, char_start=0)
    u2 = make_unit("mm-001-s-0002", "Second synthetic sentence.", doc_id="mm-001", year=2020, char_start=30)
    u3 = make_unit("sp-0001-s-0001", "A speech sentence.", doc_id="sp-0001", year=2021)
    sha1 = write_units_jsonl(parsed / "mm-001.jsonl", [u1, u2])
    sha3 = write_units_jsonl(parsed / "sp-0001.jsonl", [u3])
    manifest = {
        "schema_version": "1.0",
        "parser_ver": "fedparse-1.0",
        "docs": [
            {"doc_id": "mm-001", "doc_year": 2020, "units_file": "mm-001.jsonl", "units_sha256": sha1},
            {"doc_id": "sp-0001", "doc_year": 2021, "units_file": "sp-0001.jsonl", "units_sha256": sha3},
            {"doc_id": "mm-002", "doc_year": 2020, "units_file": "mm-002.jsonl", "units_sha256": "0" * 64},
        ],
        "failures": {
            "fetch": [{"doc_id": "sp-0002", "url": "https://example.invalid", "status": "failed"}],
            "parse": [{"doc_id": "mm-002", "doc_year": 2020, "url": "https://example.invalid"}],
        },
    }
    (parsed / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    units, failures = load_parsed_units(parsed)
    assert [u.unit_id for u in units] == ["mm-001-s-0001", "mm-001-s-0002", "sp-0001-s-0001"]
    # mm-002 missing units file (+1 parse), manifest parse failure (+1 parse); sp-0002 has no year -> ignored.
    assert failures == {2020: {"fetch": 0, "parse": 2}}

    # Checksum mismatch counts as a parse failure for that doc's year.
    manifest["docs"][1]["units_sha256"] = "f" * 64
    (parsed / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    units2, failures2 = load_parsed_units(parsed)
    assert [u.unit_id for u in units2] == ["mm-001-s-0001", "mm-001-s-0002"]
    assert failures2[2021] == {"fetch": 0, "parse": 1}

    # No manifest: scan JSONL files directly.
    bare = tmp_path / "bare_parsed"
    bare.mkdir()
    write_units_jsonl(bare / "mm-001.jsonl", [u1, u2])
    units3, failures3 = load_parsed_units(bare)
    assert len(units3) == 2 and failures3 == {}

    with pytest.raises(FileNotFoundError):
        load_parsed_units(tmp_path / "does_not_exist")


# ---------------------------------------------------------------------- audit


def _synthetic_rows(n_aligned: int = 80, n_missing: int = 15, tau: float = 0.90) -> list[AlignmentRow]:
    rows: list[AlignmentRow] = []
    for i in range(n_aligned):
        rows.append(
            AlignmentRow(
                example_id=f"e-{i:04d}",
                year=2020,
                status="aligned",
                reason="matched",
                doc_id="mm-001",
                unit_id=f"u-{i:04d}",
                unit_kind="sentence",
                similarity=1.0 - i * 0.005,
                aligned=True,
                tau=tau,
                ambiguous_candidates=0,
                cer=0.05,
                edits_ins=0,
                edits_del=0,
                edits_sub=1,
                clean_norm_len=40,
                ext_norm_len=40,
            )
        )
    for j in range(n_missing):
        rows.append(
            AlignmentRow(
                example_id=f"m-{j:04d}",
                year=2021,
                status="missing",
                reason="below threshold" if j % 2 == 0 else "no candidate",
                doc_id=None,
                unit_id=None,
                unit_kind=None,
                similarity=0.2 if j % 2 == 0 else 0.0,
                aligned=False,
                tau=tau,
                ambiguous_candidates=0,
                cer=None,
                edits_ins=None,
                edits_del=None,
                edits_sub=None,
                clean_norm_len=40,
                ext_norm_len=None,
            )
        )
    return rows


def test_draw_audit_samples_sizes_determinism_and_low_flag():
    rows = _synthetic_rows(80, 15)
    seq = list(reversed(rows))  # order must not matter
    texts = {
        r.example_id: {"clean_text": f"clean {r.example_id}", "extracted_text": f"ext {r.example_id}"}
        for r in rows
    }
    s1 = draw_audit_samples(seq, seed=20261219, text_by_example=texts)
    s2 = draw_audit_samples(rows, seed=20261219, text_by_example=texts)
    assert s1 == s2
    a_ids = [item["example_id"] for item in s1["A"]]
    b_ids = [item["example_id"] for item in s1["B"]]
    m_ids = [item["example_id"] for item in s1["missing"]]
    assert len(a_ids) == 50 and len(set(a_ids)) == 50
    assert all(i.startswith("e-") for i in a_ids)
    assert len(b_ids) == 20 and len(set(b_ids)) == 20
    assert all(i.startswith("e-") for i in b_ids)
    assert not (set(a_ids) & set(b_ids))
    # B = the 20 lowest-similarity aligned rows not already in A.
    remaining = [r for r in rows if r.aligned and r.example_id not in set(a_ids)]
    expected_b = [r.example_id for r in sorted(remaining, key=lambda r: (r.similarity, r.example_id))[:20]]
    assert b_ids == expected_b
    assert len(m_ids) == 10 and len(set(m_ids)) == 10
    assert all(i.startswith("m-") for i in m_ids)
    assert s1["A"][0]["clean_text"] == f"clean {a_ids[0]}"
    assert s1["A"][0]["extracted_text"] == f"ext {a_ids[0]}"
    assert all(item["sample"] == "B" for item in s1["B"])
    assert all(item["sample"] == "missing" for item in s1["missing"])

    s3 = draw_audit_samples(rows, seed=20261220)
    assert [i["example_id"] for i in s3["A"]] != a_ids

    small = draw_audit_samples(rows[:5] + rows[-3:], seed=20261219)
    assert len(small["A"]) == 5 and small["B"] == [] and len(small["missing"]) == 3
    with pytest.raises(ValueError):
        draw_audit_samples([])


def _fill_worksheet(path: Path, answers: dict[str, str]) -> None:
    with path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
        fieldnames = list(rows[0].keys())
    for row in rows:
        key = (row["sample"], row["example_id"])
        if key in answers:
            row["confirmed"] = answers[key]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def test_audit_worksheet_roundtrip_and_precision(tmp_path):
    rows = _synthetic_rows(80, 15)
    texts = {
        r.example_id: {"clean_text": f"clean {r.example_id}", "extracted_text": f"ext {r.example_id}"}
        for r in rows
    }
    samples = draw_audit_samples(rows, seed=20261219, text_by_example=texts)
    ws = tmp_path / "audit_worksheet.csv"
    write_audit_worksheet(ws, samples, texts)
    with ws.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert tuple(reader.fieldnames or []) == AUDIT_COLUMNS
        raw = list(reader)
    assert len(raw) == 50 + 20 + 10
    assert all(r["confirmed"] == "" and r["note"] == "" for r in raw)
    by_tag = {}
    for r in raw:
        by_tag[r["sample"]] = by_tag.get(r["sample"], 0) + 1
    assert by_tag == {"A": 50, "B": 20, "missing": 10}
    first_a = next(r for r in raw if r["sample"] == "A")
    assert first_a["clean_text"].startswith("clean ") and first_a["extracted_text"].startswith("ext ")
    assert first_a["doc_id"] == "mm-001" and first_a["unit_id"].startswith("u-")

    # Unfilled sample A rows raise; partial fill raises too.
    with pytest.raises(ValueError, match="needs confirmed"):
        score_audit_worksheet(ws)

    answers = {("A", item["example_id"]): ("yes" if i < 45 else "no") for i, item in enumerate(samples["A"])}
    _fill_worksheet(ws, answers)
    summary = score_audit_worksheet(ws, alignment_rows=rows)
    assert summary["n"] == 50 and summary["confirmed"] == 45
    assert summary["precision"] == pytest.approx(0.9)
    assert summary["ci95"] == list(wilson_ci(45, 50))
    assert summary["low_similarity_flagged"] == 20 and summary["missing_checked"] == 10

    # Tampering a doc_id breaks the join; dropping a pair from alignment rows breaks it too.
    with ws.open("r", encoding="utf-8", newline="") as fh:
        raw_rows = list(csv.DictReader(fh))
    raw_rows[0]["doc_id"] = "mm-999"
    tampered = tmp_path / "tampered.csv"
    with tampered.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=AUDIT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(raw_rows)
    with pytest.raises(ValueError, match="doc_id mismatch"):
        score_audit_worksheet(tampered, alignment_rows=rows)
    with pytest.raises(ValueError, match="not in alignment rows"):
        score_audit_worksheet(ws, alignment_rows=rows[:10])

    # Invalid answer value raises; unknown sample tag raises; missing file raises.
    bad_answer = tmp_path / "bad_answer.csv"
    bad_answer.write_text(
        "sample,example_id,confirmed\nA,e-0000,maybe\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="yes or no"):
        score_audit_worksheet(bad_answer)
    bad_tag = tmp_path / "bad_tag.csv"
    bad_tag.write_text("sample,example_id,confirmed\nZ,e-0000,yes\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown sample tag"):
        score_audit_worksheet(bad_tag)
    with pytest.raises(FileNotFoundError):
        score_audit_worksheet(tmp_path / "nope.csv")


def test_score_audit_join_detects_misaligned_missing_row(tmp_path):
    rows = _synthetic_rows(4, 2)
    samples = draw_audit_samples(rows, seed=20261219, n_primary=3, n_low=1, n_missing=1)
    ws = tmp_path / "ws.csv"
    write_audit_worksheet(ws, samples)
    with ws.open("r", encoding="utf-8", newline="") as fh:
        raw = list(csv.DictReader(fh))
    for r in raw:
        if r["sample"] == "A":
            r["confirmed"] = "yes"
    # Mark an aligned row as sample "missing" -> join must refuse.
    for r in raw:
        if r["sample"] == "missing":
            r["example_id"] = samples["A"][0]["example_id"]
            break
    bad = tmp_path / "ws_bad.csv"
    with bad.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=AUDIT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(raw)
    with pytest.raises(ValueError, match="aligned|duplicate"):
        score_audit_worksheet(bad, alignment_rows=rows)


# ------------------------------------------------------------------------ CLI


def _load_run_part_b():
    spec = importlib.util.spec_from_file_location("run_part_b", ROOT / "scripts" / "run_part_b.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_run_part_b_cli_help():
    script = ROOT / "scripts" / "run_part_b.py"
    assert script.is_file()
    for extra in ([], ["align"], ["audit-score"], ["evaluate"]):
        proc = subprocess.run(
            [sys.executable, str(script), *extra, "--help"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stderr
    proc = subprocess.run([sys.executable, str(script), "--help"], cwd=str(ROOT), capture_output=True, text=True)
    assert "align" in proc.stdout and "audit-score" in proc.stdout and "evaluate" in proc.stdout


def test_align_cli_end_to_end_synthetic(tmp_path, capsys):
    mod = _load_run_part_b()
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    rows_csv = [
        "index,sentence,year,label,orig_index",
        '1,"Synthetic sentence one about policy rates.",2020,0,10',
        '2,"Synthetic sentence two about inflation.",2021,1,11',
        '3,"Synthetic sentence three about growth.",2022,2,12',
    ]
    (data_dir / "test.csv").write_text("\n".join(rows_csv) + "\n", encoding="utf-8")

    parsed = tmp_path / "parsed"
    parsed.mkdir()
    u1 = make_unit(
        "mm-001-s-0001", "Synthetic sentence one about policy rates.", doc_id="mm-001", year=2020
    )
    u2 = make_unit(
        "sp-0001-s-0001",
        "synthetic sentence two about inflation.",
        doc_id="sp-0001",
        year=2021,
        kind="sentence",
    )
    sha1 = write_units_jsonl(parsed / "mm-001.jsonl", [u1])
    sha2 = write_units_jsonl(parsed / "sp-0001.jsonl", [u2])
    manifest = {
        "schema_version": "1.0",
        "parser_ver": "fedparse-1.0",
        "docs": [
            {"doc_id": "mm-001", "doc_year": 2020, "units_file": "mm-001.jsonl", "units_sha256": sha1},
            {"doc_id": "sp-0001", "doc_year": 2021, "units_file": "sp-0001.jsonl", "units_sha256": sha2},
        ],
        "failures": {"fetch": [], "parse": []},
    }
    (parsed / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    out_dir = tmp_path / "out"
    audit_dir = tmp_path / "audit"
    common_argv = [
        "align",
        "--data-dir", str(data_dir),
        "--parsed-dir", str(parsed),
        "--master-dir", str(tmp_path / "no_master"),
        "--config", str(ROOT / "configs" / "parser.yaml"),
        "--audit-pairs", "5",
        "--audit-low", "5",
        "--audit-missing", "5",
    ]
    argv = [
        *common_argv,
        "--candidate-pool", "same-year",
        "--out-dir", str(out_dir),
        "--audit-dir", str(audit_dir),
    ]
    assert mod.main(argv) == 0
    stdout = capsys.readouterr().out
    assert "aligned=2 missing=1" in stdout
    assert "Synthetic sentence one" not in stdout  # never print sentence text
    assert "AlignmentRow" not in stdout

    alignment_path = out_dir / "alignment.csv"
    first_bytes = alignment_path.read_bytes()
    assert mod.main(argv) == 0
    capsys.readouterr()
    assert alignment_path.read_bytes() == first_bytes  # deterministic CSV

    loaded_rows, texts = read_alignment_csv(alignment_path, with_text=True)
    assert [r.example_id for r in loaded_rows] == [
        "fomc-944601-test-0000",
        "fomc-944601-test-0001",
        "fomc-944601-test-0002",
    ]
    assert [r.status for r in loaded_rows] == ["aligned", "aligned", "missing"]
    assert loaded_rows[2].reason == "no candidate"
    assert loaded_rows[0].unit_id == "mm-001-s-0001" and loaded_rows[1].unit_id == "sp-0001-s-0001"
    assert texts["fomc-944601-test-0000"]["clean_text"] == "Synthetic sentence one about policy rates."
    assert texts["fomc-944601-test-0000"]["extracted_text"] == "Synthetic sentence one about policy rates."
    assert texts["fomc-944601-test-0002"]["extracted_text"] is None

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["primary"]["n"] == 3 and summary["primary"]["aligned"] == 2
    assert summary["primary"]["missing"] == 1 and summary["primary"]["recovery"] == pytest.approx(2 / 3)
    assert summary["primary"]["missing_reasons"] == {"no candidate": 1}
    assert summary["parser_ver"] == "fedparse-1.0" and summary["tau_primary"] == 0.90
    assert set(summary["sweep"]) == {"0.80", "0.90", "0.95"}
    assert summary["sweep"]["0.90"]["aligned"] == 2
    assert summary["candidate_pool"] == "same-year" and "same_year_diagnostic" not in summary
    assert "Synthetic sentence" not in (out_dir / "summary.json").read_text(encoding="utf-8")

    # Protocol default from configs/parser.yaml: search all years; same-year is a diagnostic.
    out_all = tmp_path / "out_all"
    audit_all = tmp_path / "audit_all"
    assert mod.main([*common_argv, "--out-dir", str(out_all), "--audit-dir", str(audit_all)]) == 0
    capsys.readouterr()
    summary_all = json.loads((out_all / "summary.json").read_text(encoding="utf-8"))
    assert summary_all["candidate_pool"] == "all"
    assert summary_all["primary"]["aligned"] == 2 and summary_all["primary"]["missing"] == 1
    assert summary_all["primary"]["missing_reasons"] == {"below threshold": 1}
    assert summary_all["same_year_diagnostic"]["missing_reasons"] == {"no candidate": 1}
    assert "Synthetic sentence" not in (out_all / "summary.json").read_text(encoding="utf-8")

    worksheet = audit_dir / "audit_worksheet.csv"
    assert worksheet.is_file()
    with worksheet.open("r", encoding="utf-8", newline="") as fh:
        ws_rows = list(csv.DictReader(fh))
    assert [r["sample"] for r in ws_rows] == ["A", "A", "missing"]
    assert {r["example_id"] for r in ws_rows if r["sample"] == "A"} == {
        "fomc-944601-test-0000",
        "fomc-944601-test-0001",
    }
    assert [r["example_id"] for r in ws_rows if r["sample"] == "missing"] == ["fomc-944601-test-0002"]

    # Fill sample A and score with the alignment join via the audit-score command.
    for r in ws_rows:
        if r["sample"] == "A":
            r["confirmed"] = "yes" if r["example_id"].endswith("0000") else "no"
    with worksheet.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=AUDIT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(ws_rows)
    audit_out = tmp_path / "audit_summary.json"
    score_argv = [
        "audit-score",
        "--worksheet", str(worksheet),
        "--alignment", str(alignment_path),
        "--out", str(audit_out),
    ]
    assert mod.main(score_argv) == 0
    capsys.readouterr()
    audit_summary = json.loads(audit_out.read_text(encoding="utf-8"))
    assert audit_summary["n"] == 2 and audit_summary["confirmed"] == 1
    assert audit_summary["precision"] == pytest.approx(0.5)
    assert audit_summary["ci95"] == list(wilson_ci(1, 2))
    assert audit_summary["missing_checked"] == 1 and audit_summary["low_similarity_flagged"] == 0


def test_align_cli_refuses_missing_parsed_dir(tmp_path, capsys):
    mod = _load_run_part_b()
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "test.csv").write_text(
        "index,sentence,year,label,orig_index\n1,\"Synthetic row.\",2020,0,1\n", encoding="utf-8"
    )
    code = mod.main(
        [
            "align",
            "--data-dir", str(data_dir),
            "--parsed-dir", str(tmp_path / "missing_parsed"),
            "--out-dir", str(tmp_path / "out"),
            "--audit-dir", str(tmp_path / "audit"),
        ]
    )
    assert code == 2
    assert "error:" in capsys.readouterr().err


# ------------------------------------------------------------------ Part B pipeline


class _PipelineFakeLLM:
    """Minimal offline LLM adapter for the Part B evaluate pipeline test."""

    kind = "llm"
    adapter_version = "1.0"

    def __init__(self, slot: str, model_id: str, label: int = 2):
        from runners.base import DecodeParams

        self.slot = slot
        self.model_id = model_id
        self.model_revision = "a" * 40
        self.tokenizer_revision = self.model_revision
        self.quantisation = "bf16"
        self.decode_params = DecodeParams()
        self.retry_transient = False
        self.label = label
        self.calls = 0

    def prepare(self) -> None:
        pass

    def close(self) -> None:
        pass

    def infer(self, prompt_text, *, label_tokens, decode):
        from runners.base import RawOutput

        self.calls += 1
        return RawOutput(
            raw_text="neutral",
            parsed_label=self.label,
            parsed=True,
            input_tokens=1,
            output_tokens=1,
            cost_usd=0.0,
            latency_ms=1,
            meta={},
        )


def _small_partb_setup(tmp_path):
    """Synthetic data + parsed units + CLI alignment; returns paths for pipeline tests."""
    mod = _load_run_part_b()
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    rows_csv = [
        "index,sentence,year,label,orig_index",
        '1,"Synthetic sentence one about policy rates.",2020,0,10',
        '2,"Synthetic sentence two about inflation.",2021,1,11',
        '3,"Synthetic sentence three about growth.",2022,2,12',
    ]
    (data_dir / "test.csv").write_text("\n".join(rows_csv) + "\n", encoding="utf-8")
    parsed = tmp_path / "parsed"
    parsed.mkdir()
    u1 = make_unit("mm-001-s-0001", "Synthetic sentence one about policy rates.", doc_id="mm-001", year=2020)
    u2 = make_unit(
        "sp-0001-s-0001", "synthetic sentence two about inflation.", doc_id="sp-0001", year=2021
    )
    sha1 = write_units_jsonl(parsed / "mm-001.jsonl", [u1])
    sha2 = write_units_jsonl(parsed / "sp-0001.jsonl", [u2])
    manifest = {
        "schema_version": "1.0",
        "parser_ver": "fedparse-1.0",
        "docs": [
            {"doc_id": "mm-001", "doc_year": 2020, "units_file": "mm-001.jsonl", "units_sha256": sha1},
            {"doc_id": "sp-0001", "doc_year": 2021, "units_file": "sp-0001.jsonl", "units_sha256": sha2},
        ],
        "failures": {"fetch": [], "parse": []},
    }
    (parsed / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    partb_dir = tmp_path / "runs" / "partb"
    audit_dir = tmp_path / "audit"
    argv = [
        "align",
        "--data-dir", str(data_dir),
        "--parsed-dir", str(parsed),
        "--master-dir", str(tmp_path / "no_master"),
        "--config", str(ROOT / "configs" / "parser.yaml"),
        "--out-dir", str(partb_dir),
        "--audit-dir", str(audit_dir),
        "--audit-pairs", "5",
        "--audit-low", "5",
        "--audit-missing", "5",
    ]
    assert mod.main(argv) == 0
    return mod, data_dir, parsed, partb_dir, audit_dir


def _write_clean_predictions(path: Path, slot: str, predictions: list[int]) -> Path:
    rows = []
    for i, pred in enumerate(predictions):
        gold = i
        rows.append(
            {
                "run_id": "clean",
                "slot": slot,
                "config_id": "cfg-cef9e7ea",
                "example_id": f"fomc-944601-test-{i:04d}",
                "gold_label": gold,
                "predicted_label": pred,
                "parsed": True,
                "correct": pred == gold,
            }
        )
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _fake_render_fn():
    import hashlib
    from types import SimpleNamespace

    def render_fn(config, sentence):
        text = f"PROMPT {sentence}"
        return SimpleNamespace(
            config_id="cfg-cef9e7ea",
            text=text,
            prompt_hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
            label_tokens={"hawkish": 1, "dovish": 0, "neutral": 2},
        )

    return render_fn


def test_partb_pipeline_align_audit_evaluate_feeds_report_loaders(tmp_path, capsys, monkeypatch):
    import report.build as rb
    import runners.registry as registry
    from report.tables import _t6b_threshold_sweep

    mod, data_dir, parsed, partb_dir, audit_dir = _small_partb_setup(tmp_path)
    capsys.readouterr()

    # Fill every sample A row as confirmed and score through the CLI default schema.
    worksheet = audit_dir / "audit_worksheet.csv"
    with worksheet.open("r", encoding="utf-8", newline="") as fh:
        ws_rows = list(csv.DictReader(fh))
    for row in ws_rows:
        if row["sample"] == "A":
            row["confirmed"] = "yes"
    with worksheet.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=AUDIT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(ws_rows)
    audit_out = partb_dir / "audit.json"
    assert mod.main(
        [
            "audit-score",
            "--worksheet", str(worksheet),
            "--alignment", str(partb_dir / "alignment.csv"),
            "--out", str(audit_out),
        ]
    ) == 0
    capsys.readouterr()
    audit = rb.load_audit_json(audit_out)
    assert audit["n"] == 2 and audit["confirmed"] == 2 and audit["precision"] == 1.0

    clean_l1 = _write_clean_predictions(tmp_path / "clean_L1.jsonl", "L1", [0, 1, 2])
    clean_l3 = _write_clean_predictions(tmp_path / "clean_L3.jsonl", "L3", [0, 1, 2])
    created: list[_PipelineFakeLLM] = []

    def fake_build_adapter(entry, **kwargs):
        adapter = _PipelineFakeLLM(entry["slot"], str(entry["model_id"]))
        created.append(adapter)
        return adapter

    monkeypatch.setattr(registry, "build_adapter", fake_build_adapter)
    monkeypatch.setattr(mod, "_make_render_fn", lambda configs, task, configs_dir: _fake_render_fn())

    runs_dir = tmp_path / "runs"
    eval_out = tmp_path / "partb_eval.json"
    eval_argv = [
        "evaluate",
        "--alignment", str(partb_dir / "alignment.csv"),
        "--data-dir", str(data_dir),
        "--parsed-dir", str(parsed),
        "--master-dir", str(tmp_path / "no_master"),
        "--parser-config", str(ROOT / "configs" / "parser.yaml"),
        "--runs-dir", str(runs_dir),
        "--cache", str(tmp_path / "cache.sqlite"),
        "--configs-dir", str(ROOT / "configs"),
        "--models", str(ROOT / "configs" / "models.yaml"),
        "--prices", str(ROOT / "configs" / "prices.yaml"),
        "--slots", "L1,L3",
        "--clean-predictions", f"L1={clean_l1}",
        "--clean-predictions", f"L3={clean_l3}",
        "--run-id-prefix", "20261218T000000Z",
        "--eval-out", str(eval_out),
    ]
    assert mod.main(eval_argv) == 0
    stdout = capsys.readouterr().out
    assert "L1:" in stdout and "L3:" in stdout and "thresholds:" in stdout
    assert len(created) == 2 and all(a.calls == 2 for a in created)  # 2 aligned examples per slot

    # Report loaders accept the real producer outputs (alignment + audit + thresholds).
    inputs = rb.load_part_b_inputs(partb_dir)
    assert len(inputs["alignment_rows"]) == 3
    assert inputs["audit"]["n"] == 2
    thresholds = inputs["thresholds"]
    assert set(thresholds) == {"0.80", "0.90", "0.95"}
    for tau_key in ("0.80", "0.90", "0.95"):
        entry = thresholds[tau_key]
        assert entry["n"] == 3 and entry["aligned"] == 2 and entry["missing"] == 1
        assert entry["recovery"] == pytest.approx(2 / 3)
        assert set(entry["classifiers"]) == {"L1", "L3"}
        for clf in entry["classifiers"].values():
            assert clf["identity_ok"] is True and clf["missing"] == 1
    headers, rows = _t6b_threshold_sweep({"part_b": {"n": 3, "thresholds": thresholds}})
    assert "classifier" in headers and len(rows) == 6
    assert {r[6] for r in rows} == {"L1", "L3"}
    assert all(r[10] != "" for r in rows)  # delta_pp present, no blank fallback rows

    # Extracted manifests record the full split size while calling aligned rows only.
    for slot in ("L1", "L3"):
        manifest_path = runs_dir / f"20261218T000000Z_partb_{slot}_base" / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["dataset"]["n"] == 3
        assert manifest["counts"]["planned"] == 2 and manifest["counts"]["missing"] == 0
    eval_doc = json.loads(eval_out.read_text(encoding="utf-8"))
    assert set(eval_doc["classifiers"]) == {"L1", "L3"}
    assert eval_doc["classifiers"]["L1"]["identity_ok"] is True


def test_evaluate_preflight_refuses_missing_clean_predictions_before_inference(tmp_path, capsys, monkeypatch):
    import runners.registry as registry

    mod, data_dir, parsed, partb_dir, _audit_dir = _small_partb_setup(tmp_path)
    capsys.readouterr()
    built: list[str] = []

    def fake_build_adapter(entry, **kwargs):
        built.append(str(entry.get("slot")))
        raise AssertionError("adapter must not be built before clean-prediction preflight")

    monkeypatch.setattr(registry, "build_adapter", fake_build_adapter)
    monkeypatch.setattr(mod, "_make_render_fn", lambda configs, task, configs_dir: _fake_render_fn())
    empty_clean = tmp_path / "empty_clean"
    empty_clean.mkdir()
    runs_dir = tmp_path / "runs_empty"
    runs_dir.mkdir()
    rc = mod.main(
        [
            "evaluate",
            "--alignment", str(partb_dir / "alignment.csv"),
            "--data-dir", str(data_dir),
            "--parsed-dir", str(parsed),
            "--master-dir", str(tmp_path / "no_master"),
            "--parser-config", str(ROOT / "configs" / "parser.yaml"),
            "--runs-dir", str(runs_dir),
            "--clean-runs-dir", str(empty_clean),
            "--cache", str(tmp_path / "cache.sqlite"),
            "--configs-dir", str(ROOT / "configs"),
            "--models", str(ROOT / "configs" / "models.yaml"),
            "--prices", str(ROOT / "configs" / "prices.yaml"),
            "--slots", "L1",
        ]
    )
    stderr = capsys.readouterr().err
    assert rc == 1 and "no complete clean Part A predictions" in stderr
    assert built == []
    assert list(runs_dir.iterdir()) == []

    # A clean file missing an example is also refused before any adapter call.
    partial = _write_clean_predictions(tmp_path / "clean_partial.jsonl", "L1", [0, 1])
    partial.write_text(partial.read_text(encoding="utf-8").splitlines()[0] + "\n", encoding="utf-8")
    rc2 = mod.main(
        [
            "evaluate",
            "--alignment", str(partb_dir / "alignment.csv"),
            "--data-dir", str(data_dir),
            "--parsed-dir", str(parsed),
            "--master-dir", str(tmp_path / "no_master"),
            "--parser-config", str(ROOT / "configs" / "parser.yaml"),
            "--runs-dir", str(runs_dir),
            "--cache", str(tmp_path / "cache.sqlite"),
            "--configs-dir", str(ROOT / "configs"),
            "--models", str(ROOT / "configs" / "models.yaml"),
            "--prices", str(ROOT / "configs" / "prices.yaml"),
            "--slots", "L1",
            "--clean-predictions", f"L1={partial}",
        ]
    )
    stderr2 = capsys.readouterr().err
    assert rc2 == 1 and "lack" in stderr2
    assert built == []
    assert list(runs_dir.iterdir()) == []
