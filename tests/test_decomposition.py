"""Offline tests for Part B paired decomposition (T18) and audit join (T22).

Synthetic predictions and synthetic sentences only: no dataset sentences, no
real Federal Reserve text, no network.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from attribute.align import (  # noqa: E402
    AlignmentRow,
    align_examples,
    draw_audit_samples,
    read_alignment_csv,
    score_audit_worksheet,
    write_alignment_csv,
    write_audit_worksheet,
)
from attribute.evaluate_pair import (  # noqa: E402
    Decomposition,
    build_extracted_examples,
    evaluate_all,
    evaluate_pair,
    predictions_to_map,
)
from attribute.parse_fed import Unit  # noqa: E402
from report.metrics import normalize_for_matching  # noqa: E402
from report.stats import exact_mcnemar, wilson_ci  # noqa: E402
from tasks.base import Example  # noqa: E402

REQUIRED_DECOMPOSITION_KEYS = {
    "n",
    "missing",
    "missing_clean_right",
    "missing_clean_wrong",
    "e_clean",
    "e2e",
    "delta",
    "flips_right_to_wrong",
    "flips_wrong_to_right",
    "net_flips",
    "identity_ok",
    "recovery",
}


def _rows(aligned_flags: list[bool]) -> list[AlignmentRow]:
    out: list[AlignmentRow] = []
    for i, aligned in enumerate(aligned_flags):
        out.append(
            AlignmentRow(
                example_id=f"e-{i}",
                year=2020,
                status="aligned" if aligned else "missing",
                reason="matched" if aligned else "below threshold",
                doc_id="mm-001" if aligned else None,
                unit_id=f"u-{i}" if aligned else None,
                unit_kind="sentence" if aligned else None,
                similarity=1.0 if aligned else 0.4,
                aligned=aligned,
                tau=0.90,
                ambiguous_candidates=0,
                cer=0.0 if aligned else None,
                edits_ins=0 if aligned else None,
                edits_del=0 if aligned else None,
                edits_sub=0 if aligned else None,
                clean_norm_len=20,
                ext_norm_len=20 if aligned else None,
            )
        )
    return out


def _records(gold: list[int], pred: list[int | None]) -> dict[str, dict[str, object]]:
    return {
        f"e-{i}": {"gold_label": gold[i], "predicted_label": pred[i]} for i in range(len(gold))
    }


# -------------------------------------------------------------------- T18


def test_decomposition_identity_exact_with_mixed_missing_and_flips():
    gold = [0, 1, 2, 0, 1, 2, 0, 1]
    clean = [0, 1, 0, 0, 0, 0, 0, 1]
    # e0 stay right; e1 right->wrong (b); e2 wrong->right (c); e3 right->wrong (b);
    # e4 stay wrong; e5 missing & clean-wrong; e6 missing & clean-right (clean=0 gold=0);
    # e7 right -> unparsed None (b).
    clean[6] = 0
    extracted = [0, 2, 2, 1, 0, 0, 0, None]
    flags = [True, True, True, True, True, False, False, True]
    rows = _rows(flags)
    decomp = evaluate_pair(_records(gold, clean), _records(gold, extracted), rows, 8)

    assert isinstance(decomp, Decomposition)
    assert decomp.n == 8 and decomp.aligned == 6 and decomp.missing == 2
    assert decomp.missing_clean_right == 1 and decomp.missing_clean_wrong == 1
    assert decomp.e_clean == pytest.approx(3 / 8)
    assert decomp.e2e == pytest.approx(6 / 8)
    assert decomp.delta == pytest.approx(3 / 8) and decomp.delta_pp == pytest.approx(37.5)
    assert decomp.flips_right_to_wrong == 3 and decomp.flips_wrong_to_right == 1
    assert decomp.net_flips == 2
    # Exact identity: (missing_clean_right + net_flips) / n == delta; literal M/N form does not hold.
    assert decomp.identity_ok is True
    assert decomp.identity_shortcut_ok is False
    assert decomp.delta == pytest.approx((decomp.missing_clean_right + decomp.net_flips) / decomp.n)
    assert decomp.delta != pytest.approx((decomp.missing + decomp.net_flips) / decomp.n)

    # Aligned-only sensitivity: clean errors 2/6 (e2, e4); extracted errors 4/6 (e1, e3, e4, e7).
    assert decomp.aligned_only["n"] == 6
    assert decomp.aligned_only["delta_pp"] == pytest.approx((4 / 6 - 2 / 6) * 100)
    assert decomp.aligned_only_delta_pp == pytest.approx(100 / 3)
    # McNemar aligned-only, A=clean, B=extracted: b = clean wrong & ext right = 1 (e2);
    # c = clean right & ext wrong = 3 (e1, e3, e7).
    assert decomp.mcnemar_aligned == {"b": 1, "c": 3, "p": pytest.approx(exact_mcnemar(1, 3))}
    assert decomp.mcnemar_aligned["p"] == pytest.approx(0.625)
    assert decomp.recovery == pytest.approx(6 / 8)
    assert decomp.recovery_ci95 == list(wilson_ci(6, 8))
    assert len(decomp.delta_ci95) == 2 and decomp.delta_ci95[0] <= decomp.delta_ci95[1]

    d = decomp.to_dict()
    assert REQUIRED_DECOMPOSITION_KEYS <= set(d)
    assert json.loads(json.dumps(d))["n"] == 8  # JSON-serialisable plain types


def test_identity_shortcut_ok_when_all_missing_are_clean_right():
    gold = [0, 1, 2, 0]
    clean = [0, 1, 2, 0]
    extracted = [1, 1, None, None]
    flags = [True, True, False, False]
    decomp = evaluate_pair(_records(gold, clean), _records(gold, extracted), _rows(flags), 4)
    assert decomp.missing == 2 and decomp.missing_clean_right == 2 and decomp.missing_clean_wrong == 0
    assert decomp.flips_right_to_wrong == 1 and decomp.flips_wrong_to_right == 0 and decomp.net_flips == 1
    assert decomp.e_clean == 0.0
    assert decomp.e2e == pytest.approx(3 / 4)
    assert decomp.delta == pytest.approx(3 / 4)
    assert decomp.identity_ok is True and decomp.identity_shortcut_ok is True


def test_missing_counts_as_error_regardless_of_extracted_prediction():
    flags = [True, False]
    rows = _rows(flags)
    base = {
        "e-0": {"gold_label": 0, "predicted_label": 0},
        "e-1": {"gold_label": 1, "predicted_label": 1},
    }
    # Case 1: missing example has no extracted prediction.
    d1 = evaluate_pair(base, {"e-0": {"gold_label": 0, "predicted_label": 0}}, rows, 2)
    # Case 2: missing example has a "correct" extracted prediction -> still counted as an error.
    with_missing_pred = {
        "e-0": {"gold_label": 0, "predicted_label": 0},
        "e-1": {"gold_label": 1, "predicted_label": 1},
    }
    d2 = evaluate_pair(base, with_missing_pred, rows, 2)
    assert d1.to_dict() == d2.to_dict()
    assert d1.missing == 1 and d1.missing_clean_right == 1
    assert d1.e_clean == 0.0 and d1.e2e == pytest.approx(0.5) and d1.delta == pytest.approx(0.5)
    assert d1.flips_right_to_wrong == 0 and d1.flips_wrong_to_right == 0
    assert d1.identity_ok is True


def test_unparsed_predictions_count_as_wrong_on_both_sides():
    gold = [0, 1]
    clean = [None, 1]
    extracted = [0, None]
    decomp = evaluate_pair(_records(gold, clean), _records(gold, extracted), _rows([True, True]), 2)
    assert decomp.e_clean == pytest.approx(0.5) and decomp.e2e == pytest.approx(0.5)
    assert decomp.flips_right_to_wrong == 1 and decomp.flips_wrong_to_right == 1 and decomp.net_flips == 0
    assert decomp.delta == pytest.approx(0.0) and decomp.identity_ok is True
    # Unparsed flag in a prediction record forces None even if a stale label is present.
    parsed_false = _records(gold, [0, 1])
    parsed_false["e-1"] = {"gold_label": 1, "predicted_label": 2, "parsed": False}
    decomp2 = evaluate_pair(_records(gold, clean), parsed_false, _rows([True, True]), 2)
    assert decomp2.e2e == pytest.approx(0.5)  # e1 unparsed -> wrong; e0 right


def test_evaluate_pair_plain_labels_with_gold_mapping_and_sequence():
    rows = [
        {"example_id": "e-0", "status": "aligned"},
        {"example_id": "e-1", "status": "missing"},
    ]
    clean = {"e-0": 0, "e-1": 1}
    extracted = {"e-0": 1}
    gold_map = {"e-0": 0, "e-1": 1}
    decomp = evaluate_pair(clean, extracted, rows, 2, gold=gold_map)
    assert decomp.n == 2 and decomp.missing == 1 and decomp.missing_clean_right == 1
    assert decomp.e_clean == 0.0 and decomp.e2e == pytest.approx(1.0)
    assert decomp.flips_right_to_wrong == 1 and decomp.net_flips == 1
    assert decomp.identity_ok is True
    assert decomp.aligned_only_delta_pp == pytest.approx(100.0)
    decomp_seq = evaluate_pair(clean, extracted, rows, 2, gold=[0, 1])
    assert decomp_seq.to_dict() == decomp.to_dict()


def test_evaluate_pair_validation_and_missing_extracted_record():
    rows = _rows([True, True])
    gold = [0, 1]
    clean = _records(gold, [0, 1])
    # Aligned example without an extracted record counts as wrong (not dropped, not an error).
    decomp = evaluate_pair(clean, {"e-0": {"gold_label": 0, "predicted_label": 0}}, rows, 2)
    assert decomp.e2e == pytest.approx(0.5) and decomp.flips_right_to_wrong == 1
    assert decomp.identity_ok is True

    with pytest.raises(ValueError, match="length"):
        evaluate_pair(clean, clean, rows, 3)
    with pytest.raises(ValueError, match="duplicate"):
        evaluate_pair(clean, clean, [_rows([True])[0], _rows([True])[0]], 2)
    with pytest.raises(ValueError, match="clean predictions are missing"):
        evaluate_pair({"e-0": clean["e-0"]}, clean, rows, 2)
    with pytest.raises(ValueError, match="gold label mismatch"):
        bad_ext = {"e-0": {"gold_label": 2, "predicted_label": 0}, "e-1": {"gold_label": 1, "predicted_label": 1}}
        evaluate_pair(clean, bad_ext, rows, 2)
    with pytest.raises(ValueError):
        evaluate_pair(clean, clean, rows, 0)
    with pytest.raises(ValueError, match="gold"):
        evaluate_pair({"e-0": 0, "e-1": 1}, clean, rows, 2)
    with pytest.raises(ValueError, match="predicted_label"):
        evaluate_pair({"e-0": {"gold_label": 0}, "e-1": clean["e-1"]}, clean, rows, 2)


def test_evaluate_all_per_slot_and_never_pooled():
    gold = [0, 1, 2, 0]
    flags = [True, True, False, True]
    rows = _rows(flags)
    clean_l1 = _records(gold, [0, 1, 2, 0])
    ext_l1 = _records(gold, [0, 0, 2, 1])  # 2 flips
    clean_a0 = _records(gold, [2, 2, 2, 2])  # 3 clean errors
    ext_a0 = _records(gold, [0, 2, 2, 0])  # e0/e3 fixed, e1 still wrong, e2 missing
    out = evaluate_all(
        {"L1": clean_l1, "A0": clean_a0}, {"L1": ext_l1, "A0": ext_a0}, rows, 4
    )
    assert list(out.keys()) == ["L1", "A0"]
    assert out["L1"].e_clean == 0.0
    assert out["L1"].e2e == pytest.approx((1 + 2) / 4)  # one missing + two flipped
    assert out["A0"].e_clean == pytest.approx(3 / 4) and out["A0"].e2e == pytest.approx(2 / 4)
    assert out["A0"].delta == pytest.approx(-1 / 4)
    assert out["L1"].identity_ok and out["A0"].identity_ok
    # The pooled error rate would differ from each per-slot value; nothing pools here.
    assert out["L1"].e2e != pytest.approx(out["A0"].e2e)
    with pytest.raises(ValueError, match="missing slots"):
        evaluate_all({"L1": clean_l1, "A0": clean_a0}, {"L1": ext_l1}, rows, 4)
    with pytest.raises(ValueError, match="without clean"):
        evaluate_all({"L1": clean_l1}, {"L1": ext_l1, "A0": ext_a0}, rows, 4)
    with pytest.raises(ValueError):
        evaluate_all({}, {}, rows, 4)


# -------------------------------------------------------- extracted examples


def _example(example_id: str, text: str, year: int = 2020, label: int = 0, index: int = 0) -> Example:
    names = {0: "dovish", 1: "hawkish", 2: "neutral"}
    return Example(
        example_id=example_id,
        index=index,
        text=text,
        label=label,
        label_name=names[label],
        year=year,
        split="test",
        meta={"orig_index": index + 50},
    )


def _unit(unit_id: str, text: str, doc_id: str = "mm-001", year: int = 2020) -> Unit:
    return Unit(
        unit_id=unit_id,
        doc_id=doc_id,
        doc_type="minutes",
        doc_year=year,
        url="https://example.invalid/doc",
        unit_kind="sentence",
        char_start=0,
        char_end=len(text),
        text=text,
    )


def test_build_extracted_examples_uses_raw_unit_text_and_keeps_metadata():
    examples = [
        _example("e-0", "clean synthetic one.", year=2020, label=0, index=0),
        _example("e-1", "clean synthetic two.", year=2021, label=1, index=1),
        _example("e-2", "clean synthetic three.", year=2022, label=2, index=2),
    ]
    rows = [
        AlignmentRow(
            example_id="e-0", year=2020, status="aligned", reason="matched", doc_id="mm-001", unit_id="u-1",
            unit_kind="sentence", similarity=1.0, aligned=True, tau=0.90, ambiguous_candidates=0,
            cer=0.01, edits_ins=0, edits_del=0, edits_sub=1, clean_norm_len=20, ext_norm_len=20,
        ),
        AlignmentRow(
            example_id="e-1", year=2021, status="missing", reason="no candidate", doc_id=None, unit_id=None,
            unit_kind=None, similarity=0.0, aligned=False, tau=0.90, ambiguous_candidates=0,
            cer=None, edits_ins=None, edits_del=None, edits_sub=None, clean_norm_len=20, ext_norm_len=None,
        ),
        AlignmentRow(
            example_id="e-2", year=2022, status="aligned", reason="matched", doc_id="sp-0001", unit_id="u-2",
            unit_kind="clause", similarity=0.93, aligned=True, tau=0.90, ambiguous_candidates=1,
            cer=0.07, edits_ins=1, edits_del=1, edits_sub=1, clean_norm_len=20, ext_norm_len=21,
        ),
    ]
    raw_one = "  Rate  CUT discussion — unchanged wording.  "
    raw_two = "CHANGED wording, but stance held."
    units_by_id = {"u-1": _unit("u-1", raw_one), "u-2": _unit("u-2", raw_two, doc_id="sp-0001", year=2022)}
    built = build_extracted_examples(examples, rows, units_by_id)
    assert [e.example_id for e in built] == ["e-0", "e-2"]  # missing e-1 excluded
    assert built[0].text == raw_one and built[1].text == raw_two
    # Raw text, not normalised for matching: casing and spacing are preserved.
    assert built[0].text != normalize_for_matching(raw_one)
    assert built[0].label == 0 and built[0].label_name == "dovish" and built[0].year == 2020
    assert built[0].index == 0 and built[0].meta == {"orig_index": 50}
    assert built[1].label == 2 and built[1].year == 2022 and built[1].meta == {"orig_index": 52}
    assert built[0] is not examples[0]

    # text_by_example fallback (e.g. texts read back from the gitignored alignment CSV).
    texts_map = {"e-0": {"clean_text": "x", "extracted_text": raw_one}, "e-2": raw_two}
    built2 = build_extracted_examples(examples, rows, None, text_by_example=texts_map)
    assert [e.text for e in built2] == [raw_one, raw_two]

    with pytest.raises(ValueError, match="either units_by_id or text_by_example"):
        build_extracted_examples(examples, rows, None)
    with pytest.raises(ValueError, match="not found in parsed units"):
        build_extracted_examples(examples, rows, {"u-2": units_by_id["u-2"]})
    with pytest.raises(ValueError, match="not in examples list"):
        build_extracted_examples(examples[:2], rows, units_by_id)
    with pytest.raises(ValueError, match="empty extracted text"):
        build_extracted_examples(examples, rows, {"u-1": _unit("u-1", "   "), "u-2": units_by_id["u-2"]})
    dup_rows = [rows[0], rows[0]]
    with pytest.raises(ValueError, match="duplicate aligned"):
        build_extracted_examples(examples, dup_rows, units_by_id)


def test_build_extracted_examples_from_alignment_csv_roundtrip(tmp_path):
    examples = [
        _example("e-0", "Synthetic clean sentence about policy rates.", year=2020, index=0),
        _example("e-1", "Synthetic clean sentence with no source.", year=2021, index=1),
    ]
    raw_extracted = "  synthetic CLEAN sentence about policy rates!  "
    units = [_unit("u-1", raw_extracted)]
    rows = align_examples(examples, units, 0.90)
    texts = {
        "e-0": {"clean_text": examples[0].text, "extracted_text": raw_extracted},
        "e-1": {"clean_text": examples[1].text, "extracted_text": None},
    }
    path = tmp_path / "alignment.csv"
    write_alignment_csv(rows, path, include_text=True, text_lookup=texts)
    loaded, loaded_texts = read_alignment_csv(path, with_text=True)
    text_map = {
        r.example_id: loaded_texts[r.example_id]["extracted_text"]
        for r in loaded
        if r.aligned and loaded_texts[r.example_id]["extracted_text"] is not None
    }
    built = build_extracted_examples(examples, loaded, text_by_example=text_map)
    assert len(built) == 1 and built[0].example_id == "e-0"
    assert built[0].text == raw_extracted


# ------------------------------------------------------------- prediction IO


def test_predictions_to_map_filters_and_unparsed(tmp_path):
    path = tmp_path / "predictions.jsonl"
    rows = [
        {
            "run_id": "r1", "example_id": "e-1", "slot": "L1", "config_id": "cfg-cef9e7ea",
            "parsed": True, "predicted_label": 1, "gold_label": 1, "raw_output": "hawkish",
        },
        {
            "run_id": "r1", "example_id": "e-0", "slot": "L1", "config_id": "cfg-cef9e7ea",
            "parsed": False, "predicted_label": 2, "gold_label": 0, "raw_output": "???",
        },
        {
            "run_id": "r1", "example_id": "e-2", "slot": "L1", "config_id": "cfg-other",
            "parsed": True, "predicted_label": 0, "gold_label": 0, "raw_output": "dovish",
        },
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    plain = predictions_to_map(path, slot="L1", config_id="cfg-cef9e7ea")
    # Unparsed row (parsed false) is None even when a stale predicted_label is present.
    assert plain == {"e-1": 1, "e-0": None}
    with_gold = predictions_to_map(path, slot="L1", config_id="cfg-cef9e7ea", with_gold=True)
    assert with_gold["e-1"] == {"gold_label": 1, "predicted_label": 1}
    assert with_gold["e-0"] == {"gold_label": 0, "predicted_label": None}

    mixed = tmp_path / "mixed.jsonl"
    mixed.write_text(
        json.dumps(rows[0]) + "\n" + json.dumps({**rows[0], "slot": "A0", "example_id": "e-9"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="mix slots"):
        predictions_to_map(mixed)

    dup = tmp_path / "dup.jsonl"
    dup.write_text(json.dumps(rows[0]) + "\n" + json.dumps(rows[0]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        predictions_to_map(dup, slot="L1")

    with pytest.raises(ValueError, match="no prediction rows"):
        predictions_to_map(path, slot="A0")
    with pytest.raises(FileNotFoundError):
        predictions_to_map(tmp_path / "nope.jsonl")


def test_predictions_to_map_feeds_evaluate_pair(tmp_path):
    clean_path = tmp_path / "clean.jsonl"
    clean_rows = [
        {
            "example_id": "e-0", "slot": "L1", "config_id": "cfg-cef9e7ea",
            "parsed": True, "predicted_label": 0, "gold_label": 0,
        },
        {
            "example_id": "e-1", "slot": "L1", "config_id": "cfg-cef9e7ea",
            "parsed": True, "predicted_label": 1, "gold_label": 1,
        },
    ]
    clean_path.write_text("".join(json.dumps(r) + "\n" for r in clean_rows), encoding="utf-8")
    ext_path = tmp_path / "ext.jsonl"
    ext_rows = [
        {
            "example_id": "e-0", "slot": "L1", "config_id": "cfg-cef9e7ea",
            "parsed": True, "predicted_label": 2, "gold_label": 0,
        },
    ]
    ext_path.write_text("".join(json.dumps(r) + "\n" for r in ext_rows), encoding="utf-8")
    rows = _rows([True, False])
    decomp = evaluate_pair(
        predictions_to_map(clean_path, slot="L1", config_id="cfg-cef9e7ea", with_gold=True),
        predictions_to_map(ext_path, slot="L1", with_gold=True),
        rows,
        2,
    )
    assert decomp.missing == 1 and decomp.missing_clean_right == 1
    assert decomp.flips_right_to_wrong == 1
    assert decomp.e_clean == 0.0 and decomp.e2e == pytest.approx(1.0)
    assert decomp.identity_ok is True


# ----------------------------------------------------------- T22 audit join


def test_t22_audit_worksheet_joins_alignment_csv_and_precision(tmp_path):
    examples = [
        _example("e-0", "Synthetic sentence A about policy rates.", year=2020, index=0),
        _example("e-1", "Synthetic sentence B about inflation.", year=2020, index=1),
        _example("e-2", "Synthetic sentence C about nothing at all.", year=2021, index=2),
    ]
    units = [
        _unit("u-1", "Synthetic sentence A about policy rates.", doc_id="mm-001", year=2020),
        _unit("u-2", "Synthetic sentence B about inflation trends.", doc_id="mm-002", year=2020),
    ]
    rows = align_examples(examples, units, 0.90)
    assert [r.status for r in rows] == ["aligned", "aligned", "missing"]
    texts = {
        "e-0": {"clean_text": examples[0].text, "extracted_text": units[0].text},
        "e-1": {"clean_text": examples[1].text, "extracted_text": units[1].text},
        "e-2": {"clean_text": examples[2].text, "extracted_text": None},
    }
    alignment_path = tmp_path / "alignment.csv"
    write_alignment_csv(rows, alignment_path, include_text=True, text_lookup=texts)
    samples = draw_audit_samples(rows, seed=20261219, n_primary=2, n_low=1, n_missing=1, text_by_example=texts)
    ws = tmp_path / "audit_worksheet.csv"
    write_audit_worksheet(ws, samples, texts)

    with ws.open("r", encoding="utf-8", newline="") as fh:
        ws_rows = list(csv.DictReader(fh))
        fieldnames = list(ws_rows[0].keys())
    assert {r["example_id"] for r in ws_rows if r["sample"] == "A"} == {"e-0", "e-1"}
    assert [r["example_id"] for r in ws_rows if r["sample"] == "missing"] == ["e-2"]
    # Sample B is empty here because both aligned rows are already in sample A.
    assert [r for r in ws_rows if r["sample"] == "B"] == []
    for r in ws_rows:
        if r["sample"] == "A":
            r["confirmed"] = "yes" if r["example_id"] == "e-0" else "no"
            r["note"] = "" if r["example_id"] == "e-0" else "different span"
    with ws.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(ws_rows)

    loaded_rows = read_alignment_csv(alignment_path)
    summary = score_audit_worksheet(ws, alignment_rows=loaded_rows)
    assert summary["n_sampled"] == 2 and summary["confirmed"] == 1
    assert summary["precision"] == pytest.approx(0.5)
    assert summary["ci95"] == list(wilson_ci(1, 2))
    assert summary["missing_checked"] == 1 and summary["low_similarity_flagged"] == 0
