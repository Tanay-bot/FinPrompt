"""Known-answer tests for report.metrics and report.stats (T13–T15, W2).

Synthetic predictions only: no dataset text, no network, no GPU. All expected
numbers are hand-computed in the comments beside each assertion.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from report import build as rb  # noqa: E402
from report import figures, metrics, stats, tables  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures"
FIXTURE_INPUTS = FIXTURES / "report_inputs"

# --------------------------------------------------------------------- stats


def test_wilson_ci_known_values_and_guards():
    # 8/10 with z = 1.96: centre = (0.8 + 0.19208)/1.38416 = 0.71674;
    # half-width = 1.96*sqrt(0.016 + 0.009604)/1.38416 = 0.22658 -> [0.4902, 0.9433]
    lo, hi = stats.wilson_ci(8, 10)
    assert lo == pytest.approx(0.4902, abs=1e-3)
    assert hi == pytest.approx(0.9433, abs=1e-3)
    assert 0.0 <= lo < hi <= 1.0

    lo0, hi0 = stats.wilson_ci(0, 10)
    assert lo0 == 0.0 and hi0 > 0.0
    lo1, hi1 = stats.wilson_ci(10, 10)
    assert hi1 == 1.0 and lo1 < 1.0

    with pytest.raises(ValueError):
        stats.wilson_ci(1, 0)
    with pytest.raises(ValueError):
        stats.wilson_ci(11, 10)
    with pytest.raises(ValueError):
        stats.wilson_ci(-1, 10)
    with pytest.raises(ValueError):
        stats.wilson_ci(True, 10)


def test_exact_mcnemar_known_values():
    # b = c = 0 -> p = 1.0
    assert stats.exact_mcnemar(0, 0) == 1.0
    # b=1, c=9: n_d=10, tail = C(10,0)+C(10,1) = 11, p = 2*11/1024 = 0.021484375
    assert stats.exact_mcnemar(1, 9) == pytest.approx(22 / 1024, abs=1e-15)
    assert stats.exact_mcnemar(9, 1) == pytest.approx(22 / 1024, abs=1e-15)
    # b=0, c=5: tail = 1, p = 2/32 = 0.0625
    assert stats.exact_mcnemar(0, 5) == pytest.approx(0.0625, abs=1e-15)
    # b=c=5: tail = sum_{k=0..5} C(10,k) = 638; 2*638/1024 = 1.246 -> capped at 1.0
    assert stats.exact_mcnemar(5, 5) == 1.0
    # b=2, c=1: n_d=3, tail = C(3,0)+C(3,1) = 4, p = 2*4/8 = 1.0
    assert stats.exact_mcnemar(2, 1) == 1.0
    with pytest.raises(ValueError):
        stats.exact_mcnemar(-1, 2)
    with pytest.raises(ValueError):
        stats.exact_mcnemar(1.5, 2)  # type: ignore[arg-type]


def test_holm_bonferroni_worked_example():
    # p = [0.01, 0.04, 0.03, 0.005], m = 4
    # sorted: 0.005 (x4 = 0.02), 0.01 (x3 = 0.03), 0.03 (x2 = 0.06), 0.04 (x1 = 0.04)
    # cumulative max: 0.02, 0.03, 0.06, 0.06 -> adjusted [0.03, 0.06, 0.06, 0.02]
    res = stats.holm_bonferroni([0.01, 0.04, 0.03, 0.005], alpha=0.05)
    assert [r["p_raw"] for r in res] == [0.01, 0.04, 0.03, 0.005]
    assert [r["p_adj"] for r in res] == pytest.approx([0.03, 0.06, 0.06, 0.02], abs=1e-12)
    assert [r["reject"] for r in res] == [True, False, False, True]
    assert stats.holm_bonferroni([]) == []
    assert stats.holm_bonferroni([1.0, 1.0]) == [
        {"p_raw": 1.0, "p_adj": 1.0, "reject": False},
        {"p_raw": 1.0, "p_adj": 1.0, "reject": False},
    ]
    with pytest.raises(ValueError):
        stats.holm_bonferroni([0.01, 1.2])
    with pytest.raises(ValueError):
        stats.holm_bonferroni([0.01], alpha=0.0)


def test_bootstrap_indices_deterministic_and_paired():
    idx = stats.bootstrap_indices(7, n_resamples=50, seed=20261218)
    assert idx.shape == (50, 7)
    assert np.issubdtype(idx.dtype, np.integer)
    assert idx.min() >= 0 and idx.max() < 7
    again = stats.bootstrap_indices(7, n_resamples=50, seed=20261218)
    assert np.array_equal(idx, again)
    other = stats.bootstrap_indices(7, n_resamples=50, seed=20261219)
    assert not np.array_equal(idx, other)
    with pytest.raises(ValueError):
        stats.bootstrap_indices(0)
    with pytest.raises(ValueError):
        stats.bootstrap_indices(5, n_resamples=0)
    # validate_indices rejects malformed matrices
    with pytest.raises(ValueError):
        stats.validate_indices([1, 2, 3], 3)
    with pytest.raises(ValueError):
        stats.validate_indices([[0, 1]], 3)
    with pytest.raises(ValueError):
        stats.validate_indices([[True, False]], 2)
    with pytest.raises(ValueError):
        stats.validate_indices([[0, 5]], 3)


def test_percentile_ci_and_bootstrap_helpers():
    assert stats.percentile_ci(range(101)) == pytest.approx((2.5, 97.5), abs=1e-12)
    assert stats.percentile_ci([5.0]) == (5.0, 5.0)
    with pytest.raises(ValueError):
        stats.percentile_ci([])
    with pytest.raises(ValueError):
        stats.percentile_ci([1.0], level=0.0)

    idx = stats.bootstrap_indices(10, n_resamples=200, seed=20261218)
    # Two perfectly separated configs: spread is 100 pp in every resample.
    mat = [[1] * 10, [0] * 10]
    assert stats.bootstrap_spread_ci(mat, idx) == (100.0, 100.0)
    # Two identical configs: spread is 0 pp in every resample.
    mat_same = [[1, 0, 1, 0, 1, 0, 1, 0, 1, 0], [1, 0, 1, 0, 1, 0, 1, 0, 1, 0]]
    assert stats.bootstrap_spread_ci(mat_same, idx) == (0.0, 0.0)
    # Single config: spread is 0 by construction.
    assert stats.bootstrap_spread_ci([[1, 0, 1]], stats.bootstrap_indices(3)) == (0.0, 0.0)

    # Constant error difference in every resample: perfect clean vs all-wrong extracted -> 100 pp;
    # identical clean/extracted error vectors -> 0 pp.
    clean_perfect = [0] * 10
    ext_all_wrong = [1] * 10
    assert stats.bootstrap_delta_ci(clean_perfect, ext_all_wrong, idx) == (100.0, 100.0)
    assert stats.bootstrap_delta_ci(clean_perfect, clean_perfect, idx) == (0.0, 0.0)
    # Determinism with a mixed case.
    clean_mix = [0, 0, 1, 0, 0, 0, 1, 0, 0, 0]
    ext_mix = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0]
    ci_a = stats.bootstrap_delta_ci(clean_mix, ext_mix, idx)
    ci_b = stats.bootstrap_delta_ci(clean_mix, ext_mix, idx)
    assert ci_a == ci_b
    assert -100.0 <= ci_a[0] <= ci_a[1] <= 100.0
    # Default 10,000-resample index matrix is deterministic.
    default_idx = stats.bootstrap_indices(10)
    assert default_idx.shape == (10_000, 10)

    mean_ci = stats.bootstrap_mean_ci([1.0, 2.0, 3.0, 4.0], stats.bootstrap_indices(4, 100))
    assert mean_ci[0] <= 2.5 <= mean_ci[1]
    with pytest.raises(ValueError):
        stats.bootstrap_delta_ci([0, 1], [0, 1, 0], idx)
    with pytest.raises(ValueError):
        stats.bootstrap_delta_ci([0, 2], [0, 1], stats.bootstrap_indices(2))


# ------------------------------------------------------------------ Part A (T13–T15)


def test_accuracy_and_unparsed_rules():
    # gold [0,1,2,1,0] vs [0,1,2,None,1]: correct rows 0,1,2 -> 3/5 = 0.6
    assert metrics.accuracy([0, 1, 2, 1, 0], [0, 1, 2, None, 1]) == pytest.approx(0.6)
    # Unparsed is always incorrect, even if gold is "neutral" (2).
    assert metrics.accuracy([2], [None]) == 0.0
    assert metrics.accuracy([0], [0]) == 1.0  # n = 1 works
    with pytest.raises(ValueError):
        metrics.accuracy([], [])
    with pytest.raises(ValueError):
        metrics.accuracy([0, 1], [0])
    with pytest.raises(ValueError):
        metrics.accuracy([3], [0])
    with pytest.raises(ValueError):
        metrics.accuracy([0], [True])


def test_per_class_prf_and_weighted_f1_known_answers():
    gold = [0, 0, 1, 1, 2]
    pred = [0, 1, 1, 2, 2]
    prf = metrics.per_class_prf(gold, pred)
    # class 0: TP 1, FP 0, FN 1, support 2 -> P 1, R 0.5, F1 2/3
    assert prf[0]["precision"] == pytest.approx(1.0)
    assert prf[0]["recall"] == pytest.approx(0.5)
    assert prf[0]["f1"] == pytest.approx(2 / 3)
    assert prf[0]["support"] == 2
    # class 1: TP 1, FP 1 (row 1), FN 1 (row 3), support 2 -> P 0.5, R 0.5, F1 0.5
    assert prf[1]["precision"] == pytest.approx(0.5)
    assert prf[1]["recall"] == pytest.approx(0.5)
    assert prf[1]["f1"] == pytest.approx(0.5)
    assert prf[1]["support"] == 2
    # class 2: TP 1, FP 1 (row 3), FN 0, support 1 -> P 0.5, R 1.0, F1 2/3
    assert prf[2]["precision"] == pytest.approx(0.5)
    assert prf[2]["recall"] == pytest.approx(1.0)
    assert prf[2]["f1"] == pytest.approx(2 / 3)
    assert prf[2]["support"] == 1
    # weighted = (2/5)(2/3) + (2/5)(0.5) + (1/5)(2/3) = (4+3+2)/15 = 0.6
    assert metrics.weighted_f1(gold, pred) == pytest.approx(0.6)

    # Unparsed prediction: gold=[0,1], pred=[None,1] -> class0 F1 0, class1 F1 1 -> weighted 0.5
    assert metrics.weighted_f1([0, 1], [None, 1]) == pytest.approx(0.5)
    assert metrics.per_class_prf([0, 1], [None, 1])[0]["f1"] == 0.0
    assert metrics.per_class_prf([0, 1], [None, 1])[1]["f1"] == 1.0
    # All unparsed -> 0.0
    assert metrics.weighted_f1([0, 1, 2], [None, None, None]) == 0.0

    # Single class: gold=[1,1,1], pred=[1,1,0] -> TP 2, FP 0, FN 1 -> F1 4/5 = 0.8
    single = metrics.per_class_prf([1, 1, 1], [1, 1, 0])
    assert single[1]["precision"] == pytest.approx(1.0)
    assert single[1]["recall"] == pytest.approx(2 / 3)
    assert single[1]["f1"] == pytest.approx(0.8)
    assert single[0]["support"] == 0 and single[0]["f1"] == 0.0
    assert metrics.weighted_f1([1, 1, 1], [1, 1, 0]) == pytest.approx(0.8)

    with pytest.raises(ValueError):
        metrics.per_class_prf([], [])
    with pytest.raises(ValueError):
        metrics.weighted_f1([0], [0, 1])


def test_spread_summary_ties_and_ci():
    gold = [0, 0, 0, 0]
    preds = {
        "a": [0, 0, 0, 0],  # 4/4
        "b": [0, 0, 1, 1],  # 2/4
        "c": [0, 0, 0, 0],  # 4/4 (tie with a)
        "d": [0, 1, 1, 1],  # 1/4
    }
    idx = stats.bootstrap_indices(4, n_resamples=500, seed=20261218)
    res = metrics.spread_summary(gold, preds, ["a", "b", "c", "d"], indices=idx)
    assert res["n"] == 4 and res["n_configs"] == 4
    assert res["best"]["config_id"] == "a"  # first in grid order among ties
    assert res["best"]["tie_count"] == 2 and res["best"]["tied_config_ids"] == ["a", "c"]
    assert res["best"]["accuracy"] == pytest.approx(1.0)
    assert res["worst"]["config_id"] == "d" and res["worst"]["tie_count"] == 1
    assert res["worst"]["accuracy"] == pytest.approx(0.25)
    assert res["spread_pp"] == pytest.approx(75.0)  # (1.0 - 0.25) * 100
    assert res["mean_accuracy"] == pytest.approx((1.0 + 0.5 + 1.0 + 0.25) / 4)  # 0.6875
    lo, hi = res["spread_ci95"]
    assert 0.0 <= lo <= hi <= 100.0
    # Deterministic for the same indices.
    assert metrics.spread_summary(gold, preds, ["a", "b", "c", "d"], indices=idx) == res

    # Single config: spread 0, CI [0, 0].
    one = metrics.spread_summary([0, 1], {"only": [0, 1]})
    assert one["spread_pp"] == 0.0 and one["spread_ci95"] == [0.0, 0.0]
    assert one["best"]["tie_count"] == 1

    table = metrics.accuracy_table([0, 0, 0, 0], {"x": [0, None, 0, 0]})
    assert table == [{"config_id": "x", "n": 4, "accuracy": 0.75, "correct": 3, "unparsed": 1}]
    with pytest.raises(ValueError):
        metrics.accuracy_table([0, 1], {})
    with pytest.raises(ValueError):
        metrics.spread_summary([0, 1], {"x": [0, 1]}, ["x", "y"])


def test_ofat_contrasts_mcnemar_and_holm():
    # Case 1: n=10, gold all 0. Base wrong at rows 0,1 (acc 0.8).
    # cfgA wrong only at row 2 (acc 0.9): delta +10 pp; b=2 (base wrong -> cfg right), c=1.
    # McNemar b=2,c=1 -> n_d=3, tail=1+3=4 -> p=1.0.
    gold10 = [0] * 10
    base10 = [1, 1, 0, 0, 0, 0, 0, 0, 0, 0]
    cfga10 = [0, 0, 1, 0, 0, 0, 0, 0, 0, 0]
    rows = metrics.ofat_contrasts(gold10, base10, [("separator", "pipe", "cfg-f003f2da", cfga10)])
    assert len(rows) == 1
    row = rows[0]
    assert row["delta_pp"] == pytest.approx(10.0)
    assert row["b"] == 2 and row["c"] == 1
    assert row["p_raw"] == pytest.approx(1.0)
    assert row["p_holm"] == pytest.approx(1.0) and row["reject_holm"] is False

    # Case 2: Holm family of m=2. n=20, gold all 0, base perfect (acc 1.0).
    # cfg1 wrong on 5 rows: delta -25 pp, b=0, c=5 -> p = 2/32 = 0.0625.
    # cfg2 wrong on 6 rows: delta -30 pp, b=0, c=6 -> p = 2/64 = 0.03125.
    # Holm (m=2): sorted raw [0.03125, 0.0625] -> adj: 0.0625, max(0.0625, 0.0625) = 0.0625.
    gold20 = [0] * 20
    base20 = [0] * 20
    cfg1 = [1] * 5 + [0] * 15
    cfg2 = [1] * 6 + [0] * 14
    fam = metrics.ofat_contrasts(
        gold20,
        base20,
        [
            {"factor": "separator", "level": "pipe", "config_id": "c1", "pred": cfg1},
            ("casing", "upper", "c2", cfg2),
        ],
        alpha=0.05,
    )
    assert fam[0]["delta_pp"] == pytest.approx(-25.0)
    assert fam[0]["p_raw"] == pytest.approx(0.0625)
    assert fam[1]["delta_pp"] == pytest.approx(-30.0)
    assert fam[1]["p_raw"] == pytest.approx(0.03125)
    assert fam[0]["p_holm"] == pytest.approx(0.0625)
    assert fam[1]["p_holm"] == pytest.approx(0.0625)
    assert fam[0]["reject_holm"] is False and fam[1]["reject_holm"] is False

    # Case 3: strong effect is rejected after Holm. n=40, base perfect, cfg wrong on 20 rows.
    # raw p for b=0,c=20: 2/2^20 = 1.9073486328125e-06; times m=2 -> 3.8147e-06 <= 0.05.
    gold40 = [0] * 40
    base40 = [0] * 40
    bad = [1] * 20 + [0] * 20
    same = [0] * 40
    fam2 = metrics.ofat_contrasts(
        gold40, base40, [("casing", "upper", "bad", bad), ("separator", "pipe", "same", same)]
    )
    assert fam2[0]["p_raw"] == pytest.approx(2.0 / (2**20), rel=1e-12)
    assert fam2[0]["p_holm"] == pytest.approx(4.0 / (2**20), rel=1e-12)
    assert fam2[0]["reject_holm"] is True
    assert fam2[1]["p_raw"] == 1.0 and fam2[1]["reject_holm"] is False

    with pytest.raises(ValueError):
        metrics.ofat_contrasts(gold10, base10, [])
    with pytest.raises(ValueError):
        metrics.ofat_contrasts(gold10, base10, [("f", "l", "c", base10), ("f", "l2", "c", base10)])


def test_factor_ranges_rank_and_ties():
    contrasts = [
        {"factor": "separator", "level": "pipe", "delta_pp": 10.0},
        {"factor": "separator", "level": "colon", "delta_pp": 0.0},
        {"factor": "order", "level": "text_first", "delta_pp": -5.0},
        {"factor": "casing", "level": "title", "delta_pp": 0.0},
        {"factor": "casing", "level": "upper", "delta_pp": 0.0},
    ]
    levels = {
        "separator": ["newline", "pipe", "colon"],
        "order": ["inst_first", "text_first"],
        "casing": ["lower", "title", "upper"],
    }
    base = {"separator": "newline", "order": "inst_first", "casing": "lower"}
    res = metrics.factor_ranges(contrasts, levels, base)
    assert [r["factor"] for r in res] == ["separator", "order", "casing"]
    assert [r["rank"] for r in res] == [1, 2, 3]
    sep = res[0]
    assert sep["range_pp"] == pytest.approx(10.0)
    assert sep["max_level"] == "pipe" and sep["max_delta_pp"] == pytest.approx(10.0)
    # newline (base, 0.0) and colon (0.0) tie -> earliest level in canonical order wins.
    assert sep["min_level"] == "newline" and sep["min_delta_pp"] == 0.0
    order = res[1]
    assert order["range_pp"] == pytest.approx(5.0)
    assert order["min_level"] == "text_first" and order["max_level"] == "inst_first"
    casing = res[2]
    assert casing["range_pp"] == 0.0 and casing["rank"] == 3

    with pytest.raises(ValueError):  # missing contrast for a non-base level
        metrics.factor_ranges(
            [{"factor": "casing", "level": "title", "delta_pp": 0.0}],
            {"casing": ["lower", "title", "upper"]},
            {"casing": "lower"},
        )
    with pytest.raises(ValueError):  # base contrast must be 0
        metrics.factor_ranges(
            [{"factor": "casing", "level": "lower", "delta_pp": 1.0}],
            {"casing": ["lower"]},
            {"casing": "lower"},
        )


def test_label_shares_and_shift():
    gold = [0, 0, 1, 2, 2, 1]
    base = [0, 1, 1, 2, 2, 2]
    cfg = [0, 1, 2, 2, 2, None]
    shares = metrics.label_shares(gold, base)
    assert sum(shares.values()) == pytest.approx(1.0)
    assert shares["dovish"] == pytest.approx(1 / 6)
    assert shares["hawkish"] == pytest.approx(2 / 6)
    assert shares["neutral"] == pytest.approx(3 / 6)
    assert shares["unparsed"] == 0.0

    res = metrics.label_shift(gold, base, {"cfg": cfg}, ["cfg"])
    assert res["n"] == 6
    # gold counts 2/2/2 -> tie breaks to label 0 (dovish)
    assert res["gold_majority"] == "dovish"
    row = res["per_config"][0]
    assert row["shares"] == pytest.approx(
        {"dovish": 1 / 6, "hawkish": 1 / 6, "neutral": 3 / 6, "unparsed": 1 / 6}
    )
    assert sum(row["shares"].values()) == pytest.approx(1.0)
    assert row["delta_pp"]["dovish"] == pytest.approx(0.0)
    assert row["delta_pp"]["hawkish"] == pytest.approx(-100 / 6)  # (1/6 - 2/6) * 100
    assert row["delta_pp"]["neutral"] == pytest.approx(0.0)
    # TVD = 100 * 0.5 * (0 + 1/6 + 0) = 8.3333 pp (unparsed excluded from TVD)
    assert row["tvd_pp"] == pytest.approx(100 / 12)
    assert res["max_tvd_pp"] == pytest.approx(100 / 12)
    # flips vs base: rows 2 (2 vs 1) and 5 (None vs 2) -> 2/6
    assert row["flip_rate_pct"] == pytest.approx(200 / 6)
    assert row["predicted_majority"] == "neutral"
    assert row["predicted_majority_share"] == pytest.approx(0.5)
    assert row["majority_differs_from_gold"] is True
    # Explicit gold majority neutral -> no longer differs.
    res2 = metrics.label_shift(gold, base, {"cfg": cfg}, ["cfg"], gold_majority_label=2)
    assert res2["per_config"][0]["majority_differs_from_gold"] is False

    # Optional[int] flip rule: None == None is not a flip; None != label is a flip.
    res3 = metrics.label_shift([0, 0], [None, 0], {"c": [None, 1]}, ["c"])
    row3 = res3["per_config"][0]
    assert row3["flip_rate_pct"] == pytest.approx(50.0)
    assert row3["shares"] == {"dovish": 0.0, "hawkish": 0.5, "neutral": 0.0, "unparsed": 0.5}
    # delta: dovish (0 - 0.5)*100 = -50, hawkish (0.5 - 0)*100 = +50, neutral 0 -> TVD 50 pp
    assert row3["delta_pp"]["dovish"] == pytest.approx(-50.0)
    assert row3["delta_pp"]["hawkish"] == pytest.approx(50.0)
    assert row3["tvd_pp"] == pytest.approx(50.0)

    with pytest.raises(ValueError):
        metrics.label_shares([], [])


def test_random_grid_residuals_and_summary():
    base_acc = 0.80
    deltas = {"separator": {"pipe": 2.0}, "casing": {"upper": -1.0}}
    configs = {
        "c1": {"separator": "pipe", "casing": "lower"},
        "c2": {"separator": "newline", "casing": "upper"},
    }
    accs = {"c1": 0.81, "c2": 0.79}
    rows = metrics.random_grid_residuals(base_acc, accs, deltas, configs)
    assert rows[0]["config_id"] == "c1"
    assert rows[0]["delta_pp"] == pytest.approx(1.0)
    assert rows[0]["additive_delta_pp"] == pytest.approx(2.0)
    assert rows[0]["additive_pred_pp"] == pytest.approx(82.0)
    assert rows[0]["residual_pp"] == pytest.approx(-1.0)
    assert rows[1]["delta_pp"] == pytest.approx(-1.0)
    assert rows[1]["additive_delta_pp"] == pytest.approx(-1.0)
    assert rows[1]["additive_pred_pp"] == pytest.approx(79.0)
    assert rows[1]["residual_pp"] == pytest.approx(0.0)

    summary = metrics.residual_summary(rows)
    assert summary["n_configs"] == 2
    assert summary["mean_residual_pp"] == pytest.approx(-0.5)
    assert summary["mean_abs_residual_pp"] == pytest.approx(0.5)
    assert summary["max_abs_residual_pp"] == pytest.approx(1.0)
    assert [t["config_id"] for t in summary["top5"]] == ["c1", "c2"]

    with pytest.raises(ValueError):
        metrics.random_grid_residuals(0.8, {"x": 0.8}, {}, {})
    with pytest.raises(ValueError):
        metrics.random_grid_residuals(0.8, {"c1": 0.8}, {}, configs)
    with pytest.raises(ValueError):
        metrics.residual_summary([])


def test_anchor_invariance():
    vec = [0, 1, None, 2]
    assert metrics.anchor_invariance([vec, vec, list(vec)]) == (0, 1, None, 2)
    with pytest.raises(ValueError):
        metrics.anchor_invariance([[0, 1], [0, 2]])
    with pytest.raises(ValueError):
        metrics.anchor_invariance([])


# ------------------------------------------------------------------ Part B


def test_normalization_and_cer_known_answers():
    assert metrics.normalize_for_matching("  “Hello—World”  ") == "hello-world"
    assert metrics.normalize_for_matching("The U.S. economy.") == "the u.s. economy"
    assert metrics.normalize_for_matching("  ‘Test’  ") == "test"
    assert metrics.normalize_for_matching("Café") == "café"
    assert metrics.normalize_for_matching("  a\t\tb\n c  ") == "a b c"
    with pytest.raises(ValueError):
        metrics.normalize_for_matching(None)  # type: ignore[arg-type]

    # kitten -> sitting: insert 'g', substitute k->s and e->i = 3 edits.
    assert metrics.edit_counts("kitten", "sitting") == (1, 0, 2, 3)
    assert metrics.edit_counts("abc", "axc") == (0, 0, 1, 1)
    assert metrics.edit_counts("abc", "abxc") == (1, 0, 0, 1)
    assert metrics.edit_counts("abc", "ac") == (0, 1, 0, 1)
    assert metrics.edit_counts("", "abc") == (3, 0, 0, 3)
    assert metrics.edit_counts("abc", "") == (0, 3, 0, 3)
    assert metrics.edit_counts("", "") == (0, 0, 0, 0)

    # Trailing punctuation differs only before normalisation -> zero edits after.
    assert metrics.cer("The U.S. economy.", "The U.S. economy,") == (0.0, 0, 0, 0)
    # clean_norm = "inflation remains elevated" (26 chars); ext_norm adds " in recent months"
    # (17 chars) -> len 43, distance 17, CER = 17/43.
    value, ins, dels, sub = metrics.cer(
        "Inflation remains elevated.", "Inflation remains elevated in recent months."
    )
    assert value == pytest.approx(17 / 43, rel=1e-12)
    assert (ins, dels, sub) == (17, 0, 0)
    # Both normalise to empty -> 0.0; one empty -> 1.0 with all deletions.
    assert metrics.cer("...", '""') == (0.0, 0, 0, 0)
    assert metrics.cer("risky", "...") == (1.0, 0, 5, 0)

    summ = metrics.cer_summary([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    assert summ["n"] == 6
    assert summ["mean"] == pytest.approx(0.5)
    assert summ["median"] == pytest.approx(0.5)
    assert summ["p90"] == pytest.approx(0.9)  # linear percentile between 0.8 and 1.0
    with pytest.raises(ValueError):
        metrics.cer_summary([])


def test_recovery_rate_and_wilson():
    rec = metrics.recovery_rate([1, 1, 0, 0, 0])
    assert rec["n"] == 5 and rec["aligned"] == 2 and rec["missing"] == 3
    assert rec["recovery"] == pytest.approx(0.4)
    lo, hi = stats.wilson_ci(2, 5)
    assert rec["ci95"] == [pytest.approx(lo), pytest.approx(hi)]
    assert lo < 0.4 < hi
    with pytest.raises(ValueError):
        metrics.recovery_rate([])
    with pytest.raises(ValueError):
        metrics.recovery_rate([True, 2])


def test_decomposition_exact_identity_and_flips():
    # N=8. Clean correctness: rows 0,1,3,4,5,6 correct; rows 2,7 wrong -> E_clean = 2/8.
    # Aligned: rows 0-4 (A=5); missing: rows 5,6,7 (M=3).
    # Extracted correctness: rows 0,2,3 correct -> 3/8 -> E2E = 5/8.
    # Aligned flips: b (clean right -> ext wrong) = rows 1,4 = 2;
    #                c (clean wrong -> ext right) = row 2 = 1; net = 1.
    # Missing clean status: rows 5,6 clean-right (missing_clean_right=2), row 7 clean-wrong (1).
    # Exact identity: delta = (missing_clean_right + net)/n = (2 + 1)/8 = 0.375.
    gold = [0, 0, 0, 1, 1, 1, 2, 2]
    clean = [0, 0, 1, 1, 1, 1, 2, 0]
    extracted = [0, 1, 0, 1, 2, None, None, None]
    aligned = [True, True, True, True, True, False, False, False]
    idx = stats.bootstrap_indices(8, n_resamples=500, seed=20261218)
    res = metrics.decomposition(gold, clean, extracted, aligned, indices=idx)

    assert res["n"] == 8 and res["aligned"] == 5 and res["missing"] == 3
    assert res["missing_share"] == pytest.approx(3 / 8)
    assert res["missing_clean_right"] == 2 and res["missing_clean_wrong"] == 1
    assert res["e_clean"] == pytest.approx(0.25)
    assert res["e2e"] == pytest.approx(0.625)
    assert res["delta"] == pytest.approx(0.375)
    assert res["delta_pp"] == pytest.approx(37.5)
    assert res["flips"] == {"clean_right_to_extracted_wrong": 2, "clean_wrong_to_extracted_right": 1}
    assert res["net_flips"] == 1
    assert res["identity_ok"] is True
    assert abs(res["identity_residual"]) <= 1e-12
    # The literal shortcut (M + net_flips)/n = 4/8 = 0.5 != 0.375 while a missing row is clean-wrong.
    assert res["identity_shortcut_ok"] is False
    # shortcut residual = delta - (M + net)/n = 0.375 - 0.5 = -0.125
    assert res["identity_shortcut_residual"] == pytest.approx(-0.125, abs=1e-12)
    # Aligned only: clean wrong 1/5, extracted wrong 2/5 -> delta (0.4 - 0.2) * 100 = 20 pp.
    assert res["aligned_only"] == {
        "n": 5,
        "e_clean": pytest.approx(0.2),
        "e2e": pytest.approx(0.4),
        "delta_pp": pytest.approx(20.0),
    }
    # McNemar aligned (A=clean, B=extracted): b = clean wrong & ext right = 1; c = 2; p = 1.0.
    assert res["mcnemar_aligned"]["b"] == 1
    assert res["mcnemar_aligned"]["c"] == 2
    assert res["mcnemar_aligned"]["p"] == pytest.approx(1.0)
    assert res["recovery"] == pytest.approx(5 / 8)
    r_lo, r_hi = stats.wilson_ci(5, 8)
    assert res["recovery_ci95"] == [pytest.approx(r_lo), pytest.approx(r_hi)]
    d_lo, d_hi = res["delta_ci95"]
    assert -100.0 <= d_lo <= d_hi <= 100.0
    # Deterministic and default-indices safe.
    assert metrics.decomposition(gold, clean, extracted, aligned, indices=idx) == res
    assert metrics.decomposition(gold, clean, extracted, aligned) == metrics.decomposition(
        gold, clean, extracted, aligned
    )


def test_decomposition_shortcut_holds_without_missing_clean_wrong():
    # N=2. Row 0: clean wrong, aligned, extracted right -> c=1. Row 1: clean right, missing.
    # E_clean = 0.5; E2E = 0.5; delta = 0; missing_clean_right = 1; net = -1 -> 0/2 = 0.
    gold = [0, 0]
    clean = [1, 0]
    extracted = [0, None]
    aligned = [True, False]
    res = metrics.decomposition(gold, clean, extracted, aligned, indices=stats.bootstrap_indices(2, 200))
    assert res["e_clean"] == pytest.approx(0.5)
    assert res["e2e"] == pytest.approx(0.5)
    assert res["delta"] == 0.0
    assert res["missing"] == 1 and res["missing_clean_right"] == 1 and res["missing_clean_wrong"] == 0
    assert res["flips"] == {"clean_right_to_extracted_wrong": 0, "clean_wrong_to_extracted_right": 1}
    assert res["net_flips"] == -1
    assert res["identity_ok"] is True and res["identity_shortcut_ok"] is True
    assert res["aligned_only"]["n"] == 1
    assert res["aligned_only"]["delta_pp"] == pytest.approx(-100.0)
    assert res["mcnemar_aligned"] == {"b": 1, "c": 0, "p": pytest.approx(1.0)}


def test_decomposition_all_missing_and_aligned_unparsed():
    # All missing: E_clean = 0, E2E = 1, delta = 1 -> CI (100, 100); aligned_only undefined.
    res = metrics.decomposition([0, 1], [0, 1], [None, None], [False, False], indices=stats.bootstrap_indices(2, 200))
    assert res["e2e"] == 1.0 and res["e_clean"] == 0.0 and res["delta_pp"] == pytest.approx(100.0)
    assert res["delta_ci95"] == [100.0, 100.0]
    assert res["aligned_only"] == {"n": 0, "e_clean": None, "e2e": None, "delta_pp": None}
    assert res["mcnemar_aligned"]["p"] == 1.0
    assert res["identity_ok"] is True
    assert res["recovery"] == 0.0 and res["recovery_ci95"][0] == 0.0 and res["recovery_ci95"][1] > 0.0

    # An aligned unparsed output is wrong, not a "clean wrong -> extracted right" flip.
    res2 = metrics.decomposition([0, 0], [1, 0], [None, 1], [True, True], indices=stats.bootstrap_indices(2, 200))
    assert res2["e_clean"] == pytest.approx(0.5)
    assert res2["e2e"] == pytest.approx(1.0)
    assert res2["flips"] == {"clean_right_to_extracted_wrong": 1, "clean_wrong_to_extracted_right": 0}
    assert res2["net_flips"] == 1
    assert res2["identity_ok"] is True


def test_decomposition_guards():
    with pytest.raises(ValueError):
        metrics.decomposition([], [], [], [])
    with pytest.raises(ValueError):
        metrics.decomposition([0], [0], [0, 1], [True])
    with pytest.raises(ValueError):
        metrics.decomposition([0], [0], [0], [True, False])
    with pytest.raises(ValueError):
        metrics.decomposition([0], [0], [0], ["yes"])  # type: ignore[list-item]


def test_exported_values_are_json_friendly():
    res = metrics.decomposition(
        [0, 1, 2], [0, 1, 0], [0, None, 2], [True, True, True], indices=stats.bootstrap_indices(3, 50)
    )
    assert isinstance(res["delta_pp"], float)
    assert isinstance(res["identity_ok"], bool)
    assert all(isinstance(x, float) for x in res["delta_ci95"])
    ci = stats.wilson_ci(3, 10)
    assert all(isinstance(x, float) for x in ci)
    assert all(math.isfinite(x) for x in res["delta_ci95"])


# ------------------------------------------------------- W3 report builder


def _fixture_inputs():
    return rb.load_fixture_inputs(FIXTURES)


def test_fixture_inputs_load_and_analyze():
    inputs = _fixture_inputs()
    assert len(inputs.runs) == 4
    analytics = rb.compute_analytics(inputs)
    assert analytics["dataset"]["n"] == 12
    assert analytics["dataset"]["label_counts"] == {"dovish": 4, "hawkish": 4, "neutral": 4}
    assert analytics["model_order"] == ["L1", "A0"]
    l1 = analytics["models"]["L1"]
    assert l1["n_configs"] == 56 and l1["base_config"] == "cfg-cef9e7ea"
    assert l1["base_accuracy"] == pytest.approx(9 / 12)
    assert l1["accuracy_spread_pp"] == pytest.approx(100 * (9 - 5) / 12)
    assert l1["best"]["config_id"] == "cfg-cef9e7ea"
    assert l1["worst"]["accuracy"] == pytest.approx(5 / 12)
    assert len(l1["per_config"]) == 56
    assert sum(pc["unparsed"] for pc in l1["per_config"]) == 1  # one unparsed output in config index 7
    assert set(l1["per_factor"]) == {
        "separator", "order", "verbalizer", "casing", "whitespace", "delimiter", "enumeration", "shots"
    }
    assert l1["per_factor"]["separator"]["levels"]["newline"] == {"delta_pp": 0.0, "p_raw": 1.0, "p_holm": 1.0}
    assert l1["mcnemar_best_worst"]["b"] == 0 and l1["mcnemar_best_worst"]["c"] == 4
    assert l1["random_grid"]["n_configs"] == 40 and len(l1["random_grid"]["rows"]) == 40
    a0 = analytics["models"]["A0"]
    assert a0["accuracy_spread_pp"] == 0.0
    assert all(abs(pc["accuracy"] - 10 / 12) < 1e-12 for pc in a0["per_config"])
    pb = analytics["part_b"]
    assert pb["aligned"] == 9 and pb["missing"] == 3 and pb["recovery"] == pytest.approx(0.75)
    assert pb["missing_reasons"] == {"below threshold": 1, "no candidate": 1, "parse failure": 1}
    assert pb["classifier_order"] == ["L1", "A0"]
    c_l1 = pb["classifiers"]["L1"]
    assert c_l1["missing"] == 3 and c_l1["missing_clean_right"] == 1 and c_l1["missing_clean_wrong"] == 2
    assert c_l1["flips"] == {"clean_right_to_extracted_wrong": 1, "clean_wrong_to_extracted_right": 1}
    assert c_l1["identity_ok"] is True
    assert c_l1["delta_pp"] == pytest.approx(100 / 12)
    c_a0 = pb["classifiers"]["A0"]
    assert c_a0["missing_clean_right"] == 2 and c_a0["missing_clean_wrong"] == 1
    assert c_a0["delta_pp"] == pytest.approx(200 / 12)
    assert c_a0["identity_ok"] is True


def test_metrics_document_schema_and_values():
    analytics = rb.compute_analytics(_fixture_inputs())
    doc = rb.compute_metrics(analytics, git_commit="fixtures", generated_utc="2026-12-18T00:00:00Z")
    assert rb.validate_metrics_structure(doc) == []
    assert doc["schema_version"] == "1.0"
    assert doc["dataset"]["n"] == 12 and doc["dataset"]["seed"] == 944601
    assert doc["seeds"] == {"grid": 20261217, "bootstrap": 20261218, "audit": 20261219}
    l1 = doc["part_a"]["models"]["L1"]
    assert l1["n"] == 12 and l1["n_configs"] == 56 and l1["base_config"] == "cfg-cef9e7ea"
    assert l1["accuracy_spread_pp"] == pytest.approx(100 / 3)
    assert l1["best"] == {"config_id": "cfg-cef9e7ea", "accuracy": pytest.approx(0.75)}
    gold = [2, 2, 1, 1, 0, 0, 2, 1, 0, 2, 1, 0]
    base_pred = [2, 2, 1, 1, 1, 0, 2, 1, 0, 2, 2, 1]
    assert l1["per_config"][0] == {
        "config_id": "cfg-cef9e7ea", "accuracy": pytest.approx(0.75), "correct": 9, "unparsed": 0,
        "weighted_f1": pytest.approx(metrics.weighted_f1(gold, base_pred)),
    }
    assert doc["part_a"]["models"]["A0"]["accuracy_spread_pp"] == 0.0
    assert doc["part_a"]["models"]["A0"]["model_id"] == "synthetic/anchor-fixture"
    pb = doc["part_b"]
    assert pb["n"] == 12 and pb["tau"] == 0.90
    assert pb["recovery"] == pytest.approx(0.75) and pb["recovery_ci95"][0] < 0.75 < pb["recovery_ci95"][1]
    assert pb["cer"]["mean"] == pytest.approx(sum([0, 0, 1, 2, 3, 0, 1, 2, 4]) / 50 / 9)
    assert pb["audit"]["n"] == 9 and pb["audit"]["confirmed"] == 8
    assert pb["audit"]["precision"] == pytest.approx(8 / 9)
    assert set(pb["thresholds"]) == {"0.80", "0.90", "0.95"}
    cl1 = pb["classifiers"]["L1"]
    assert cl1["missing"] == 3 and cl1["missing_clean_right"] == 1 and cl1["identity_ok"] is True
    assert cl1["flips"] == {"clean_right_to_extracted_wrong": 1, "clean_wrong_to_extracted_right": 1}
    assert cl1["e_clean"] == pytest.approx(0.25) and cl1["e2e"] == pytest.approx(1 / 3)
    assert cl1["aligned_only_delta_pp"] == pytest.approx(0.0)
    assert pb["classifiers"]["A0"]["delta_pp"] == pytest.approx(200 / 12)
    assert doc["cost"] == {
        "planned_calls": 85808, "realized_calls": 702, "gpu_hours": 0.0, "api_spend_usd": 0.0, "api_cap_usd": 0.0,
    }
    assert doc["provenance"]["manifests"] == [
        "20261218T000000Z_parta_L1_all56.json",
        "20261218T000001Z_parta_A0_bare.json",
        "20261218T000002Z_partb_L1_base.json",
        "20261218T000003Z_partb_A0_bare.json",
    ]
    assert doc["provenance"]["all_dirty_false"] is True


def test_headline_line_wording_and_anchor_fallback():
    analytics = rb.compute_analytics(_fixture_inputs())
    doc = rb.compute_metrics(analytics, git_commit="fixtures", generated_utc="2026-12-18T00:00:00Z")
    line = doc["headline"]
    assert line == rb.headline_line(doc)
    assert line.startswith(
        "Across 56 cosmetic prompt-format configurations on 12 FOMC sentences, accuracy spans **33.3 points**"
    )
    assert "synthetic/llm-fixture (L1)" in line
    assert "worst `cfg-23a438bf` 41.7%" in line and "best `cfg-cef9e7ea` 75.0%" in line
    assert "the fallback anchor A0 (synthetic/anchor-fixture, not FOMC-RoBERTa) spans **0.0**" in line
    assert "adds **8.3 points** of end-to-end error" in line
    # Real anchor identity: the template names FOMC-RoBERTa when A0 is that model.
    real = copy.deepcopy(doc)
    real["part_a"]["models"]["A0"]["model_id"] = "gtfintechlab/FOMC-RoBERTa"
    assert "while FOMC-RoBERTa spans **0.0**" in rb.headline_line(real)
    assert "fallback" not in rb.headline_line(real)
    # Primary falls back to the first model when L1 is absent (never pooled).
    no_l1 = copy.deepcopy(doc)
    no_l1["part_a"]["models"]["L2"] = no_l1["part_a"]["models"].pop("L1")
    no_l1["part_b"]["classifiers"]["L2"] = no_l1["part_b"]["classifiers"].pop("L1")
    assert "(L2)" in rb.headline_line(no_l1)
    with pytest.raises(ValueError):
        rb.headline_line({**doc, "part_b": {**doc["part_b"], "classifiers": {}}})


def test_tables_all_twelve_rendered_with_n(tmp_path):
    inputs = _fixture_inputs()
    analytics = rb.compute_analytics(inputs)
    doc = rb.compute_metrics(analytics, git_commit="fixtures", generated_utc="2026-12-18T00:00:00Z")
    rendered = tables.render_tables(analytics, doc)
    assert list(rendered) == list(tables.TABLE_ORDER) and len(rendered) == 12
    paths = tables.write_tables(rendered, tmp_path)
    assert len(paths) == 12
    for name, path in paths.items():
        with path.open(newline="", encoding="utf-8") as fh:
            rows = list(csv.reader(fh))
        assert len(rows) >= 2, name
        header = rows[0]
        assert any(c == "n" or c.startswith("n_") for c in header), name
        assert all(len(r) == len(header) for r in rows), name
    with (tmp_path / "t6_decomposition.csv").open(newline="", encoding="utf-8") as fh:
        t6 = list(csv.DictReader(fh))
    assert [r["classifier"] for r in t6] == ["L1", "A0"]
    assert t6[0]["missing_clean_right"] == "1" and t6[0]["missing_clean_wrong"] == "2"
    assert t6[0]["delta_pp"] == "8.3" and t6[0]["identity_ok"] == "True"
    assert t6[0]["e_clean"] == "25.0" and t6[0]["e2e"] == "33.3"
    with (tmp_path / "t8_cost.csv").open(newline="", encoding="utf-8") as fh:
        t8 = list(csv.DictReader(fh))
    assert t8[-1]["run_id"] == "TOTAL" and t8[-1]["new_calls"] == "702"
    assert len(t8) == 5
    with (tmp_path / "t6b_threshold_sweep.csv").open(newline="", encoding="utf-8") as fh:
        t6b = list(csv.DictReader(fh))
    assert {r["tau"] for r in t6b} == {"0.80", "0.90", "0.95"} and len(t6b) == 6
    with (tmp_path / "t7_audit.csv").open(newline="", encoding="utf-8") as fh:
        t7 = list(csv.DictReader(fh))
    assert t7[0]["n_sampled"] == "9" and t7[0]["precision"] == "88.9"
    with (tmp_path / "t1_spread.csv").open(newline="", encoding="utf-8") as fh:
        t1 = list(csv.DictReader(fh))
    assert len(t1) == 6 and {r["grid"] for r in t1} == {"all56", "ofat", "random40"}
    l1_all = next(r for r in t1 if r["model"] == "L1" and r["grid"] == "all56")
    assert l1_all["best_acc"] == "75.0" and l1_all["worst_acc"] == "41.7" and l1_all["spread_pp"] == "33.3"


def test_figures_are_deterministic_svgs(tmp_path):
    inputs = _fixture_inputs()
    analytics = rb.compute_analytics(inputs)
    doc = rb.compute_metrics(analytics, git_commit="fixtures", generated_utc="2026-12-18T00:00:00Z")
    paths_a = figures.build_figures(analytics, doc, tmp_path / "a")
    paths_b = figures.build_figures(analytics, doc, tmp_path / "b")
    assert list(paths_a) == list(figures.FIGURE_ORDER)
    for name in figures.FIGURE_ORDER:
        data_a = paths_a[name].read_bytes()
        data_b = paths_b[name].read_bytes()
        assert data_a == data_b, name
        text = data_a.decode("utf-8")
        assert "<svg" in text and text.startswith("<?xml")
        assert "synthetic" not in text and "fomc-944601" not in text


def test_build_report_deterministic_and_report_md(tmp_path):
    inputs = _fixture_inputs()
    out_a = tmp_path / "a"
    out_b = tmp_path / "b"
    doc_a = rb.build_report(inputs, out_a, git_commit="fixtures", generated_utc="2026-12-18T00:00:00Z")
    rb.build_report(inputs, out_b, git_commit="fixtures", generated_utc="2026-12-18T12:34:56Z")
    files_a = sorted(p.relative_to(out_a).as_posix() for p in out_a.rglob("*") if p.is_file())
    files_b = sorted(p.relative_to(out_b).as_posix() for p in out_b.rglob("*") if p.is_file())
    assert files_a == files_b
    assert "metrics.json" in files_a and "REPORT.md" in files_a
    assert "run_manifests/20261218T000000Z_parta_L1_all56.json" in files_a
    for rel in files_a:
        if rel == "metrics.json":
            continue
        assert (out_a / rel).read_bytes() == (out_b / rel).read_bytes(), rel
    ma = json.loads((out_a / "metrics.json").read_text(encoding="utf-8"))
    mb = json.loads((out_b / "metrics.json").read_text(encoding="utf-8"))
    ma.pop("generated_utc")
    mb.pop("generated_utc")
    assert ma == mb
    assert doc_a["generated_utc"] == "2026-12-18T00:00:00Z"
    report_text = (out_a / "REPORT.md").read_text(encoding="utf-8")
    assert report_text.splitlines()[0] == doc_a["headline"]
    assert "n = 12" in report_text and "85,808" in report_text.replace("85808", "85,808")
    assert "$0.00" in report_text
    for name in tables.TABLE_ORDER:
        assert "### " in report_text and (out_a / "tables" / f"{name}.csv").is_file()
        assert report_text.count("|") > 0
    manifests = sorted((out_a / "run_manifests").glob("*.json"))
    assert len(manifests) == 4


def test_build_report_cli_check_fixtures(capsys):
    script = ROOT / "scripts" / "build_report.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--check", "--fixtures", str(FIXTURES)],
        cwd=str(ROOT), capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert "CHECK OK" in proc.stdout and "22 files" in proc.stdout
    import importlib.util

    spec = importlib.util.spec_from_file_location("build_report_cli", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    assert module.main(["--check", "--fixtures", str(FIXTURES)]) == 0
    assert "CHECK OK" in capsys.readouterr().out


def test_build_report_real_mode_check_and_failures(tmp_path, capsys):
    import importlib.util

    spec = importlib.util.spec_from_file_location("build_report_cli2", ROOT / "scripts" / "build_report.py")
    cli = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(cli)
    report_dir = tmp_path / "report"
    inputs = _fixture_inputs()
    rb.build_report(inputs, report_dir, git_commit="abc123", generated_utc="2026-12-18T00:00:00Z")
    base_args = [
        "--runs-dir", str(FIXTURE_INPUTS / "runs"),
        "--part-b-dir", str(FIXTURE_INPUTS / "part_b"),
        "--report-dir", str(report_dir),
        "--git-commit", "abc123",
    ]
    capsys.readouterr()
    assert cli.main(base_args + ["--check", "--generated-utc", "2030-01-01T00:00:00Z"]) == 0
    assert "CHECK OK" in capsys.readouterr().out
    # Tampering with a table must make the check fail.
    t2 = report_dir / "tables" / "t2_ofat.csv"
    t2.write_text(t2.read_text(encoding="utf-8") + "extra,row\n", encoding="utf-8")
    assert cli.main(base_args + ["--check"]) == 1
    out = capsys.readouterr()
    assert "t2_ofat.csv differs" in out.err
    # Missing committed metrics.json is an error, not a silent rebuild.
    (report_dir / "metrics.json").unlink()
    assert cli.main(base_args + ["--check"]) == 1
    assert "is missing" in capsys.readouterr().err
    # Missing runs tree fails cleanly.
    assert cli.main(["--runs-dir", str(tmp_path / "no_runs"), "--report-dir", str(tmp_path / "out")]) == 1
    assert "ERROR" in capsys.readouterr().err


def test_fixture_files_are_synthetic_and_manifest_valid():
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import verify_release as vr
    finally:
        sys.path.pop(0)
    manifests = sorted((FIXTURE_INPUTS / "runs").glob("*/manifest.json"))
    assert len(manifests) == 4
    for path in manifests:
        man = json.loads(path.read_text(encoding="utf-8"))
        assert vr.validate_manifest(man) == []
        assert man["status"] == "complete" and man["git_dirty"] is False
        assert "synthetic fixture" in man["notes"]
        assert man["dataset"]["n"] == 12
    for path in FIXTURE_INPUTS.rglob("*"):
        if path.is_file():
            assert path.stat().st_size < 1024 * 1024
            assert path.suffix in {".json", ".jsonl", ".csv"}


def _write_real_style_runs(base: Path, n: int = 496) -> tuple[Path, Path]:
    """Generate a synthetic 496-example runs tree in a temp dir (not committed)."""
    grid = rb.load_grids()
    config_order = grid["local_order"]
    repo = "gtfintechlab/fomc_communication"
    rev = "6b0283f55f0005a6d38d49f271d795c21fccc1a3"
    ids = [f"fomc-944601-test-{i:04d}" for i in range(n)]
    gold = [0 if i % 3 == 0 else (1 if i % 3 == 1 else 2) for i in range(n)]
    token = {0: "dovish", 1: "hawkish", 2: "neutral"}
    runs_dir = base / "runs"

    def row(run_id, slot, model_id, model_rev, cid, j, pred):
        parsed = pred is not None
        return {
            "run_id": run_id, "example_id": ids[j], "slot": slot, "model_id": model_id,
            "model_revision": model_rev, "config_id": cid,
            "prompt_hash": hashlib.sha256(f"{run_id}|{cid}|{j}".encode()).hexdigest(),
            "raw_output": token[pred] if parsed else "", "gold_label": gold[j],
            "predicted_label": pred if parsed else None, "parsed": parsed,
            "correct": bool(parsed and pred == gold[j]), "cached": False,
            "input_tokens": 12, "output_tokens": 1 if parsed else 0, "cost_usd": 0.0, "latency_ms": 1,
        }

    def write_run(run_id, slot, model_id, model_rev, quant, cid_config_set, rows, notes):
        d = runs_dir / run_id
        d.mkdir(parents=True)
        pred_path = d / "predictions.jsonl"
        pred_path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8", newline="\n")
        parsed_n = sum(1 for r in rows if r["parsed"])
        man = {
            "schema_version": "1.0", "run_id": run_id, "status": "complete", "git_commit": "real-style",
            "git_dirty": False, "started_utc": "2026-12-18T00:00:00Z", "finished_utc": "2026-12-18T00:10:00Z",
            "command": f"synthetic {run_id}", "python": "3.12", "package_versions": {},
            "dataset": {"repo": repo, "revision": rev, "split": "test", "seed": 944601, "n": n, "sha256": "synthetic"},
            "models": [{"slot": slot, "model_id": model_id, "model_revision": model_rev,
                        "tokenizer_revision": model_rev, "quantisation": quant, "adapter_version": "1.0"}],
            "task_version": "fomc-task-1.0", "config_set": cid_config_set,
            "decode": {"temperature": 0.0, "max_new_tokens": 8, "do_sample": False, "truncation": False, "stop": None},
            "counts": {"planned": len(rows), "attempted": len(rows), "cache_hits": 0, "new_calls": len(rows),
                       "parsed": parsed_n, "unparsed": len(rows) - parsed_n,
                       "correct": sum(1 for r in rows if r["correct"]), "missing": 0},
            "spend_usd": {"estimate": 0.0, "actual": 0.0, "ledger_total": 0.0, "cap_usd": 0.0},
            "files": {
                "predictions": "predictions.jsonl",
                "predictions_sha256": hashlib.sha256(pred_path.read_bytes()).hexdigest(),
            },
            "notes": notes,
        }
        (d / "manifest.json").write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8", newline="\n")

    base_l1 = [gold[j] if j % 7 != 0 else (gold[j] + 1) % 3 for j in range(n)]
    clean_a0 = [gold[j] if j % 11 != 0 else (gold[j] + 1) % 3 for j in range(n)]
    rows = []
    rid = "20261218T010000Z_parta_L1_all56"
    for c_idx, cid in enumerate(config_order):
        for j in range(n):
            pred = base_l1[j]
            if c_idx > 0 and (c_idx + j) % (9 + c_idx % 3) == 0:
                pred = (gold[j] + 1) % 3
            rows.append(row(rid, "L1", "synthetic/llm-real-style", "1" * 40, cid, j, pred))
    cs_all = {"name": "L1_all56", "path": "grids", "sha256": "0" * 64, "n_configs": 56, "n_unique_prompts": 56}
    write_run(rid, "L1", "synthetic/llm-real-style", "1" * 40, "bf16", cs_all, rows, "synthetic")
    rid_a = "20261218T010001Z_parta_A0_bare"
    rows_a = [row(rid_a, "A0", "gtfintechlab/FOMC-RoBERTa", "2" * 40, "anchor-bare", j, clean_a0[j]) for j in range(n)]
    cs_bare = {"name": "A0_bare", "path": None, "sha256": None, "n_configs": 1, "n_unique_prompts": 1}
    write_run(rid_a, "A0", "gtfintechlab/FOMC-RoBERTa", "2" * 40, "fp32", cs_bare, rows_a, "synthetic")
    aligned = 440
    partb_dir = base / "partb"
    partb_dir.mkdir(parents=True)
    headers = [
        "example_id", "year", "status", "aligned", "reason", "similarity", "doc_id", "unit_id",
        "unit_kind", "tau", "ambiguous_candidates", "cer", "edits_ins", "edits_del", "edits_sub",
        "clean_norm_len", "ext_norm_len",
    ]
    with (partb_dir / "alignment.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(headers)
        for j in range(n):
            if j < aligned:
                doc = f"mm-{j % 200 + 1:03d}"
                w.writerow([
                    ids[j], 2019, "aligned", "True", "", "0.970000", doc, f"{doc}-s-0001",
                    "sentence", "0.90", 0, f"{(j % 5) / 100:.6f}", 0, 0, j % 5, 60, 60,
                ])
            else:
                w.writerow([
                    ids[j], 2019, "missing", "False", "below threshold", "0.850000",
                    "", "", "", "0.90", 0, "", "", "", "", 60, "",
                ])
    audit = {"n": 50, "confirmed": 46, "precision": 0.92, "ci95": list(stats.wilson_ci(46, 50)),
             "low_similarity_flagged": 20, "missing_checked": 10, "notes": "synthetic"}
    (partb_dir / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8", newline="\n")

    def sweep_entry(tau_aligned: int, miss_right: int) -> dict:
        return {
            "n": n, "aligned": tau_aligned, "missing": n - tau_aligned,
            "recovery": tau_aligned / n, "cer_mean": 0.02,
            "classifiers": {
                "L1": {"e_clean": 1.0, "e2e": 1.0, "delta_pp": 0.0, "delta_ci95": [0.0, 0.0],
                       "missing": n - tau_aligned, "missing_clean_right": miss_right, "identity_ok": True},
                "A0": {"e_clean": 1.0, "e2e": 1.0, "delta_pp": 0.0, "delta_ci95": [0.0, 0.0],
                       "missing": n - tau_aligned, "missing_clean_right": miss_right, "identity_ok": True},
            },
        }

    thresholds = {"0.80": sweep_entry(470, 10), "0.90": sweep_entry(aligned, 20), "0.95": sweep_entry(400, 30)}
    (partb_dir / "thresholds.json").write_text(json.dumps(thresholds, indent=2) + "\n", encoding="utf-8", newline="\n")
    (base / "gpu_hours.json").write_text(json.dumps({"total": 6.0}) + "\n", encoding="utf-8", newline="\n")
    # Part B extracted-side runs (aligned examples only).
    rid = "20261218T010002Z_partb_L1_base"
    rows = []
    for j in range(aligned):
        pred = base_l1[j]
        if j % 40 == 1:
            pred = (gold[j] + 1) % 3
        rows.append(row(rid, "L1", "synthetic/llm-real-style", "1" * 40, "cfg-cef9e7ea", j, pred))
    write_run(rid, "L1", "synthetic/llm-real-style", "1" * 40, "bf16",
              {"name": "partb_base", "path": "configs/base.yaml",
               "sha256": "9636650ee5a0e8518d03986bcc9e3e4c0b6f135f409014d770220af259c6c971",
               "n_configs": 1, "n_unique_prompts": aligned},
              rows, "synthetic")
    rid = "20261218T010003Z_partb_A0_bare"
    rows = []
    for j in range(aligned):
        pred = clean_a0[j]
        if j % 50 == 2:
            pred = (gold[j] + 1) % 3
        rows.append(row(rid, "A0", "gtfintechlab/FOMC-RoBERTa", "2" * 40, "anchor-bare", j, pred))
    write_run(rid, "A0", "gtfintechlab/FOMC-RoBERTa", "2" * 40, "fp32",
              {"name": "A0_bare", "path": None, "sha256": None, "n_configs": 1, "n_unique_prompts": aligned},
              rows, "synthetic")
    return runs_dir, partb_dir


def test_full_496_build_matches_release_schema(tmp_path):
    runs_dir, partb_dir = _write_real_style_runs(tmp_path)
    inputs = rb.load_run_inputs(runs_dir, partb_dir)
    out = tmp_path / "report"
    doc = rb.build_report(inputs, out, git_commit="real-style", generated_utc="2026-12-18T06:00:00Z")
    assert rb.validate_metrics_structure(doc) == []
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import verify_release as vr
    finally:
        sys.path.pop(0)
    assert vr.validate_metrics(doc) == []
    assert doc["dataset"]["n"] == 496
    assert doc["dataset"]["label_counts"] == {"dovish": 166, "hawkish": 165, "neutral": 165}
    l1 = doc["part_a"]["models"]["L1"]
    assert l1["n"] == 496 and l1["n_configs"] == 56
    assert l1["accuracy_spread_pp"] > 0.0
    assert doc["part_a"]["models"]["A0"]["accuracy_spread_pp"] == 0.0
    assert doc["part_b"]["n"] == 496 and doc["part_b"]["recovery"] == pytest.approx(440 / 496)
    for info in doc["part_b"]["classifiers"].values():
        assert info["identity_ok"] is True and info["missing"] == 56
    assert doc["cost"]["planned_calls"] == 85808 and doc["cost"]["api_cap_usd"] == 0.0
    assert doc["cost"]["gpu_hours"] == 6.0
    assert doc["cost"]["realized_calls"] == 56 * 496 + 496 + 2 * 440
    assert doc["provenance"]["all_dirty_false"] is True and len(doc["provenance"]["manifests"]) == 4
    assert doc["headline"].startswith("Across 56 cosmetic prompt-format configurations on 496 FOMC sentences")
    assert "while FOMC-RoBERTa spans **0.0**" in doc["headline"]
    assert (out / "metrics.json").is_file() and (out / "REPORT.md").is_file()
    out2 = tmp_path / "report2"
    rb.build_report(inputs, out2, git_commit="real-style", generated_utc="2027-01-01T00:00:00Z")
    for path in sorted(out.rglob("*")):
        if path.is_file() and path.name != "metrics.json":
            rel = path.relative_to(out)
            assert (out2 / rel).read_bytes() == path.read_bytes(), rel
    ma = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    mb = json.loads((out2 / "metrics.json").read_text(encoding="utf-8"))
    ma.pop("generated_utc")
    mb.pop("generated_utc")
    assert ma == mb
