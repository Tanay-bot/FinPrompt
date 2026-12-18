"""Known-answer tests for report.metrics and report.stats (T13–T15, W2).

Synthetic predictions only: no dataset text, no network, no GPU. All expected
numbers are hand-computed in the comments beside each assertion.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from report import metrics, stats  # noqa: E402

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
