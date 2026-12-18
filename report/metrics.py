"""Part A and Part B metrics for finprompt (DESIGN §7, artifact 11 §2–§3).

Conventions
-----------
- Labels: ``0 = dovish, 1 = hawkish, 2 = neutral``.
- A prediction is ``None`` when the output was unparsed. An unparsed prediction
  is always incorrect and is never a false positive for any class.
- ``gold`` and ``pred`` are plain sequences of equal length ``n >= 1``; empty
  input raises ``ValueError`` because every table reports ``n``.
- Metrics are per model / per classifier. Nothing here pools models.
- All returned values are plain Python objects (JSON-serialisable).

Part B decomposition (exact identity)
-------------------------------------
Let ``M`` be the number of missing examples and ``A = N - M`` the aligned ones.
Clean and extracted correctness are defined for all ``N`` examples with
missing alignment counted as an extracted-side error. Then

    Δ = E2E − E_clean = (missing_clean_right + net_flips) / N

where ``missing_clean_right`` counts missing examples whose clean prediction was
correct, and ``net_flips = b − c`` with ``b`` = aligned clean-right →
extracted-wrong and ``c`` = aligned clean-wrong → extracted-right. A missing
example whose clean prediction was already wrong adds no error, so the
shortcut ``(M + net_flips) / N`` holds exactly when ``missing_clean_wrong == 0``
(reported as ``identity_shortcut_ok``).
"""
from __future__ import annotations

import math
import re
import string
import unicodedata
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from report import stats

LABELS: tuple[int, ...] = (0, 1, 2)
LABEL_NAMES: dict[int, str] = {0: "dovish", 1: "hawkish", 2: "neutral"}
LABEL_ORDER: dict[str, int] = {name: i for i, name in enumerate(LABEL_NAMES.values())}
SHARE_KEYS: tuple[str, ...] = ("dovish", "hawkish", "neutral", "unparsed")
_IDENTITY_TOL = 1e-12

# --------------------------------------------------------------------- helpers


def _is_int_like(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _check_label(value: Any, *, allow_none: bool, name: str) -> int | None:
    if value is None and allow_none:
        return None
    if _is_int_like(value) and int(value) in LABELS:
        return int(value)
    allowed = f"{LABELS}" + (" or None" if allow_none else "")
    raise ValueError(f"{name} must be one of {allowed}; got {value!r}")


def _check_pair(gold: Sequence[int], pred: Sequence[int | None]) -> tuple[list[int], list[int | None]]:
    g_list = list(gold)
    p_list = list(pred)
    if len(g_list) != len(p_list):
        raise ValueError(f"gold and pred must have equal length; got {len(g_list)} and {len(p_list)}")
    if not g_list:
        raise ValueError("input is empty: n must be >= 1")
    g_clean = [_check_label(g, allow_none=False, name="gold label") for g in g_list]
    p_clean = [_check_label(p, allow_none=True, name="predicted label") for p in p_list]
    return [int(g) for g in g_clean], p_clean  # type: ignore[arg-type]


def _correct_vector(gold: list[int], pred: list[int | None]) -> list[int]:
    return [1 if (p is not None and p == g) else 0 for g, p in zip(gold, pred, strict=True)]


def _resolve_order(
    preds_by_config: Mapping[str, Sequence[int | None]], config_order: Sequence[str] | None
) -> list[str]:
    if not preds_by_config:
        raise ValueError("preds_by_config is empty")
    if config_order is None:
        return list(preds_by_config.keys())
    order = list(config_order)
    if not order:
        raise ValueError("config_order is empty")
    if len(set(order)) != len(order):
        raise ValueError("config_order contains duplicate config ids")
    missing = [cid for cid in order if cid not in preds_by_config]
    if missing:
        raise ValueError(f"config_order ids missing from preds_by_config: {missing}")
    if len(order) != len(preds_by_config):
        extra = [cid for cid in preds_by_config if cid not in set(order)]
        raise ValueError(f"preds_by_config has ids missing from config_order: {extra}")
    return order


def _majority_from_counts(counts: Mapping[int, int]) -> int:
    """Label id with the largest count; ties break to the lowest label id (0, 1, 2)."""
    return max(LABELS, key=lambda k: (counts.get(k, 0), -k))


# ------------------------------------------------------------------ Part A


def accuracy(gold: Sequence[int], pred: Sequence[int | None]) -> float:
    """Fraction correct; unparsed (``None``) predictions count as incorrect."""
    g, p = _check_pair(gold, pred)
    return float(sum(_correct_vector(g, p)) / len(g))


def per_class_prf(gold: Sequence[int], pred: Sequence[int | None]) -> dict[int, dict[str, float | int]]:
    """Per-class precision, recall, F1 and support.

    ``TP = #(gold==k, pred==k)``; ``FP = #(gold!=k, pred==k)``;
    ``FN = #(gold==k, pred!=k)`` (unparsed predictions included in ``FN``);
    ``F1 = 2TP / (2TP + FP + FN)`` (0.0 when the denominator is 0).
    """
    g, p = _check_pair(gold, pred)
    out: dict[int, dict[str, float | int]] = {}
    for k in LABELS:
        support = sum(1 for label in g if label == k)
        tp = sum(1 for gl, pl in zip(g, p, strict=True) if gl == k and pl == k)
        fp = sum(1 for gl, pl in zip(g, p, strict=True) if gl != k and pl == k)
        fn = sum(1 for gl, pl in zip(g, p, strict=True) if gl == k and pl != k)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        denom = 2 * tp + fp + fn
        f1 = (2 * tp / denom) if denom > 0 else 0.0
        out[k] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "support": int(support),
        }
    return out


def weighted_f1(gold: Sequence[int], pred: Sequence[int | None]) -> float:
    """Support-weighted mean per-class F1 (unparsed predictions lower recall)."""
    g, p = _check_pair(gold, pred)
    prf = per_class_prf(g, p)
    n = len(g)
    return float(sum((prf[k]["support"] / n) * float(prf[k]["f1"]) for k in LABELS))


def accuracy_table(
    gold: Sequence[int],
    preds_by_config: Mapping[str, Sequence[int | None]],
    config_order: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Per-config accuracy, correct count and unparsed count."""
    g0, _ = _check_pair(gold, [None] * len(list(gold)))
    order = _resolve_order(preds_by_config, config_order)
    rows: list[dict[str, Any]] = []
    for cid in order:
        g, p = _check_pair(g0, preds_by_config[cid])
        corr = sum(_correct_vector(g, p))
        rows.append(
            {
                "config_id": cid,
                "n": len(g),
                "accuracy": float(corr / len(g)),
                "correct": int(corr),
                "unparsed": int(sum(1 for x in p if x is None)),
            }
        )
    return rows


def spread_summary(
    gold: Sequence[int],
    preds_by_config: Mapping[str, Sequence[int | None]],
    config_order: Sequence[str] | None = None,
    indices: Any = None,
    level: float = 95.0,
) -> dict[str, Any]:
    """Accuracy spread (max − min, pp) with paired-bootstrap CI.

    ``best``/``worst`` carry the primary config (first in ``config_order``
    among ties), the tie count and the tied ids. Ties are detected on exact
    correct counts. The CI recomputes max and min accuracy inside every
    resample (config-selection uncertainty included).
    """
    order = _resolve_order(preds_by_config, config_order)
    g0, _ = _check_pair(gold, [None] * len(list(gold)))
    n = len(g0)
    correct_counts: dict[str, int] = {}
    matrix: list[list[int]] = []
    for cid in order:
        g, p = _check_pair(g0, preds_by_config[cid])
        vec = _correct_vector(g, p)
        matrix.append(vec)
        correct_counts[cid] = sum(vec)
    accs = {cid: correct_counts[cid] / n for cid in order}
    max_corr = max(correct_counts.values())
    min_corr = min(correct_counts.values())
    best_ids = [cid for cid in order if correct_counts[cid] == max_corr]
    worst_ids = [cid for cid in order if correct_counts[cid] == min_corr]
    spread_pp = (max_corr - min_corr) / n * 100.0
    if indices is None:
        indices = stats.bootstrap_indices(n, stats.BOOTSTRAP_RESAMPLES, stats.BOOTSTRAP_SEED)
    ci_lo, ci_hi = stats.bootstrap_spread_ci(matrix, indices, level=level)
    return {
        "n": n,
        "n_configs": len(order),
        "best": {
            "config_id": best_ids[0],
            "accuracy": float(accs[best_ids[0]]),
            "tie_count": len(best_ids),
            "tied_config_ids": best_ids,
        },
        "worst": {
            "config_id": worst_ids[0],
            "accuracy": float(accs[worst_ids[0]]),
            "tie_count": len(worst_ids),
            "tied_config_ids": worst_ids,
        },
        "spread_pp": float(spread_pp),
        "spread_ci95": [float(ci_lo), float(ci_hi)],
        "mean_accuracy": float(sum(accs.values()) / len(order)),
        "accuracy_by_config": {cid: float(accs[cid]) for cid in order},
    }


def ofat_contrasts(
    gold: Sequence[int],
    base_pred: Sequence[int | None],
    contrasts: Sequence[Any],
    alpha: float = 0.05,
) -> list[dict[str, Any]]:
    """OFAT contrasts vs base with exact McNemar p and Holm within the family.

    ``contrasts`` is a sequence of ``(factor, level, config_id, pred)`` tuples
    or dicts with those four keys (``pred`` is a prediction sequence aligned to
    ``gold``). For each contrast:
    ``delta_pp = (Acc(cfg) - Acc(base)) * 100``,
    ``b = #(base wrong, cfg right)``, ``c = #(base right, cfg wrong)``,
    ``p_raw = exact_mcnemar(b, c)``, then Holm–Bonferroni across all contrasts
    passed in one call (the 15 non-base OFAT contrasts of one model).
    """
    g0, base = _check_pair(gold, base_pred)
    base_corr = _correct_vector(g0, base)
    base_acc = sum(base_corr) / len(g0)
    items: list[dict[str, Any]] = []
    if not contrasts:
        raise ValueError("contrasts is empty")
    seen_cfg: set[str] = set()
    for entry in contrasts:
        if isinstance(entry, Mapping):
            factor = entry.get("factor")
            level = entry.get("level")
            cid = entry.get("config_id")
            pred = entry.get("pred")
        else:
            try:
                factor, level, cid, pred = entry
            except (TypeError, ValueError) as exc:
                raise ValueError("each contrast must be (factor, level, config_id, pred)") from exc
        if not isinstance(factor, str) or not factor or not isinstance(level, str) or not level:
            raise ValueError(f"contrast factor/level must be non-empty strings; got {factor!r}, {level!r}")
        if not isinstance(cid, str) or not cid:
            raise ValueError(f"contrast config_id must be a non-empty string; got {cid!r}")
        if cid in seen_cfg:
            raise ValueError(f"duplicate contrast config_id {cid!r}")
        seen_cfg.add(cid)
        g, p = _check_pair(g0, pred)
        corr = _correct_vector(g, p)
        acc = sum(corr) / len(g)
        b = sum(1 for bc, cc in zip(base_corr, corr, strict=True) if bc == 0 and cc == 1)
        c = sum(1 for bc, cc in zip(base_corr, corr, strict=True) if bc == 1 and cc == 0)
        items.append(
            {
                "factor": factor,
                "level": level,
                "config_id": cid,
                "n": len(g),
                "accuracy": float(acc),
                "base_accuracy": float(base_acc),
                "delta_pp": float((acc - base_acc) * 100.0),
                "b": int(b),
                "c": int(c),
                "p_raw": float(stats.exact_mcnemar(b, c)),
            }
        )
    holm = stats.holm_bonferroni([row["p_raw"] for row in items], alpha=alpha)
    for row, adj in zip(items, holm, strict=True):
        row["p_holm"] = float(adj["p_adj"])
        row["reject_holm"] = bool(adj["reject"])
    return items


def factor_ranges(
    contrasts: Sequence[Mapping[str, Any]],
    levels_by_factor: Mapping[str, Sequence[str]],
    base_level_by_factor: Mapping[str, str],
) -> list[dict[str, Any]]:
    """OFAT factor ranges (pp) with ranked factors.

    ``levels_by_factor`` lists every level of each factor (including base) in
    canonical order; ``base_level_by_factor`` names the base level. The base
    level has Δ = 0 pp. ``range_pp = max Δ − min Δ`` over all levels; rank is
    1-based by ``(-range_pp, factor)``. Level ties resolve to the earliest
    level in ``levels_by_factor``.
    """
    if not levels_by_factor:
        raise ValueError("levels_by_factor is empty")
    lookup: dict[tuple[str, str], float] = {}
    for row in contrasts:
        key = (row["factor"], row["level"])
        if key in lookup:
            raise ValueError(f"duplicate contrast for factor={key[0]!r}, level={key[1]!r}")
        lookup[key] = float(row["delta_pp"])
    results: list[dict[str, Any]] = []
    for factor, levels_seq in levels_by_factor.items():
        levels = list(levels_seq)
        if not levels:
            raise ValueError(f"factor {factor!r} has no levels")
        if len(set(levels)) != len(levels):
            raise ValueError(f"factor {factor!r} has duplicate levels")
        if factor not in base_level_by_factor:
            raise ValueError(f"factor {factor!r} has no base level")
        base_level = base_level_by_factor[factor]
        if base_level not in levels:
            raise ValueError(f"base level {base_level!r} is not a level of factor {factor!r}")
        deltas: dict[str, float] = {}
        for level in levels:
            if level == base_level:
                if (factor, level) in lookup and abs(lookup[(factor, level)]) > 1e-12:
                    raise ValueError(f"base contrast {factor}={level} must have delta 0")
                deltas[level] = 0.0
            else:
                if (factor, level) not in lookup:
                    raise ValueError(f"missing contrast for factor={factor!r}, level={level!r}")
                deltas[level] = lookup[(factor, level)]
        max_level = levels[0]
        min_level = levels[0]
        for level in levels[1:]:
            if deltas[level] > deltas[max_level]:
                max_level = level
            if deltas[level] < deltas[min_level]:
                min_level = level
        results.append(
            {
                "factor": factor,
                "base_level": base_level,
                "range_pp": float(deltas[max_level] - deltas[min_level]),
                "min_level": min_level,
                "min_delta_pp": float(deltas[min_level]),
                "max_level": max_level,
                "max_delta_pp": float(deltas[max_level]),
                "levels": {level: float(deltas[level]) for level in levels},
            }
        )
    results.sort(key=lambda row: (-row["range_pp"], row["factor"]))
    for rank, row in enumerate(results, start=1):
        row["rank"] = rank
    return results


def _shares_from_counts(counts: Mapping[int, int], unparsed: int, n: int) -> dict[str, float]:
    out = {LABEL_NAMES[k]: float(counts.get(k, 0) / n) for k in LABELS}
    out["unparsed"] = float(unparsed / n)
    return out


def label_shares(gold: Sequence[int], pred: Sequence[int | None]) -> dict[str, float]:
    """Predicted label shares plus the unparsed share (the four sum to 1)."""
    g, p = _check_pair(gold, pred)
    counts = {k: sum(1 for x in p if x == k) for k in LABELS}
    unparsed = sum(1 for x in p if x is None)
    return _shares_from_counts(counts, unparsed, len(g))


def label_shift(
    gold: Sequence[int],
    base_pred: Sequence[int | None],
    preds_by_config: Mapping[str, Sequence[int | None]],
    config_order: Sequence[str] | None = None,
    gold_majority_label: int | None = None,
) -> dict[str, Any]:
    """Label-distribution shift of every config relative to base.

    - ``shares``: predicted shares of dovish/hawkish/neutral + unparsed.
    - ``delta_pp``: share difference vs base in pp for the three labels.
    - ``tvd_pp``: ``100 * 0.5 * sum_k |share_k(cfg) - share_k(base)|`` over the
      three label classes only (unparsed excluded).
    - ``flip_rate_pct``: ``100 * mean(pred_cfg != base_pred)`` with
      ``Optional[int]`` inequality: an unparsed prediction never equals a label;
      two unparsed predictions do not count as a flip.
    - ``predicted_majority``: argmax over the three label shares (ties break to
      the lowest label id 0, 1, 2); ``majority_differs_from_gold`` compares it
      with the gold majority (given or computed from ``gold``).
    """
    g0, base = _check_pair(gold, base_pred)
    n = len(g0)
    if gold_majority_label is None:
        gold_counts = {k: sum(1 for x in g0 if x == k) for k in LABELS}
        gold_major = _majority_from_counts(gold_counts)
    else:
        gold_major = int(_check_label(gold_majority_label, allow_none=False, name="gold_majority_label"))
    order = _resolve_order(preds_by_config, config_order)
    base_shares = label_shares(g0, base)
    base_deltas = {LABEL_NAMES[k]: 0.0 for k in LABELS}

    def _row(cid: str, pred: list[int | None]) -> dict[str, Any]:
        shares = label_shares(g0, pred)
        delta_pp = {
            LABEL_NAMES[k]: float((shares[LABEL_NAMES[k]] - base_shares[LABEL_NAMES[k]]) * 100.0) for k in LABELS
        }
        # TVD in pp = 100 * 0.5 * sum_k |share diff| = 0.5 * sum_k |delta_pp_k|.
        tvd_pp = 0.5 * sum(abs(delta_pp[LABEL_NAMES[k]]) for k in LABELS)
        flips = sum(1 for cfg_p, base_p in zip(pred, base, strict=True) if cfg_p != base_p)
        counts = {k: sum(1 for x in pred if x == k) for k in LABELS}
        majority_id = _majority_from_counts(counts)
        return {
            "config_id": cid,
            "n": n,
            "shares": {key: float(shares[key]) for key in SHARE_KEYS},
            "delta_pp": delta_pp,
            "tvd_pp": float(tvd_pp),
            "flip_rate_pct": float(flips / n * 100.0),
            "predicted_majority": LABEL_NAMES[majority_id],
            "predicted_majority_share": float(shares[LABEL_NAMES[majority_id]]),
            "majority_differs_from_gold": bool(majority_id != gold_major),
        }

    per_config = [_row(cid, _check_pair(g0, preds_by_config[cid])[1]) for cid in order]
    return {
        "n": n,
        "gold_majority": LABEL_NAMES[gold_major],
        "base_shares": {key: float(base_shares[key]) for key in SHARE_KEYS},
        "base_delta_pp": base_deltas,
        "per_config": per_config,
        "max_tvd_pp": float(max(row["tvd_pp"] for row in per_config)),
    }


def random_grid_residuals(
    base_accuracy: float,
    accuracy_by_config: Mapping[str, float],
    deltas_by_factor_level: Mapping[str, Mapping[str, float]],
    configs: Mapping[str, Mapping[str, str]],
) -> list[dict[str, Any]]:
    """Additive residual on the random grid (descriptive, exploratory).

    For config ``c`` with 8-key config dict ``configs[cid]``:
    ``additive_delta_pp = sum_f delta(f, c_f)`` (levels absent from
    ``deltas_by_factor_level`` contribute 0.0, i.e. base levels),
    ``additive_pred_pp = base_accuracy * 100 + additive_delta_pp``,
    ``residual_pp = (acc(c) - base_accuracy) * 100 - additive_delta_pp``.
    """
    if not (0.0 <= float(base_accuracy) <= 1.0):
        raise ValueError(f"base_accuracy must be in [0, 1]; got {base_accuracy!r}")
    if not configs:
        raise ValueError("configs is empty")
    missing_acc = [cid for cid in configs if cid not in accuracy_by_config]
    if missing_acc:
        raise ValueError(f"accuracy_by_config missing config ids: {missing_acc}")
    extra_acc = [cid for cid in accuracy_by_config if cid not in configs]
    if extra_acc:
        raise ValueError(f"accuracy_by_config has ids not in configs: {extra_acc}")
    base = float(base_accuracy)
    rows: list[dict[str, Any]] = []
    for cid, cfg in configs.items():
        if not isinstance(cfg, Mapping):
            raise ValueError(f"config {cid!r} must be a mapping of the 8 factor keys")
        acc = float(accuracy_by_config[cid])
        if not (0.0 <= acc <= 1.0):
            raise ValueError(f"accuracy for {cid!r} must be in [0, 1]; got {acc!r}")
        additive_delta = 0.0
        for factor, level in cfg.items():
            factor_deltas = deltas_by_factor_level.get(factor, {})
            additive_delta += float(factor_deltas.get(level, 0.0))
        delta_pp = (acc - base) * 100.0
        rows.append(
            {
                "config_id": cid,
                "accuracy": acc,
                "delta_pp": float(delta_pp),
                "additive_delta_pp": float(additive_delta),
                "additive_pred_pp": float(base * 100.0 + additive_delta),
                "residual_pp": float(delta_pp - additive_delta),
                "abs_residual_pp": float(abs(delta_pp - additive_delta)),
            }
        )
    return rows


def residual_summary(residual_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Mean, mean |·|, max |·| and the five largest-|residual| configs."""
    rows = list(residual_rows)
    if not rows:
        raise ValueError("residual_rows is empty")
    residuals = [float(row["residual_pp"]) for row in rows]
    n = len(residuals)
    ordered = sorted(rows, key=lambda row: (-abs(float(row["residual_pp"])), str(row["config_id"])))
    top = [
        {
            "config_id": row["config_id"],
            "residual_pp": float(row["residual_pp"]),
            "accuracy": float(row["accuracy"]) if "accuracy" in row else None,
        }
        for row in ordered[:5]
    ]
    return {
        "n_configs": n,
        "mean_residual_pp": float(sum(residuals) / n),
        "mean_abs_residual_pp": float(sum(abs(x) for x in residuals) / n),
        "max_abs_residual_pp": float(max(abs(x) for x in residuals)),
        "top5": top,
    }


def anchor_invariance(pred_vectors: Sequence[Sequence[int | None]]) -> tuple[int | None, ...]:
    """Assert the anchor prediction vector is identical across configs.

    Returns the single shared vector; raises ``ValueError`` if any two vectors
    differ or the input is empty.
    """
    vectors = [tuple(list(v)) for v in pred_vectors]
    if not vectors:
        raise ValueError("pred_vectors is empty")
    first = vectors[0]
    if not first:
        raise ValueError("anchor prediction vectors are empty")
    for i, vec in enumerate(vectors[1:], start=1):
        if len(vec) != len(first):
            raise ValueError(f"anchor vector {i} has length {len(vec)} != {len(first)}")
        if vec != first:
            raise ValueError(f"anchor predictions differ between config 0 and config {i}")
    return first


# ------------------------------------------------------------------ Part B

_QUOTE_MAP = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u2032": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u201f": '"',
        "\u2033": '"',
        "\u00ab": '"',
        "\u00bb": '"',
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2015": "-",
        "\u2212": "-",
        "\u2043": "-",
        "\u00a0": " ",
    }
)
_SURROUND = string.punctuation + " \t\n\r\f\v"
_WS_RE = re.compile(r"\s+")


def normalize_for_matching(text: str) -> str:
    """Normalisation used only for alignment matching and CER.

    Unicode NFKC, lowercase, curly quotes/apostrophes to ASCII, dashes to
    ``-``, collapse whitespace, strip surrounding punctuation and quotation
    marks. Never fed to a model.
    """
    if not isinstance(text, str):
        raise ValueError(f"text must be a string; got {type(text).__name__}")
    out = unicodedata.normalize("NFKC", text).translate(_QUOTE_MAP).lower()
    out = _WS_RE.sub(" ", out).strip()
    out = out.strip(_SURROUND)
    out = _WS_RE.sub(" ", out).strip()
    return out


def edit_counts(a: str, b: str) -> tuple[int, int, int, int]:
    """Levenshtein edit counts from ``a`` to ``b``: ``(ins, del, sub, distance)``.

    ``ins`` = characters added to ``a``, ``del`` = characters removed from ``a``,
    ``sub`` = substitutions; ``distance = ins + del + sub``. Backtracking is
    deterministic with priority match > substitution > deletion > insertion.
    """
    if not isinstance(a, str) or not isinstance(b, str):
        raise ValueError("edit_counts expects two strings")
    m, n = len(a), len(b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        ai = a[i - 1]
        row = dp[i]
        prev = dp[i - 1]
        for j in range(1, n + 1):
            if ai == b[j - 1]:
                row[j] = prev[j - 1]
            else:
                row[j] = 1 + min(prev[j - 1], prev[j], row[j - 1])
    i, j = m, n
    ins = dels = sub = 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and a[i - 1] == b[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            sub += 1
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            dels += 1
            i -= 1
        elif j > 0 and dp[i][j] == dp[i][j - 1] + 1:
            ins += 1
            j -= 1
        else:  # pragma: no cover - DP invariant
            raise RuntimeError("edit_counts backtracking failed")
    distance = dp[m][n]
    if ins + dels + sub != distance:  # pragma: no cover - DP invariant
        raise RuntimeError("edit_counts counts do not sum to the edit distance")
    return int(ins), int(dels), int(sub), int(distance)


def cer(clean: str, extracted: str) -> tuple[float, int, int, int]:
    """Character error rate and edit counts for one aligned pair.

    Both strings are normalised with :func:`normalize_for_matching` first.
    ``CER = Levenshtein(clean_norm, extracted_norm) / max(len(clean_norm), len(extracted_norm))``.
    Returns ``(cer, ins, dels, sub)``; both empty gives ``0.0``; one empty
    gives ``1.0``.
    """
    nc = normalize_for_matching(clean)
    ne = normalize_for_matching(extracted)
    ins, dels, sub, dist = edit_counts(nc, ne)
    denom = max(len(nc), len(ne))
    value = 0.0 if denom == 0 else dist / denom
    return float(value), int(ins), int(dels), int(sub)


def cer_summary(cers: Sequence[float]) -> dict[str, float | int]:
    """Mean, median and p90 (NumPy linear percentile) of per-pair CER values."""
    arr = np.asarray(list(cers), dtype=float)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("cer_summary needs at least one CER value")
    if not np.all(np.isfinite(arr)):
        raise ValueError("CER values must be finite")
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "p90": float(np.percentile(arr, 90)),
    }


def recovery_rate(aligned_flags: Sequence[Any]) -> dict[str, Any]:
    """Aligned / n recovery rate with Wilson 95% CI."""
    flags = _check_flags(aligned_flags)
    n = len(flags)
    aligned = sum(flags)
    lo, hi = stats.wilson_ci(aligned, n)
    return {
        "n": n,
        "aligned": int(aligned),
        "missing": int(n - aligned),
        "recovery": float(aligned / n),
        "ci95": [float(lo), float(hi)],
    }


def _check_flags(flags: Sequence[Any]) -> list[int]:
    out: list[int] = []
    for i, value in enumerate(flags):
        if isinstance(value, (bool, np.bool_)):
            out.append(1 if value else 0)
        elif _is_int_like(value) and int(value) in (0, 1):
            out.append(int(value))
        else:
            raise ValueError(f"aligned_flags[{i}] must be a bool or 0/1; got {value!r}")
    if not out:
        raise ValueError("aligned_flags is empty: n must be >= 1")
    return out


def decomposition(
    gold: Sequence[int],
    clean_pred: Sequence[int | None],
    extracted_pred: Sequence[int | None],
    aligned_flags: Sequence[Any],
    indices: Any = None,
    level: float = 95.0,
) -> dict[str, Any]:
    """Part B paired error decomposition for one classifier.

    ``extracted_pred`` holds the extracted-side prediction for each example
    (``None`` is allowed for missing examples or unparsed outputs). Missing
    alignment (``aligned_flags[i]`` false) always counts as an extracted-side
    error in ``E2E``. Unparsed predictions count as wrong on either side.

    Flip counts are restricted to aligned examples:
    ``flips.clean_right_to_extracted_wrong`` = b,
    ``flips.clean_wrong_to_extracted_right`` = c, ``net_flips = b - c``.
    Missing examples are split into ``missing_clean_right`` (adds extraction
    error) and ``missing_clean_wrong`` (already wrong, adds no error).

    ``identity_ok`` asserts the exact identity
    ``E2E − E_clean == (missing_clean_right + net_flips) / n`` (tolerance 1e-12).
    ``identity_shortcut_ok`` asserts the literal ``(missing + net_flips) / n``
    form, which is true exactly when ``missing_clean_wrong == 0``.

    ``mcnemar_aligned`` uses artifact 11 §4 orientation with A = clean and
    B = extracted: ``b`` = clean wrong & extracted right, ``c`` = clean right &
    extracted wrong, ``p`` = exact two-sided McNemar over aligned examples only.
    """
    g, clean = _check_pair(gold, clean_pred)
    n = len(g)
    if len(list(extracted_pred)) != n:
        raise ValueError("extracted_pred must have the same length as gold")
    _, ext = _check_pair(g, extracted_pred)
    aligned = _check_flags(aligned_flags)
    if len(aligned) != n:
        raise ValueError(f"aligned_flags length {len(aligned)} != n {n}")

    clean_ok = _correct_vector(g, clean)
    ext_ok = [1 if (aligned[i] and ext[i] is not None and ext[i] == g[i]) else 0 for i in range(n)]

    e_clean = 1.0 - sum(clean_ok) / n
    e2e = 1.0 - sum(ext_ok) / n
    delta = e2e - e_clean

    missing_idx = [i for i in range(n) if not aligned[i]]
    missing = len(missing_idx)
    missing_clean_right = sum(1 for i in missing_idx if clean_ok[i] == 1)
    missing_clean_wrong = missing - missing_clean_right

    b = sum(1 for i in range(n) if aligned[i] and clean_ok[i] == 1 and ext_ok[i] == 0)
    c = sum(1 for i in range(n) if aligned[i] and clean_ok[i] == 0 and ext_ok[i] == 1)
    net_flips = b - c

    exact_residual = delta - (missing_clean_right + net_flips) / n
    identity_ok = abs(exact_residual) <= _IDENTITY_TOL
    shortcut_residual = delta - (missing + net_flips) / n
    identity_shortcut_ok = abs(shortcut_residual) <= _IDENTITY_TOL

    clean_error = [1 - x for x in clean_ok]
    ext_error = [1 - x for x in ext_ok]
    if indices is None:
        indices = stats.bootstrap_indices(n, stats.BOOTSTRAP_RESAMPLES, stats.BOOTSTRAP_SEED)
    ci_lo, ci_hi = stats.bootstrap_delta_ci(clean_error, ext_error, indices, level=level)

    aligned_n = n - missing
    if aligned_n > 0:
        e_clean_a = sum(1 - clean_ok[i] for i in range(n) if aligned[i]) / aligned_n
        e2e_a = sum(1 - ext_ok[i] for i in range(n) if aligned[i]) / aligned_n
        aligned_only: dict[str, Any] = {
            "n": aligned_n,
            "e_clean": float(e_clean_a),
            "e2e": float(e2e_a),
            "delta_pp": float((e2e_a - e_clean_a) * 100.0),
        }
    else:
        aligned_only = {"n": 0, "e_clean": None, "e2e": None, "delta_pp": None}

    # McNemar over aligned pairs only, orientation A = clean, B = extracted.
    mcn_b = c  # clean wrong, extracted right
    mcn_c = b  # clean right, extracted wrong
    mcnemar_aligned = {
        "b": int(mcn_b),
        "c": int(mcn_c),
        "p": float(stats.exact_mcnemar(mcn_b, mcn_c)),
    }

    rec = recovery_rate([bool(x) for x in aligned])
    return {
        "n": n,
        "aligned": int(aligned_n),
        "missing": int(missing),
        "missing_share": float(missing / n),
        "missing_clean_right": int(missing_clean_right),
        "missing_clean_wrong": int(missing_clean_wrong),
        "e_clean": float(e_clean),
        "e2e": float(e2e),
        "delta": float(delta),
        "delta_pp": float(delta * 100.0),
        "delta_ci95": [float(ci_lo), float(ci_hi)],
        "flips": {
            "clean_right_to_extracted_wrong": int(b),
            "clean_wrong_to_extracted_right": int(c),
        },
        "net_flips": int(net_flips),
        "identity_ok": bool(identity_ok),
        "identity_residual": float(exact_residual),
        "identity_shortcut_ok": bool(identity_shortcut_ok),
        "identity_shortcut_residual": float(shortcut_residual),
        "aligned_only": aligned_only,
        "mcnemar_aligned": mcnemar_aligned,
        "recovery": float(rec["recovery"]),
        "recovery_ci95": [float(x) for x in rec["ci95"]],
    }


def is_close(a: float, b: float, tol: float = 1e-12) -> bool:
    """Absolute floating-point comparison helper (used by tests and builders)."""
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b)) if math.isfinite(a) and math.isfinite(b) else False
