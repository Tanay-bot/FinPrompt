"""Statistical primitives for finprompt (DESIGN §7, artifact 11 §4).

Exact procedures:

- Wilson 95% CI (z = 1.96) for a proportion.
- Exact two-sided McNemar test with ``math.comb`` (no SciPy).
- Holm–Bonferroni step-down adjustment within a family of contrasts.
- Paired bootstrap: one matrix of resample indices shared across configs and
  models for a given analysis, 10,000 resamples, NumPy ``default_rng(20261218)``,
  percentile 95% CIs (2.5 / 97.5).

All public functions are deterministic, validate their inputs and return plain
Python floats/ints/bools/lists (numpy scalars are converted) so results can be
serialised to JSON. Invalid input raises ``ValueError``.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

BOOTSTRAP_SEED = 20261218
BOOTSTRAP_RESAMPLES = 10_000
_BOOTSTRAP_CHUNK = 250


def _nonneg_int(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a non-negative integer; got {value!r}")
    out = int(value)
    if out < 0:
        raise ValueError(f"{name} must be a non-negative integer; got {out}")
    return out


def _check_level(level: float) -> float:
    if isinstance(level, (bool, np.bool_)) or not isinstance(level, (int, float, np.integer, np.floating)):
        raise ValueError(f"level must be a number in (0, 100); got {level!r}")
    level = float(level)
    if not (0.0 < level < 100.0):
        raise ValueError(f"level must be in (0, 100); got {level}")
    return level


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion ``k / n`` (default 95%, z = 1.96)."""
    k = _nonneg_int(k, "k")
    n = _nonneg_int(n, "n")
    if n == 0:
        raise ValueError("wilson_ci needs n >= 1 (n=0 is undefined)")
    if k > n:
        raise ValueError(f"wilson_ci needs 0 <= k <= n; got k={k}, n={n}")
    if not (z > 0):
        raise ValueError(f"z must be positive; got {z!r}")
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = (p + z2 / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n)) / denom
    lo = max(0.0, centre - half)
    hi = min(1.0, centre + half)
    return float(lo), float(hi)


def exact_mcnemar(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value from discordant counts ``b`` and ``c``.

    ``n_d = b + c``; two-sided p = min(1, 2 * sum_{k=0}^{min(b, c)} C(n_d, k) / 2^n_d).
    Returns 1.0 when ``b = c = 0``.
    """
    b = _nonneg_int(b, "b")
    c = _nonneg_int(c, "c")
    n_d = b + c
    if n_d == 0:
        return 1.0
    tail = sum(math.comb(n_d, k) for k in range(min(b, c) + 1))
    p = 2.0 * (tail / (1 << n_d))
    return float(min(1.0, p))


def holm_bonferroni(p_values: Sequence[float], alpha: float = 0.05) -> list[dict[str, Any]]:
    """Holm–Bonferroni step-down adjustment.

    Returns one dict per input p-value, in input order:
    ``{"p_raw": float, "p_adj": float, "reject": bool}`` with
    ``p*_(i) = max_{j<=i} min(1, (m - j + 1) * p_(j))`` and
    ``reject = p_adj <= alpha``. Ties keep input order.
    """
    if isinstance(alpha, (bool, np.bool_)) or not isinstance(alpha, (int, float, np.integer, np.floating)):
        raise ValueError(f"alpha must be a number in (0, 1); got {alpha!r}")
    alpha = float(alpha)
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1); got {alpha}")
    raw: list[float] = []
    for i, value in enumerate(p_values):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
            raise ValueError(f"p_values[{i}] must be a number in [0, 1]; got {value!r}")
        p = float(value)
        if not (0.0 <= p <= 1.0) or math.isnan(p):
            raise ValueError(f"p_values[{i}] must be in [0, 1]; got {p}")
        raw.append(p)
    m = len(raw)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda idx: (raw[idx], idx))
    adjusted = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        factor = m - rank
        running = max(running, min(1.0, factor * raw[idx]))
        adjusted[idx] = running
    return [
        {"p_raw": float(raw[i]), "p_adj": float(adjusted[i]), "reject": bool(adjusted[i] <= alpha)}
        for i in range(m)
    ]


def bootstrap_indices(
    n: int,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> np.ndarray:
    """Shared resample index matrix of shape ``(n_resamples, n)``.

    Draws ``integers(0, n, size=(n_resamples, n))`` from
    ``numpy.random.default_rng(seed)``. Use the same matrix across configs and
    models for a paired analysis.
    """
    n = _nonneg_int(n, "n")
    n_resamples = _nonneg_int(n_resamples, "n_resamples")
    if n == 0:
        raise ValueError("bootstrap_indices needs n >= 1")
    if n_resamples == 0:
        raise ValueError("bootstrap_indices needs n_resamples >= 1")
    rng = np.random.default_rng(int(seed))
    return rng.integers(0, n, size=(n_resamples, n))


def validate_indices(indices: Any, n: int) -> np.ndarray:
    """Validate a 2-D integer resample matrix against ``n`` examples."""
    n = _nonneg_int(n, "n")
    if n == 0:
        raise ValueError("n must be >= 1")
    arr = np.asarray(indices)
    if arr.ndim != 2:
        raise ValueError(f"indices must be 2-D (n_resamples, n); got ndim={arr.ndim}")
    if arr.shape[0] < 1:
        raise ValueError("indices must contain at least one resample")
    if arr.shape[1] != n:
        raise ValueError(f"indices second dimension {arr.shape[1]} != n {n}")
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"indices must have an integer dtype; got {arr.dtype}")
    if int(arr.min()) < 0 or int(arr.max()) >= n:
        raise ValueError(f"indices values must lie in [0, {n})")
    return arr.astype(np.intp, copy=False)


def percentile_ci(samples: Sequence[float] | np.ndarray, level: float = 95.0) -> tuple[float, float]:
    """Percentile confidence interval (default 95% -> 2.5 / 97.5 percentiles)."""
    level = _check_level(level)
    arr = np.asarray(samples, dtype=float).ravel()
    if arr.size == 0:
        raise ValueError("percentile_ci needs at least one sample")
    if not np.all(np.isfinite(arr)):
        raise ValueError("percentile_ci samples must be finite")
    tail = (100.0 - level) / 2.0
    lo, hi = np.percentile(arr, [tail, 100.0 - tail])
    return float(lo), float(hi)


def bootstrap_mean_ci(values: Sequence[float], indices: Any, level: float = 95.0) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean of 1-D ``values`` (no re-scaling)."""
    level = _check_level(level)
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("values must be a non-empty 1-D sequence")
    if not np.all(np.isfinite(arr)):
        raise ValueError("values must be finite")
    idx = validate_indices(indices, arr.size)
    samples: list[np.ndarray] = []
    for start in range(0, idx.shape[0], _BOOTSTRAP_CHUNK):
        chunk = idx[start : start + _BOOTSTRAP_CHUNK]
        samples.append(arr[chunk].mean(axis=1))
    return percentile_ci(np.concatenate(samples), level)


def bootstrap_spread_ci(
    correct_matrix: Any,
    indices: Any,
    level: float = 95.0,
) -> tuple[float, float]:
    """Paired-bootstrap 95% CI for the accuracy spread (max − min) in pp.

    ``correct_matrix`` has shape ``(n_configs, n_examples)`` with 0/1 or bool
    correctness. Inside each resample the per-config accuracy is recomputed and
    the spread ``(max_c Acc - min_c Acc) * 100`` is taken, so the interval
    includes config-selection uncertainty. One config gives (0.0, 0.0).
    """
    level = _check_level(level)
    mat = np.asarray(correct_matrix, dtype=float)
    if mat.ndim != 2:
        raise ValueError(f"correct_matrix must be 2-D (n_configs, n); got ndim={mat.ndim}")
    n_configs, n = mat.shape
    if n_configs < 1 or n < 1:
        raise ValueError("correct_matrix must have n_configs >= 1 and n >= 1")
    if not np.all(np.isfinite(mat)):
        raise ValueError("correct_matrix values must be finite")
    idx = validate_indices(indices, n)
    if n_configs == 1:
        return 0.0, 0.0
    spreads: list[np.ndarray] = []
    for start in range(0, idx.shape[0], _BOOTSTRAP_CHUNK):
        chunk = idx[start : start + _BOOTSTRAP_CHUNK]
        accs = mat[:, chunk].mean(axis=2) * 100.0  # (n_configs, chunk_size)
        spreads.append(accs.max(axis=0) - accs.min(axis=0))
    return percentile_ci(np.concatenate(spreads), level)


def bootstrap_delta_ci(
    clean_error: Any,
    extracted_error: Any,
    indices: Any,
    level: float = 95.0,
) -> tuple[float, float]:
    """Paired-bootstrap 95% CI for Part B Δ = (E2E − E_clean) in pp.

    ``clean_error`` and ``extracted_error`` are length-``n`` binary arrays
    (1 = wrong, 0 = right); missing alignment must already be coded as 1 in
    ``extracted_error``. Inside each resample
    ``delta = mean(extracted_error) - mean(clean_error)`` (× 100 pp).
    """
    level = _check_level(level)
    clean = np.asarray(clean_error)
    ext = np.asarray(extracted_error)
    if clean.ndim != 1 or ext.ndim != 1:
        raise ValueError("clean_error and extracted_error must be 1-D")
    if clean.size == 0 or clean.size != ext.size:
        raise ValueError("clean_error and extracted_error must have equal length >= 1")
    clean = _validate_binary(clean, "clean_error")
    ext = _validate_binary(ext, "extracted_error")
    idx = validate_indices(indices, clean.size)
    diff = ext - clean
    samples: list[np.ndarray] = []
    for start in range(0, idx.shape[0], _BOOTSTRAP_CHUNK):
        chunk = idx[start : start + _BOOTSTRAP_CHUNK]
        samples.append(diff[chunk].mean(axis=1) * 100.0)
    return percentile_ci(np.concatenate(samples), level)


def _validate_binary(arr: np.ndarray, name: str) -> np.ndarray:
    if arr.dtype == np.bool_:
        return arr.astype(float)
    try:
        out = arr.astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain only 0/1 values") from exc
    if not np.all(np.isfinite(out)) or not np.all((out == 0.0) | (out == 1.0)):
        raise ValueError(f"{name} must contain only 0/1 values")
    return out
