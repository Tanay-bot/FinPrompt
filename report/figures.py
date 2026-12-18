"""Deterministic SVG figures for finprompt reports (artifact 11 §6; DESIGN §9).

Four figures are produced with matplotlib's Agg backend, fixed figure sizes,
fixed bundled fonts (DejaVu Sans), a fixed SVG hash salt and no timestamps, so
rebuilding from the same analytics gives byte-identical files. Labels use model
and classifier slot ids only; no dataset sentence ever appears in a figure.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

FIGURE_ORDER: tuple[str, ...] = ("f1_spread", "f2_ofat", "f3_label_shift", "f4_decomposition")
MODEL_COLORS: tuple[str, ...] = ("#1f4e79", "#2e75b6", "#9dc3e6", "#7f7f7f", "#c55a11", "#548235")
LABEL_COLORS: dict[str, str] = {"dovish": "#2e75b6", "hawkish": "#c55a11", "neutral": "#7f7f7f"}
_FIGSIZE = (7.2, 4.2)
_DPI = 100


def _rc() -> dict[str, Any]:
    return {
        "svg.hashsalt": "finprompt-1.0",
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }


def _new_fig(plt: Any, *, figsize: tuple[float, float] = _FIGSIZE) -> Any:
    fig, ax = plt.subplots(figsize=figsize, dpi=_DPI)
    return fig, ax


def _save(plt: Any, fig: Any, path: Path) -> Path:
    fig.savefig(path, format="svg", metadata={"Date": None})
    plt.close(fig)
    return path


def _fig_spread(plt: Any, analytics: dict[str, Any], path: Path) -> Path:
    slots = list(analytics["model_order"])
    fig, ax = _new_fig(plt)
    ys = list(range(len(slots)))[::-1]
    for y, slot in zip(ys, slots, strict=True):
        mm = analytics["models"][slot]
        g = mm["grid_summaries"]["all56"]
        worst = float(g["worst"]["accuracy"]) * 100.0
        best = float(g["best"]["accuracy"]) * 100.0
        base = float(mm["base_accuracy"]) * 100.0
        ax.plot([worst, best], [y, y], color="#4a5568", linewidth=2.0, zorder=1)
        ax.scatter([worst], [y], color="#c53030", s=34, zorder=3, label="worst" if y == ys[0] else None)
        ax.scatter([best], [y], color="#2f855a", s=34, zorder=3, label="best" if y == ys[0] else None)
        ax.scatter([base], [y], color="#1a202c", marker="D", s=28, zorder=4, label="base" if y == ys[0] else None)
        lo, hi = g["spread_ci95"]
        ax.text(
            1.01, y,
            f"spread {float(g['spread_pp']):.1f} pp [{float(lo):.1f}, {float(hi):.1f}]",
            transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=9,
        )
    ax.set_yticks(ys)
    ax.set_yticklabels(slots)
    ax.set_xlabel("Accuracy (%)")
    ax.set_title("Accuracy range across 56 configs (worst to best)")
    ax.set_xlim(0.0, 100.0)
    ax.legend(loc="lower right", ncol=3, fontsize=8)
    fig.tight_layout()
    fig.subplots_adjust(right=0.70)
    return _save(plt, fig, path)


def _fig_ofat(plt: Any, analytics: dict[str, Any], path: Path) -> Path:
    slots = list(analytics["model_order"])
    first = analytics["models"][slots[0]]
    factors = list(first["ofat"]["levels_by_factor"].keys())
    fig, ax = _new_fig(plt, figsize=(7.2, 4.6))
    n_models = max(1, len(slots))
    bar_h = 0.8 / n_models
    ys = list(range(len(factors)))[::-1]
    for m_idx, slot in enumerate(slots):
        ranges = {r["factor"]: float(r["range_pp"]) for r in analytics["models"][slot]["ofat"]["ranges"]}
        vals = [ranges.get(f, 0.0) for f in factors]
        offsets = [y + (m_idx - (n_models - 1) / 2.0) * bar_h for y in ys]
        ax.barh(offsets, vals, height=bar_h, color=MODEL_COLORS[m_idx % len(MODEL_COLORS)], label=slot)
    ax.set_yticks(ys)
    ax.set_yticklabels(factors)
    ax.set_xlabel("OFAT factor range (pp)")
    ax.set_title("OFAT factor ranges per model")
    ax.axvline(0.0, color="#1a202c", linewidth=0.8)
    ax.legend(loc="lower right", ncol=min(4, n_models), fontsize=8)
    fig.tight_layout()
    return _save(plt, fig, path)


def _fig_label_shift(plt: Any, analytics: dict[str, Any], path: Path) -> Path:
    slots = list(analytics["model_order"])
    fig, ax = _new_fig(plt, figsize=(7.2, 4.4))
    labels = ("dovish", "hawkish", "neutral")
    xs = list(range(len(slots)))
    width = 0.26
    for l_idx, name in enumerate(labels):
        vals: list[float] = []
        for slot in slots:
            lshift = analytics["models"][slot]["label_shift"]
            top = max(lshift["per_config"], key=lambda r: (float(r["tvd_pp"]), str(r["config_id"])))
            vals.append(float(top["delta_pp"][name]))
        offsets = [x + (l_idx - 1) * width for x in xs]
        ax.bar(offsets, vals, width=width, color=LABEL_COLORS[name], label=name)
    ax.axhline(0.0, color="#1a202c", linewidth=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels(slots)
    for x, slot in zip(xs, slots, strict=True):
        lshift = analytics["models"][slot]["label_shift"]
        top = max(lshift["per_config"], key=lambda r: (float(r["tvd_pp"]), str(r["config_id"])))
        ax.annotate(
            f"max TVD {float(top['tvd_pp']):.1f} pp\n{top['config_id']}",
            xy=(x, 0.0), xytext=(0, 8), textcoords="offset points", ha="center", va="bottom", fontsize=8,
        )
    ax.set_ylabel("Share change vs base (pp)")
    ax.set_title("Largest label-share shift per model (top-TVD config)")
    ax.legend(loc="best", ncol=3, fontsize=8)
    fig.tight_layout()
    return _save(plt, fig, path)


def _fig_decomposition(plt: Any, analytics: dict[str, Any], path: Path) -> Path:
    pb = analytics["part_b"]
    slots = list(pb["classifier_order"])
    fig, ax = _new_fig(plt, figsize=(7.2, 4.4))
    xs = list(range(len(slots)))
    clean = [float(pb["classifiers"][s]["e_clean"]) * 100.0 for s in slots]
    added = [max(float(pb["classifiers"][s]["delta_pp"]), 0.0) for s in slots]
    ax.bar(xs, clean, width=0.55, color="#2e75b6", label="Clean error")
    ax.bar(xs, added, width=0.55, bottom=clean, color="#c55a11", label="Extraction-attributed error")
    for x, slot, c_val, a_val in zip(xs, slots, clean, added, strict=True):
        e2e = float(pb["classifiers"][slot]["e2e"]) * 100.0
        delta = float(pb["classifiers"][slot]["delta_pp"])
        note = f"E2E {e2e:.1f}%\nΔ {delta:+.1f} pp\nn={pb['n']}"
        ax.annotate(
            note, xy=(x, c_val + a_val), xytext=(0, 4), textcoords="offset points",
            ha="center", va="bottom", fontsize=8,
        )
    ax.set_xticks(xs)
    ax.set_xticklabels(slots)
    ax.set_ylim(0.0, max(100.0, max([c + a for c, a in zip(clean, added, strict=True)] + [0.0]) + 22.0))
    ax.set_ylabel("Error (%)")
    ax.set_title("Part B: end-to-end error = clean error + extraction cost")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return _save(plt, fig, path)


def build_figures(analytics: dict[str, Any], metrics: dict[str, Any], out_dir: Path) -> dict[str, Path]:
    """Build the four SVG figures under ``out_dir`` (byte-deterministic)."""
    del metrics
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    with plt.rc_context(_rc()):
        paths["f1_spread"] = _fig_spread(plt, analytics, out / "f1_spread.svg")
        paths["f2_ofat"] = _fig_ofat(plt, analytics, out / "f2_ofat.svg")
        paths["f3_label_shift"] = _fig_label_shift(plt, analytics, out / "f3_label_shift.svg")
        paths["f4_decomposition"] = _fig_decomposition(plt, analytics, out / "f4_decomposition.svg")
    return paths
