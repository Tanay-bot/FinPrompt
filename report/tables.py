"""CSV table builders for finprompt reports (artifact 11 §5; DESIGN §9).

All tables are written by script from analytics + ``metrics.json`` only; no
value is typed by hand. Display formatting: percentages (``*_acc``, ``e_clean``,
``e2e``, shares, ``recovery``, ``precision``, ``flip_rate_pct``) use 1 decimal;
``*_pp`` columns use 1 decimal; weighted F1 and per-class P/R/F1 use 3 decimals;
p-values use 4 decimals or ``<0.0001``; CI columns are formatted
``[lo, hi]`` in the column's unit. Every CSV has a header, at least one data
row and an ``n`` / ``n_*`` column. Output is byte-deterministic.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

TABLE_ORDER: tuple[str, ...] = (
    "t1_spread",
    "t1_per_config",
    "t2_ofat",
    "t2_factor_range",
    "t3_label_shift",
    "t4_random_grid",
    "t4_residuals",
    "t5_mcnemar",
    "t6_decomposition",
    "t6b_threshold_sweep",
    "t7_audit",
    "t8_cost",
)

RenderedTable = tuple[list[str], list[list[str]]]


def fmt_pct(fraction: float) -> str:
    return f"{float(fraction) * 100.0:.1f}"


def fmt_pp(value: float) -> str:
    return f"{float(value):.1f}"


def fmt_f1(value: float) -> str:
    return f"{float(value):.3f}"


def fmt_p(p: float) -> str:
    value = float(p)
    return "<0.0001" if value < 0.0001 else f"{value:.4f}"


def fmt_ci_pct(bounds: Any) -> str:
    lo, hi = bounds
    return f"[{float(lo) * 100.0:.1f}, {float(hi) * 100.0:.1f}]"


def fmt_ci_pp(bounds: Any) -> str:
    lo, hi = bounds
    return f"[{float(lo):.1f}, {float(hi):.1f}]"


def _t1_spread(analytics: dict[str, Any]) -> RenderedTable:
    headers = [
        "model", "grid", "n_configs", "n", "best_config", "best_acc", "best_ci95",
        "worst_config", "worst_acc", "worst_ci95", "spread_pp", "spread_ci95",
        "mean_acc", "weighted_f1_min", "weighted_f1_max",
    ]
    rows: list[list[str]] = []
    for slot in analytics["model_order"]:
        mm = analytics["models"][slot]
        for gname in ("all56", "ofat", "random40"):
            g = mm["grid_summaries"][gname]
            rows.append([
                slot, gname, str(g["n_configs"]), str(g["n"]),
                g["best"]["config_id"], fmt_pct(g["best"]["accuracy"]), fmt_ci_pct(g["best"]["ci95"]),
                g["worst"]["config_id"], fmt_pct(g["worst"]["accuracy"]), fmt_ci_pct(g["worst"]["ci95"]),
                fmt_pp(g["spread_pp"]), fmt_ci_pp(g["spread_ci95"]),
                fmt_pct(g["mean_accuracy"]), fmt_f1(g["weighted_f1_min"]), fmt_f1(g["weighted_f1_max"]),
            ])
    return headers, rows


def _t1_per_config(analytics: dict[str, Any]) -> RenderedTable:
    headers = ["model", "config_id", "n", "accuracy", "correct", "unparsed", "weighted_f1"]
    for name in ("dovish", "hawkish", "neutral"):
        headers += [f"precision_{name}", f"recall_{name}", f"f1_{name}", f"support_{name}"]
    rows: list[list[str]] = []
    for slot in analytics["model_order"]:
        for pc in analytics["models"][slot]["per_config"]:
            row = [
                slot, pc["config_id"], str(pc["n"]), fmt_pct(pc["accuracy"]),
                str(pc["correct"]), str(pc["unparsed"]), fmt_f1(pc["weighted_f1"]),
            ]
            for k in (0, 1, 2):
                prf = pc["prf"][k]
                row += [fmt_f1(prf["precision"]), fmt_f1(prf["recall"]), fmt_f1(prf["f1"]), str(prf["support"])]
            rows.append(row)
    return headers, rows


def _t2_ofat(analytics: dict[str, Any]) -> RenderedTable:
    headers = [
        "model", "factor", "level", "config_id", "n", "accuracy", "delta_pp",
        "b", "c", "p_raw", "p_holm", "reject_holm",
    ]
    rows: list[list[str]] = []
    for slot in analytics["model_order"]:
        for c in analytics["models"][slot]["ofat"]["contrasts"]:
            rows.append([
                slot, c["factor"], c["level"], c["config_id"], str(c["n"]),
                fmt_pct(c["accuracy"]), fmt_pp(c["delta_pp"]), str(c["b"]), str(c["c"]),
                fmt_p(c["p_raw"]), fmt_p(c["p_holm"]), "True" if c["reject_holm"] else "False",
            ])
    return headers, rows


def _t2_factor_range(analytics: dict[str, Any]) -> RenderedTable:
    headers = ["model", "factor", "n", "range_pp", "min_level", "max_level", "rank"]
    rows: list[list[str]] = []
    for slot in analytics["model_order"]:
        mm = analytics["models"][slot]
        for r in mm["ofat"]["ranges"]:
            rows.append([
                slot, r["factor"], str(mm["n"]), fmt_pp(r["range_pp"]),
                r["min_level"], r["max_level"], str(r["rank"]),
            ])
    return headers, rows


def _t3_label_shift(analytics: dict[str, Any]) -> RenderedTable:
    headers = [
        "model", "config", "base", "n", "share_dovish", "share_hawkish", "share_neutral",
        "share_unparsed", "delta_dovish_pp", "delta_hawkish_pp", "delta_neutral_pp",
        "tvd_pp", "flip_rate_pct", "predicted_majority", "majority_differs_from_gold",
    ]
    rows: list[list[str]] = []
    for slot in analytics["model_order"]:
        mm = analytics["models"][slot]
        base_id = mm["base_config"]
        for r in mm["label_shift"]["per_config"]:
            sh = r["shares"]
            dl = r["delta_pp"]
            rows.append([
                slot, r["config_id"], "yes" if r["config_id"] == base_id else "no", str(r["n"]),
                fmt_pct(sh["dovish"]), fmt_pct(sh["hawkish"]), fmt_pct(sh["neutral"]), fmt_pct(sh["unparsed"]),
                fmt_pp(dl["dovish"]), fmt_pp(dl["hawkish"]), fmt_pp(dl["neutral"]),
                fmt_pp(r["tvd_pp"]), fmt_pp(r["flip_rate_pct"]),
                r["predicted_majority"], "True" if r["majority_differs_from_gold"] else "False",
            ])
    return headers, rows


def _t4_random_grid(analytics: dict[str, Any]) -> RenderedTable:
    headers = ["model", "n_configs", "n", "spread_pp", "top_config", "top_acc", "bottom_config", "bottom_acc"]
    rows: list[list[str]] = []
    for slot in analytics["model_order"]:
        mm = analytics["models"][slot]
        rg = mm["random_grid"]
        rows.append([
            slot, str(rg["n_configs"]), str(mm["n"]), fmt_pp(rg["spread_pp"]),
            rg["top"]["config_id"], fmt_pct(rg["top"]["accuracy"]),
            rg["bottom"]["config_id"], fmt_pct(rg["bottom"]["accuracy"]),
        ])
    return headers, rows


def _t4_residuals(analytics: dict[str, Any]) -> RenderedTable:
    headers = ["model", "config_id", "n", "accuracy", "additive_pred_pp", "residual_pp", "ranking"]
    rows: list[list[str]] = []
    for slot in analytics["model_order"]:
        mm = analytics["models"][slot]
        for r in mm["random_grid"]["rows"]:
            rows.append([
                slot, r["config_id"], str(mm["n"]), fmt_pct(r["accuracy"]),
                fmt_pp(r["additive_pred_pp"]), fmt_pp(r["residual_pp"]), str(r["ranking"]),
            ])
    return headers, rows


def _t5_mcnemar(analytics: dict[str, Any]) -> RenderedTable:
    headers = ["model", "comparison", "config_a", "config_b", "n", "acc_a", "acc_b", "b", "c", "p_exact"]
    rows: list[list[str]] = []
    for slot in analytics["model_order"]:
        mm = analytics["models"][slot]
        all56 = mm["grid_summaries"]["all56"]
        mw = mm["mcnemar_best_worst"]
        rows.append([
            slot, "best_vs_worst", all56["best"]["config_id"], all56["worst"]["config_id"], str(mm["n"]),
            fmt_pct(all56["best"]["accuracy"]), fmt_pct(all56["worst"]["accuracy"]),
            str(mw["b"]), str(mw["c"]), fmt_p(mw["p"]),
        ])
    return headers, rows


def _t6_decomposition(analytics: dict[str, Any]) -> RenderedTable:
    headers = [
        "classifier", "n", "e_clean", "e2e", "delta_pp", "delta_ci95", "missing", "missing_share",
        "clean_right_to_extracted_wrong", "clean_wrong_to_extracted_right", "net_flips",
        "identity_ok", "aligned_only_delta_pp", "recovery", "cer_mean", "cer_median", "cer_p90",
        "missing_clean_right", "missing_clean_wrong",
    ]
    pb = analytics["part_b"]
    rows: list[list[str]] = []
    for slot in pb["classifier_order"]:
        c = pb["classifiers"][slot]
        rows.append([
            slot, str(c["n"]), fmt_pct(c["e_clean"]), fmt_pct(c["e2e"]), fmt_pp(c["delta_pp"]),
            fmt_ci_pp(c["delta_ci95"]), str(c["missing"]), fmt_pct(c["missing_share"]),
            str(c["flips"]["clean_right_to_extracted_wrong"]),
            str(c["flips"]["clean_wrong_to_extracted_right"]),
            str(c["net_flips"]), "True" if c["identity_ok"] else "False",
            fmt_pp(c["aligned_only"]["delta_pp"]), fmt_pct(pb["recovery"]),
            f"{pb['cer']['mean']:.3f}", f"{pb['cer']['median']:.3f}", f"{pb['cer']['p90']:.3f}",
            str(c["missing_clean_right"]), str(c["missing_clean_wrong"]),
        ])
    return headers, rows


def _t6b_threshold_sweep(analytics: dict[str, Any]) -> RenderedTable:
    headers = [
        "tau", "n", "aligned", "missing", "recovery", "cer_mean", "classifier",
        "e_clean", "e2e", "delta_pp", "delta_ci95", "missing_clean_right", "identity_ok",
    ]
    pb = analytics["part_b"]
    rows: list[list[str]] = []
    for tau_key in sorted(pb["thresholds"], key=float):
        entry = pb["thresholds"][tau_key]
        base_vals = [
            tau_key,
            str(entry.get("n", pb["n"])),
            str(entry.get("aligned", "")),
            str(entry.get("missing", "")),
            fmt_pct(entry["recovery"]) if "recovery" in entry and entry["recovery"] is not None else "",
            f"{float(entry['cer_mean']):.3f}" if entry.get("cer_mean") is not None else "",
        ]
        clfs = entry.get("classifiers")
        if not isinstance(clfs, dict) or not clfs:
            raise ValueError(f"threshold {tau_key}: classifiers missing or empty")
        for slot in sorted(clfs):
            c = clfs[slot]
            rows.append(
                base_vals
                + [
                    slot,
                    fmt_pct(c["e_clean"]) if c.get("e_clean") is not None else "",
                    fmt_pct(c["e2e"]) if c.get("e2e") is not None else "",
                    fmt_pp(c["delta_pp"]) if c.get("delta_pp") is not None else "",
                    fmt_ci_pp(c["delta_ci95"]) if c.get("delta_ci95") is not None else "",
                    str(c.get("missing_clean_right", "")),
                    "True" if c.get("identity_ok") else "False",
                ]
            )
    return headers, rows


def _t7_audit(analytics: dict[str, Any]) -> RenderedTable:
    headers = [
        "n_sampled", "confirmed", "precision", "wilson_ci95",
        "low_similarity_flagged", "missing_checked", "notes",
    ]
    a = analytics["part_b"]["audit"]
    rows = [[
        str(a["n"]), str(a["confirmed"]), fmt_pct(a["precision"]), fmt_ci_pct(a["ci95"]),
        str(a["low_similarity_flagged"]), str(a["missing_checked"]), str(a.get("notes", "")),
    ]]
    return headers, rows


def _t8_cost(analytics: dict[str, Any]) -> RenderedTable:
    headers = [
        "run_id", "slot", "scope", "n_examples", "planned", "attempted", "new_calls",
        "cache_hits", "unparsed", "status", "git_dirty", "spend_usd_actual",
    ]
    rows: list[list[str]] = []
    totals = {k: 0 for k in ("planned", "attempted", "new_calls", "cache_hits", "unparsed")}
    spend_total = 0.0
    for r in analytics["cost"]["runs"]:
        for k in totals:
            totals[k] += int(r[k])
        spend_total += float(r["spend_usd_actual"])
        rows.append([
            r["run_id"], r["slot"], r["scope"], str(r["n_examples"]), str(r["planned"]),
            str(r["attempted"]), str(r["new_calls"]), str(r["cache_hits"]), str(r["unparsed"]),
            r["status"], "True" if r["git_dirty"] else "False", f"{float(r['spend_usd_actual']):.2f}",
        ])
    rows.append([
        "TOTAL", "all", "all", "", str(totals["planned"]), str(totals["attempted"]),
        str(totals["new_calls"]), str(totals["cache_hits"]), str(totals["unparsed"]),
        "", "False", f"{spend_total:.2f}",
    ])
    return headers, rows


def render_tables(analytics: dict[str, Any], metrics: dict[str, Any]) -> dict[str, RenderedTable]:
    """Return ``{name: (headers, rows)}`` for all twelve tables (deterministic)."""
    del metrics  # tables derive from analytics; metrics documents the same numbers
    return {
        "t1_spread": _t1_spread(analytics),
        "t1_per_config": _t1_per_config(analytics),
        "t2_ofat": _t2_ofat(analytics),
        "t2_factor_range": _t2_factor_range(analytics),
        "t3_label_shift": _t3_label_shift(analytics),
        "t4_random_grid": _t4_random_grid(analytics),
        "t4_residuals": _t4_residuals(analytics),
        "t5_mcnemar": _t5_mcnemar(analytics),
        "t6_decomposition": _t6_decomposition(analytics),
        "t6b_threshold_sweep": _t6b_threshold_sweep(analytics),
        "t7_audit": _t7_audit(analytics),
        "t8_cost": _t8_cost(analytics),
    }


def write_tables(rendered: dict[str, RenderedTable], out_dir: Path) -> dict[str, Path]:
    """Write rendered tables as ``<name>.csv`` under ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for name in TABLE_ORDER:
        if name not in rendered:
            raise ValueError(f"rendered tables missing {name!r}")
        headers, rows = rendered[name]
        path = out / f"{name}.csv"
        with path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh, lineterminator="\n")
            writer.writerow(headers)
            writer.writerows(rows)
        paths[name] = path
    return paths


def build_tables(analytics: dict[str, Any], metrics: dict[str, Any], out_dir: Path) -> dict[str, Path]:
    """Render and write all tables under ``out_dir``."""
    return write_tables(render_tables(analytics, metrics), out_dir)
