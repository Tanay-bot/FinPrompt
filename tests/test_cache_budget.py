"""Offline tests for the SQLite response cache and the hard-cap budget (T11, T12).

Synthetic keys, rows and price tables only; no network, GPU, API keys or dataset.
"""

from __future__ import annotations

import inspect
import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runners.budget import Budget, BudgetExceeded  # noqa: E402
from runners.cache import (  # noqa: E402
    CACHE_KEY_FIELDS,
    RESPONSE_COLUMNS,
    ResponseCache,
    canonical_decode_params,
    make_cache_key,
    utc_now,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- helpers
def key_kwargs() -> dict:
    return {
        "model_id": "Qwen/Qwen2.5-7B-Instruct",
        "model_revision": "a" * 40,
        "adapter_version": "1.0",
        "task_version": "fomc-task-1.0",
        "config_id": "cfg-cef9e7ea",
        "prompt_hash": "b" * 64,
        "decode_params": {
            "temperature": 0.0,
            "max_new_tokens": 8,
            "do_sample": False,
            "truncation": False,
            "stop": None,
        },
        "dataset_revision": "6b0283f55f0005a6d38d49f271d795c21fccc1a3",
        "example_id": "fomc-944601-test-0000",
    }


def response_row() -> dict:
    return {
        "model_id": "Qwen/Qwen2.5-7B-Instruct",
        "model_revision": "a" * 40,
        "adapter_version": "1.0",
        "task_version": "fomc-task-1.0",
        "config_id": "cfg-cef9e7ea",
        "prompt_hash": "b" * 64,
        "decode_params_json": canonical_decode_params(key_kwargs()["decode_params"]),
        "dataset_revision": "6b0283f55f0005a6d38d49f271d795c21fccc1a3",
        "example_id": "fomc-944601-test-0000",
        "raw_output": "hawkish",
        "parsed_label": 1,
        "parsed": True,
        "input_tokens": 42,
        "output_tokens": 1,
        "cost_usd": 0.0,
    }


def price_table() -> dict:
    return {
        "version": "1.1",
        "entries": [
            {
                "slot": "A1",
                "provider": "openai",
                "model_id": "test-model-x",
                "input_per_mtok": 2.0,
                "output_per_mtok": 8.0,
                "verified": True,
            },
            {
                "slot": "A2",
                "provider": "anthropic",
                "model_id": None,
                "input_per_mtok": None,
                "output_per_mtok": None,
                "verified": False,
            },
            {
                "slot": "A3",
                "provider": "x",
                "model_id": "PIN-DAY0",
                "input_per_mtok": 1.0,
                "output_per_mtok": 1.0,
                "verified": True,
            },
            {
                "slot": "A4",
                "provider": "y",
                "model_id": "pinned-model",
                "input_per_mtok": None,
                "output_per_mtok": 3.0,
                "verified": True,
            },
        ],
    }


def parse_utc_z(stamp: str) -> datetime:
    assert stamp.endswith("Z"), stamp
    return datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def test_now_is_utc_z():
    parsed = parse_utc_z(utc_now())
    assert abs((datetime.now(timezone.utc) - parsed).total_seconds()) < 5


# --------------------------------------------------------------------------- cache key
def test_cache_key_fields_constant():
    assert CACHE_KEY_FIELDS == (
        "model_id",
        "model_revision",
        "adapter_version",
        "task_version",
        "config_id",
        "prompt_hash",
        "decode_params",
        "dataset_revision",
        "example_id",
    )


def test_cache_key_is_sha256_hex_and_deterministic():
    key = make_cache_key(**key_kwargs())
    assert len(key) == 64
    assert all(ch in "0123456789abcdef" for ch in key)
    assert key == make_cache_key(**key_kwargs())


@pytest.mark.parametrize(
    "field,new_value",
    [
        ("model_id", "mistralai/Mistral-7B-Instruct-v0.3"),
        ("model_revision", "c" * 40),
        ("adapter_version", "2.0"),
        ("task_version", "fomc-task-2.0"),
        ("config_id", "cfg-00000000"),
        ("prompt_hash", "d" * 64),
        ("decode_params", {"temperature": 0.0, "max_new_tokens": 9, "do_sample": False}),
        ("dataset_revision", "f" * 40),
        ("example_id", "fomc-944601-test-0001"),
    ],
)
def test_cache_key_sensitive_to_every_field(field, new_value):
    base = make_cache_key(**key_kwargs())
    kwargs = key_kwargs()
    kwargs[field] = new_value
    assert make_cache_key(**kwargs) != base


def test_cache_key_ignores_decode_params_key_order():
    params = key_kwargs()["decode_params"]
    reordered = dict(reversed(list(params.items())))
    key_a = make_cache_key(**{**key_kwargs(), "decode_params": params})
    key_b = make_cache_key(**{**key_kwargs(), "decode_params": reordered})
    assert key_a == key_b


def test_cache_key_decode_params_dict_equals_json_string():
    params = key_kwargs()["decode_params"]
    key_dict = make_cache_key(**{**key_kwargs(), "decode_params": params})
    key_str = make_cache_key(**{**key_kwargs(), "decode_params": json.dumps(params)})
    assert key_dict == key_str


@pytest.mark.parametrize("bad", [["temperature"], 3, "not json", "[1, 2, 3]", None])
def test_cache_key_invalid_decode_params_raises(bad):
    with pytest.raises((TypeError, ValueError)):
        make_cache_key(**{**key_kwargs(), "decode_params": bad})


# --------------------------------------------------------------------------- ResponseCache
def test_cache_get_missing_returns_none(tmp_path):
    cache = ResponseCache(tmp_path / "responses.sqlite")
    try:
        assert cache.get("nope") is None
    finally:
        cache.close()


def test_cache_put_get_roundtrip(tmp_path):
    cache = ResponseCache(tmp_path / "responses.sqlite")
    try:
        key = make_cache_key(**key_kwargs())
        cache.put(key, response_row())
        out = cache.get(key)
        assert out is not None
        assert set(out) == set(RESPONSE_COLUMNS)
        assert out["raw_output"] == "hawkish"
        assert out["parsed_label"] == 1
        assert out["parsed"] is True
        assert out["input_tokens"] == 42 and out["output_tokens"] == 1
        assert out["cost_usd"] == 0.0
        assert out["created_utc"].endswith("Z")
    finally:
        cache.close()


def test_cache_unparsed_roundtrip(tmp_path):
    cache = ResponseCache(tmp_path / "responses.sqlite")
    try:
        key = make_cache_key(**{**key_kwargs(), "example_id": "fomc-944601-test-0002"})
        row = response_row()
        row.update({"raw_output": "no label here", "parsed_label": None, "parsed": False})
        cache.put(key, row)
        out = cache.get(key)
        assert out is not None
        assert out["parsed"] is False
        assert out["parsed_label"] is None
    finally:
        cache.close()


def test_cache_duplicate_put_keeps_first_row(tmp_path):
    cache = ResponseCache(tmp_path / "responses.sqlite")
    try:
        key = make_cache_key(**key_kwargs())
        cache.put(key, response_row())
        changed = response_row()
        changed.update({"raw_output": "dovish", "parsed_label": 0, "created_utc": "2030-01-01T00:00:00Z"})
        cache.put(key, changed)
        out = cache.get(key)
        assert out is not None
        assert out["raw_output"] == "hawkish"
        assert out["parsed_label"] == 1
        assert out["created_utc"] != "2030-01-01T00:00:00Z"
    finally:
        cache.close()


def test_cache_persists_across_reopen(tmp_path):
    path = tmp_path / "nested" / "responses.sqlite"
    key = make_cache_key(**key_kwargs())
    cache = ResponseCache(path)
    cache.put(key, response_row())
    cache.close()
    assert path.exists()
    reopened = ResponseCache(path)
    try:
        out = reopened.get(key)
        assert out is not None and out["raw_output"] == "hawkish"
    finally:
        reopened.close()


def test_cache_wal_mode_and_schema(tmp_path):
    path = tmp_path / "responses.sqlite"
    cache = ResponseCache(path)
    cache.close()
    conn = sqlite3.connect(str(path))
    try:
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert str(mode).lower() == "wal"
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert {"responses", "ledger"} <= tables
        resp_cols = [r[1] for r in conn.execute("PRAGMA table_info(responses)")]
        assert resp_cols == ["key", *RESPONSE_COLUMNS]
        ledger_cols = [r[1] for r in conn.execute("PRAGMA table_info(ledger)")]
        assert ledger_cols == [
            "seq",
            "ts_utc",
            "run_id",
            "slot",
            "model_id",
            "request_id",
            "input_tokens",
            "output_tokens",
            "cost_usd",
            "kind",
        ]
    finally:
        conn.close()


def test_cache_put_validates_required_keys(tmp_path):
    cache = ResponseCache(tmp_path / "responses.sqlite")
    try:
        row = response_row()
        del row["raw_output"]
        with pytest.raises(ValueError, match="missing response row keys"):
            cache.put("k" * 64, row)
        with pytest.raises(ValueError):
            cache.put("", response_row())
        with pytest.raises(TypeError):
            cache.put("k" * 64, ["not", "a", "mapping"])  # type: ignore[arg-type]
    finally:
        cache.close()


def test_cache_explicit_created_utc_preserved(tmp_path):
    cache = ResponseCache(tmp_path / "responses.sqlite")
    try:
        row = response_row()
        row["created_utc"] = "2026-12-17T12:00:00Z"
        cache.put("k" * 64, row)
        out = cache.get("k" * 64)
        assert out is not None and out["created_utc"] == "2026-12-17T12:00:00Z"
    finally:
        cache.close()


# --------------------------------------------------------------------------- Budget
def test_budget_fresh_ledger_is_zero(tmp_path):
    budget = Budget(cap_usd=0.0, prices=price_table(), db_path=tmp_path / "responses.sqlite")
    try:
        assert budget.ledger_total() == 0.0
        assert budget.cap_usd == 0.0
    finally:
        budget.close()


def test_budget_record_sums_and_defaults(tmp_path):
    db = tmp_path / "responses.sqlite"
    budget = Budget(cap_usd=1.0, prices=None, db_path=db)
    try:
        budget.record(
            run_id="r1", slot="L1", model_id="m", request_id="req-1",
            input_tokens=100, output_tokens=2, cost_usd=0.0,
        )
        budget.record(
            run_id="r1", slot="A1", model_id="m", request_id="req-2",
            input_tokens=10, output_tokens=3, cost_usd=0.0125,
        )
        budget.record(
            run_id="r2", slot="A1", model_id="m", request_id="req-3",
            input_tokens=10, output_tokens=3, cost_usd=0.0075, kind="retry",
            ts_utc="2026-12-17T01:02:03Z",
        )
        assert budget.ledger_total() == pytest.approx(0.02, abs=1e-12)
    finally:
        budget.close()
    conn = sqlite3.connect(str(db))
    try:
        rows = conn.execute(
            "SELECT ts_utc, run_id, slot, model_id, request_id, input_tokens, output_tokens, cost_usd, kind "
            "FROM ledger ORDER BY seq"
        ).fetchall()
    finally:
        conn.close()
    assert len(rows) == 3
    assert rows[0][2] == "L1" and rows[0][7] == 0.0 and rows[0][8] == "call"
    parse_utc_z(rows[0][0])
    assert rows[2][0] == "2026-12-17T01:02:03Z" and rows[2][8] == "retry"
    assert rows[1][1] == "r1" and rows[1][3] == "m" and rows[1][4] == "req-2"


def test_budget_cap_refusal(tmp_path):
    budget = Budget(cap_usd=0.10, prices=None, db_path=tmp_path / "responses.sqlite")
    try:
        budget.record(
            run_id="r1", slot="A1", model_id="m", request_id="r",
            input_tokens=1, output_tokens=1, cost_usd=0.05,
        )
        with pytest.raises(BudgetExceeded):
            budget.preflight(0.06)
        assert budget.ledger_total() == pytest.approx(0.05)  # failed preflight changes nothing
        budget.preflight(0.05)  # exact cap passes
        with pytest.raises(BudgetExceeded):
            budget.preflight(0.0501)
    finally:
        budget.close()


def test_budget_exact_cap_passes(tmp_path):
    budget = Budget(cap_usd=1.0, prices=None, db_path=tmp_path / "responses.sqlite")
    try:
        for i, cost in enumerate((0.3, 0.7)):
            budget.record(
                run_id="r", slot="A1", model_id="m", request_id=f"r{i}",
                input_tokens=1, output_tokens=1, cost_usd=cost,
            )
        budget.preflight(0.0)
        with pytest.raises(BudgetExceeded):
            budget.preflight(0.0001)
    finally:
        budget.close()


def test_budget_zero_cap(tmp_path):
    budget = Budget(cap_usd=0.0, prices=None, db_path=tmp_path / "responses.sqlite")
    try:
        budget.preflight(0.0)  # local / anchor calls (zero-cost estimates) pass
        with pytest.raises(BudgetExceeded):
            budget.preflight(0.01)
        with pytest.raises(BudgetExceeded):
            budget.preflight(1e-6)
        budget.record(
            run_id="r", slot="L1", model_id="m", request_id="r0",
            input_tokens=10, output_tokens=1, cost_usd=0.0,
        )
        budget.preflight(0.0)
        with pytest.raises(BudgetExceeded):
            budget.preflight(0.01)
    finally:
        budget.close()


def test_budget_has_no_bypass_argument():
    preflight_params = list(inspect.signature(Budget.preflight).parameters)
    assert preflight_params == ["self", "estimate_usd"]
    for name in preflight_params:
        assert inspect.signature(Budget.preflight).parameters[name].default is inspect.Parameter.empty
    assert not any(
        p.kind is inspect.Parameter.VAR_KEYWORD
        for p in inspect.signature(Budget.preflight).parameters.values()
    )
    init_params = inspect.signature(Budget.__init__).parameters
    assert list(init_params) == ["self", "cap_usd", "prices", "db_path"]
    for forbidden in ("bypass", "force", "skip_preflight", "allow_over_cap"):
        assert not hasattr(Budget, forbidden)


@pytest.mark.parametrize("slot", ["L1", "L2", "L3", "A0"])
def test_budget_estimate_cost_local_and_anchor_are_free(tmp_path, slot):
    budget = Budget(cap_usd=0.0, prices=price_table(), db_path=tmp_path / "responses.sqlite")
    try:
        assert budget.estimate_cost(slot, 10_000, 10) == 0.0
        assert budget.estimate_cost(slot, 0, 0) == 0.0
    finally:
        budget.close()


def test_budget_estimate_cost_without_prices_is_zero(tmp_path):
    budget = Budget(cap_usd=0.0, db_path=tmp_path / "responses.sqlite")
    try:
        assert budget.estimate_cost("L1", 100, 10) == 0.0
        assert budget.estimate_cost("A1", 100, 10) == 0.0
    finally:
        budget.close()


def test_budget_estimate_cost_verified_entry(tmp_path):
    budget = Budget(cap_usd=1.0, prices=price_table(), db_path=tmp_path / "responses.sqlite")
    try:
        # (1000 * 2.0 + 100 * 8.0) / 1e6 = 0.0028
        assert budget.estimate_cost("A1", 1000, 100) == pytest.approx(0.0028, abs=1e-15)
        assert budget.estimate_cost("A1", 0, 0) == 0.0
    finally:
        budget.close()


@pytest.mark.parametrize("slot", ["A2", "A3", "A4"])
def test_budget_estimate_cost_refuses_unverified_or_unpinned(tmp_path, slot):
    budget = Budget(cap_usd=1.0, prices=price_table(), db_path=tmp_path / "responses.sqlite")
    try:
        with pytest.raises(ValueError):
            budget.estimate_cost(slot, 100, 10)
    finally:
        budget.close()


def test_budget_input_validation(tmp_path):
    with pytest.raises(ValueError):
        Budget(cap_usd=-0.01, db_path=tmp_path / "x.sqlite")
    budget = Budget(cap_usd=1.0, db_path=tmp_path / "responses.sqlite")
    try:
        with pytest.raises(ValueError):
            budget.preflight(-0.01)
        with pytest.raises(ValueError):
            budget.record(
                run_id="r", slot="L1", model_id="m", request_id="r",
                input_tokens=1, output_tokens=1, cost_usd=-1.0,
            )
        with pytest.raises(ValueError):
            budget.estimate_cost("L1", -1, 0)
        assert budget.ledger_total() == 0.0
    finally:
        budget.close()


def test_budget_ledger_persists_across_reopen(tmp_path):
    db = tmp_path / "responses.sqlite"
    first = Budget(cap_usd=0.10, db_path=db)
    first.record(
        run_id="r", slot="A1", model_id="m", request_id="r",
        input_tokens=1, output_tokens=1, cost_usd=0.03,
    )
    first.close()
    second = Budget(cap_usd=0.10, db_path=db)
    try:
        assert second.ledger_total() == pytest.approx(0.03)
        second.preflight(0.07)
        with pytest.raises(BudgetExceeded):
            second.preflight(0.08)
    finally:
        second.close()


def test_cache_and_budget_share_one_database(tmp_path):
    db = tmp_path / "responses.sqlite"
    cache = ResponseCache(db)
    budget = Budget(cap_usd=0.0, db_path=db)
    try:
        key = make_cache_key(**key_kwargs())
        cache.put(key, response_row())
        assert budget.ledger_total() == 0.0  # cache writes never charge the ledger
        budget.preflight(0.0)
        assert cache.get(key) is not None
    finally:
        budget.close()
        cache.close()


def test_real_release_configs_are_zero_budget(tmp_path):
    yaml = pytest.importorskip("yaml")
    base = yaml.safe_load((REPO_ROOT / "configs" / "base.yaml").read_text())
    prices = yaml.safe_load((REPO_ROOT / "configs" / "prices.yaml").read_text())
    cap = base["budget"]["cap_usd"]
    assert cap == 0.0
    budget = Budget(cap_usd=cap, prices=prices, db_path=tmp_path / "responses.sqlite")
    try:
        budget.preflight(0.0)
        with pytest.raises(BudgetExceeded):
            budget.preflight(0.01)
        for slot in ("L1", "L2", "L3", "A0"):
            assert budget.estimate_cost(slot, 500, 8) == 0.0
        for slot in ("A1", "A2"):
            assert any(e["slot"] == slot and e["verified"] is False for e in prices["entries"])
            with pytest.raises(ValueError):
                budget.estimate_cost(slot, 500, 8)
    finally:
        budget.close()
