"""SQLite response cache for finprompt.

Key material, SQLite schema and WAL mode are frozen in docs/DESIGN.md §4.6 / §5.
Stdlib only: the cache must be importable without torch, vLLM or API clients.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

#: The 9 cache-key fields, in the canonical order used by DESIGN §4.6.
CACHE_KEY_FIELDS: tuple[str, ...] = (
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

#: Columns of the ``responses`` table, excluding the primary key ``key``.
RESPONSE_COLUMNS: tuple[str, ...] = (
    "model_id",
    "model_revision",
    "adapter_version",
    "task_version",
    "config_id",
    "prompt_hash",
    "decode_params_json",
    "dataset_revision",
    "example_id",
    "raw_output",
    "parsed_label",
    "parsed",
    "input_tokens",
    "output_tokens",
    "cost_usd",
    "created_utc",
)

#: Columns every ``put`` row must provide (``created_utc`` defaults to now UTC).
REQUIRED_ROW_KEYS: tuple[str, ...] = tuple(c for c in RESPONSE_COLUMNS if c != "created_utc")

#: Schema shared by ResponseCache and Budget (same SQLite file).
SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS responses (
    key TEXT PRIMARY KEY,
    model_id TEXT NOT NULL,
    model_revision TEXT NOT NULL,
    adapter_version TEXT NOT NULL,
    task_version TEXT NOT NULL,
    config_id TEXT NOT NULL,
    prompt_hash TEXT NOT NULL,
    decode_params_json TEXT NOT NULL,
    dataset_revision TEXT NOT NULL,
    example_id TEXT NOT NULL,
    raw_output TEXT NOT NULL,
    parsed_label INTEGER,
    parsed INTEGER NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    cost_usd REAL NOT NULL,
    created_utc TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS ledger (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_utc TEXT NOT NULL,
    run_id TEXT NOT NULL,
    slot TEXT NOT NULL,
    model_id TEXT NOT NULL,
    request_id TEXT NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    cost_usd REAL NOT NULL,
    kind TEXT NOT NULL
);
"""


def utc_now() -> str:
    """Return the current UTC time as ISO-8601 with a trailing ``Z``."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def canonical_decode_params(decode_params: Mapping[str, Any] | str) -> str:
    """Canonicalise decode params to compact, sorted-key JSON.

    Accepts a mapping or a JSON object string; both forms of the same params
    give the same canonical string (and therefore the same cache key).
    """
    if isinstance(decode_params, str):
        try:
            value = json.loads(decode_params)
        except json.JSONDecodeError as exc:
            raise ValueError("decode_params string must be valid JSON") from exc
        if not isinstance(value, dict):
            raise TypeError("decode_params JSON string must encode an object")
        return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    if isinstance(decode_params, Mapping):
        return json.dumps(dict(decode_params), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    raise TypeError("decode_params must be a mapping or a JSON object string")


def make_cache_key(
    *,
    model_id: str,
    model_revision: str,
    adapter_version: str,
    task_version: str,
    config_id: str,
    prompt_hash: str,
    decode_params: Mapping[str, Any] | str,
    dataset_revision: str,
    example_id: str,
) -> str:
    """Return sha256 hex of canonical JSON of exactly the 9 cache-key fields."""
    fields = {
        "model_id": model_id,
        "model_revision": model_revision,
        "adapter_version": adapter_version,
        "task_version": task_version,
        "config_id": config_id,
        "prompt_hash": prompt_hash,
        "decode_params": canonical_decode_params(decode_params),
        "dataset_revision": dataset_revision,
        "example_id": example_id,
    }
    payload = json.dumps(fields, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class ResponseCache:
    """SQLite-backed response cache with the frozen 9-field key scheme."""

    def __init__(self, path: str | Path = "cache/responses.sqlite") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path))
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(SCHEMA_SQL)
        self._conn.commit()

    def get(self, key: str) -> dict[str, Any] | None:
        """Return the stored responses row as a dict, or ``None``."""
        sql = f"SELECT {', '.join(RESPONSE_COLUMNS)} FROM responses WHERE key = ?"
        row = self._conn.execute(sql, (key,)).fetchone()
        if row is None:
            return None
        out = dict(row)
        out["parsed"] = bool(out["parsed"])
        return out

    def put(self, key: str, row: Mapping[str, Any]) -> None:
        """Insert a response row; a duplicate key leaves the first row unchanged."""
        if not isinstance(key, str) or not key:
            raise ValueError("key must be a non-empty string")
        if not isinstance(row, Mapping):
            raise TypeError("row must be a mapping")
        missing = [name for name in REQUIRED_ROW_KEYS if name not in row]
        if missing:
            raise ValueError(f"missing response row keys: {missing}")
        values = {name: row[name] for name in REQUIRED_ROW_KEYS}
        values["parsed"] = 1 if values["parsed"] else 0
        values["created_utc"] = row.get("created_utc") or utc_now()
        columns = ("key", *REQUIRED_ROW_KEYS, "created_utc")
        placeholders = ", ".join("?" for _ in columns)
        sql = f"INSERT OR IGNORE INTO responses ({', '.join(columns)}) VALUES ({placeholders})"
        self._conn.execute(sql, [key, *(values[name] for name in columns[1:])])
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> ResponseCache:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
