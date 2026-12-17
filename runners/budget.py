"""Persistent spend ledger and hard-cap budget preflight (DESIGN §4.6, §5).

No bypass flag exists: every positive-cost call must pass ``preflight`` first,
and the cap is read from ``configs/base.yaml`` by the caller.
"""

from __future__ import annotations

import math
import sqlite3
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .cache import SCHEMA_SQL, utc_now

#: Tolerance so that an exact-cap batch (e.g. 0.05 + 0.05 vs 0.10) still passes.
_CAP_EPSILON = 1e-9


class BudgetExceeded(RuntimeError):
    """Raised when a call or batch would push ledger spend above the hard cap."""


def _is_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(float(value))


class Budget:
    """Spend ledger + preflight check against a hard USD cap."""

    def __init__(
        self,
        cap_usd: float,
        prices: Mapping[str, Any] | None = None,
        db_path: str | Path = "cache/responses.sqlite",
    ) -> None:
        if not _is_number(cap_usd):
            raise ValueError("cap_usd must be a finite number")
        cap = float(cap_usd)
        if cap < 0:
            raise ValueError("cap_usd must be non-negative")
        self.cap_usd = cap
        self.prices: Mapping[str, Any] = prices if prices is not None else {}
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(SCHEMA_SQL)
        self._conn.commit()

    # ------------------------------------------------------------------ prices
    def _entry_for(self, slot: str) -> Mapping[str, Any] | None:
        entries = self.prices.get("entries") if isinstance(self.prices, Mapping) else None
        if not entries:
            return None
        for entry in entries:
            if isinstance(entry, Mapping) and entry.get("slot") == slot:
                return entry
        return None

    def estimate_cost(self, slot: str, input_tokens: int, output_tokens: int) -> float:
        """Estimated USD cost for one call.

        Slots without a price entry (local models L1–L3, anchor A0) cost 0.0.
        A paid slot with an unverified, null or ``PIN-`` entry raises ValueError
        before any call can be made.
        """
        if not _is_number(input_tokens) or not _is_number(output_tokens):
            raise ValueError("token counts must be finite numbers")
        if input_tokens < 0 or output_tokens < 0:
            raise ValueError("token counts must be non-negative")
        entry = self._entry_for(slot)
        if entry is None:
            return 0.0
        model_id = entry.get("model_id")
        if not isinstance(model_id, str) or not model_id or model_id.startswith("PIN-"):
            raise ValueError(
                f"slot {slot}: paid price entry has no pinned model_id; refusing to estimate cost"
            )
        if entry.get("verified") is not True:
            raise ValueError(
                f"slot {slot}: price entry is not verified (verified: false); refusing paid run"
            )
        in_price = entry.get("input_per_mtok")
        out_price = entry.get("output_per_mtok")
        if not (_is_number(in_price) and _is_number(out_price)):
            raise ValueError(
                f"slot {slot}: price entry needs numeric input_per_mtok and output_per_mtok"
            )
        if float(in_price) < 0 or float(out_price) < 0:
            raise ValueError(f"slot {slot}: prices must be non-negative")
        return (float(input_tokens) * float(in_price) + float(output_tokens) * float(out_price)) / 1_000_000

    # ------------------------------------------------------------------ ledger
    def ledger_total(self) -> float:
        """Total recorded spend in USD."""
        row = self._conn.execute("SELECT COALESCE(SUM(cost_usd), 0.0) AS total FROM ledger").fetchone()
        return float(row["total"])

    def preflight(self, estimate_usd: float) -> None:
        """Raise BudgetExceeded if ledger_total + estimate would exceed cap_usd."""
        if not _is_number(estimate_usd):
            raise ValueError("estimate_usd must be a finite number")
        estimate = float(estimate_usd)
        if estimate < 0:
            raise ValueError("estimate_usd must be non-negative")
        total = self.ledger_total()
        if total + estimate > self.cap_usd + _CAP_EPSILON:
            raise BudgetExceeded(
                "budget cap exceeded: "
                f"ledger_total={total:.6f} + estimate={estimate:.6f} > cap_usd={self.cap_usd:.6f}"
            )

    def record(
        self,
        *,
        run_id: str,
        slot: str,
        model_id: str,
        request_id: str,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
        kind: str = "call",
        ts_utc: str | None = None,
    ) -> None:
        """Append one new (non-cached) call to the persistent ledger."""
        if not _is_number(cost_usd):
            raise ValueError("cost_usd must be a finite number")
        cost = float(cost_usd)
        if cost < 0:
            raise ValueError("cost_usd must be non-negative")
        if not _is_number(input_tokens) or not _is_number(output_tokens):
            raise ValueError("token counts must be finite numbers")
        if input_tokens < 0 or output_tokens < 0:
            raise ValueError("token counts must be non-negative")
        timestamp = ts_utc or utc_now()
        self._conn.execute(
            "INSERT INTO ledger (ts_utc, run_id, slot, model_id, request_id, input_tokens, "
            "output_tokens, cost_usd, kind) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                timestamp,
                run_id,
                slot,
                model_id,
                request_id,
                int(input_tokens),
                int(output_tokens),
                cost,
                kind,
            ),
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> Budget:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
