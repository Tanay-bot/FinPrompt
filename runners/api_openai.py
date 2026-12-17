"""OpenAI chat adapter (slot A1). NOT run in the zero-budget release.

The API key is read from the environment at call time and never stored,
logged or written. The ``openai`` package is imported lazily inside infer().
"""
from __future__ import annotations

import os
import time
from typing import Any, Callable

from runners.base import ADAPTER_VERSION, DecodeParams, RawOutput, apply_parser


def validate_price_entry(price: Any, slot: str) -> tuple[float, float]:
    """Return (input_per_mtok, output_per_mtok) or raise before any paid call."""
    if not isinstance(price, dict):
        raise ValueError(f"paid slot {slot}: missing price entry in configs/prices.yaml")
    if price.get("slot") not in (None, slot):
        raise ValueError(f"paid slot {slot}: price entry belongs to slot {price.get('slot')!r}")
    if price.get("verified") is not True:
        raise ValueError(f"paid slot {slot}: price entry is not verified (verified != true)")
    model_id = price.get("model_id")
    if not isinstance(model_id, str) or not model_id.strip() or model_id.strip().startswith("PIN-"):
        raise ValueError(f"paid slot {slot}: price entry has a null or placeholder model_id")
    try:
        input_price = float(price.get("input_per_mtok"))
        output_price = float(price.get("output_per_mtok"))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"paid slot {slot}: price entry has non-numeric prices") from exc
    if input_price < 0 or output_price < 0:
        raise ValueError(f"paid slot {slot}: price entry has negative prices")
    return input_price, output_price


class OpenAiAdapter:
    """Chat-completions adapter with temperature 0 and a single user message."""

    kind = "llm"
    retry_transient = True
    adapter_version = ADAPTER_VERSION
    api_key_env = "OPENAI_API_KEY"

    def __init__(
        self,
        slot: str,
        model_id: str,
        model_revision: str,
        parse_fn: Callable[[str, dict[str, int]], Any] | None = None,
        price: dict[str, Any] | None = None,
        decode_params: DecodeParams | None = None,
        timeout_s: float = 60.0,
    ) -> None:
        self.slot = slot
        self.model_id = model_id
        self.model_revision = model_revision
        self.tokenizer_revision = model_revision
        self.quantisation = None
        self.parse_fn = parse_fn
        self._input_per_mtok, self._output_per_mtok = validate_price_entry(price, slot)
        self.price = dict(price)  # type: ignore[arg-type]
        self.decode_params = decode_params or DecodeParams()
        self.timeout_s = float(timeout_s)
        self._prepared = False

    def prepare(self) -> None:
        self._prepared = True

    def infer(
        self,
        prompt_text: str,
        *,
        label_tokens: dict[str, int] | None,
        decode: DecodeParams,
    ) -> RawOutput:
        key = os.environ.get(self.api_key_env)
        if not key:
            raise RuntimeError(
                f"{self.api_key_env} is not set; paid API slots are disabled in this release"
            )
        from openai import OpenAI  # type: ignore

        decode = decode or self.decode_params
        t0 = time.perf_counter()
        client = OpenAI(api_key=key, timeout=self.timeout_s)
        kwargs: dict[str, Any] = {
            "model": self.model_id,
            "messages": [{"role": "user", "content": prompt_text}],
            "max_tokens": int(decode.max_new_tokens),
            "temperature": float(decode.temperature) if decode.do_sample else 0.0,
        }
        response = client.chat.completions.create(**kwargs)
        raw = ""
        try:
            raw = response.choices[0].message.content or ""
        except Exception:
            raw = ""
        usage = getattr(response, "usage", None)
        in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
        cost = (in_tok * self._input_per_mtok + out_tok * self._output_per_mtok) / 1_000_000.0
        latency_ms = int((time.perf_counter() - t0) * 1000)
        parsed, label = apply_parser(self.parse_fn, raw, label_tokens)
        return RawOutput(
            raw_text=raw,
            parsed_label=label,
            parsed=parsed,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=cost,
            latency_ms=latency_ms,
            meta={"provider": "openai", "request_id": getattr(response, "id", None)},
        )

    def close(self) -> None:
        self._prepared = False
