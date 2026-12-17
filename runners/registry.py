"""Model roster registry: selection rules and lazy adapter construction.

Importing this module never imports torch, vllm, transformers, openai or anthropic.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from runners.base import DecodeParams

PIN_FIELDS: tuple[str, ...] = ("model_id", "revision", "tokenizer_revision")


class RegistryError(ValueError):
    """Raised when a model slot cannot be selected or built."""


def _valid_pin(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip()) and not value.strip().startswith("PIN-")


def load_models(path: str | Path = "configs/models.yaml") -> dict[str, Any]:
    """Load configs/models.yaml (requires PyYAML)."""
    import yaml

    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict) or not isinstance(data.get("models"), list):
        raise RegistryError(f"{path}: expected a mapping with a 'models' list")
    return data


def load_prices(path: str | Path = "configs/prices.yaml") -> dict[str, Any]:
    """Load configs/prices.yaml (requires PyYAML)."""
    import yaml

    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise RegistryError(f"{path}: expected a YAML mapping")
    return data


def _entries(models_cfg: Any) -> list[dict[str, Any]]:
    if isinstance(models_cfg, dict):
        raw = models_cfg.get("models", [])
    elif isinstance(models_cfg, (list, tuple)):
        raw = list(models_cfg)
    else:
        raise RegistryError("models config must be a mapping with 'models' or a list of entries")
    return [dict(e) for e in raw if isinstance(e, dict)]


def select_slot(models_cfg: Any, slot: str) -> dict[str, Any]:
    """Return the validated roster entry for ``slot`` or raise RegistryError."""
    entries = _entries(models_cfg)
    entry = next((e for e in entries if e.get("slot") == slot), None)
    if entry is None:
        known = [e.get("slot") for e in entries]
        raise RegistryError(f"unknown model slot {slot!r}; known slots: {known}")
    if not entry.get("enabled", False):
        raise RegistryError(
            f"model slot {slot!r} is disabled (enabled: false) and cannot be selected"
        )
    bad = {field: entry.get(field) for field in PIN_FIELDS if not _valid_pin(entry.get(field))}
    if bad:
        raise RegistryError(
            f"model slot {slot!r} has null or placeholder pins (null / PIN- are rejected): {bad}"
        )
    if entry.get("gated") and entry.get("access_approved") is not True:
        raise RegistryError(
            f"model slot {slot!r} is gated and access_approved is not true; "
            "record HF approval in configs/models.yaml first"
        )
    return entry


def _price_entry(prices: Any, slot: str) -> dict[str, Any] | None:
    if isinstance(prices, dict):
        entries = prices.get("entries") or []
    elif isinstance(prices, (list, tuple)):
        entries = list(prices)
    else:
        entries = []
    for entry in entries:
        if isinstance(entry, dict) and entry.get("slot") == slot:
            return dict(entry)
    return None


def build_adapter(
    entry: dict[str, Any],
    *,
    parse_fn: Any = None,
    prices: Any = None,
    decode_params: DecodeParams | None = None,
    dtype: str | None = None,
    tensor_parallel_size: int = 1,
    gpu_memory_utilization: float = 0.90,
    max_model_len: int = 2048,
) -> Any:
    """Lazily import and construct the adapter for a roster entry.

    Selection rules are re-validated here so a raw entry cannot bypass them.
    """
    if not isinstance(entry, dict):
        raise RegistryError("model entry must be a mapping")
    slot = entry.get("slot")
    if not isinstance(slot, str) or not slot:
        raise RegistryError("model entry is missing a slot")
    checked = select_slot([entry], slot)
    role = checked.get("role")
    provider = checked.get("provider")
    common: dict[str, Any] = {
        "slot": slot,
        "model_id": checked["model_id"],
        "model_revision": checked["revision"],
        "tokenizer_revision": checked["tokenizer_revision"],
    }
    if role == "local_llm":
        from runners.local_vllm import LocalVllmAdapter

        return LocalVllmAdapter(
            **common,
            quantisation=checked.get("quantisation") or "bf16",
            parse_fn=parse_fn,
            decode_params=decode_params,
            dtype=dtype,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
        )
    if role == "anchor":
        from runners.hf_classifier import HfClassifierAdapter

        return HfClassifierAdapter(
            **common,
            quantisation=checked.get("quantisation") or "fp32",
            decode_params=decode_params,
        )
    if role == "api_llm":
        price = _price_entry(prices, slot)
        api_common: dict[str, Any] = {
            "slot": slot,
            "model_id": checked["model_id"],
            "model_revision": checked["revision"],
        }
        if provider == "openai":
            from runners.api_openai import OpenAiAdapter

            return OpenAiAdapter(
                **api_common, parse_fn=parse_fn, price=price, decode_params=decode_params
            )
        if provider == "anthropic":
            from runners.api_anthropic import AnthropicAdapter

            return AnthropicAdapter(
                **api_common, parse_fn=parse_fn, price=price, decode_params=decode_params
            )
        raise RegistryError(f"unsupported api provider {provider!r} for slot {slot!r}")
    raise RegistryError(f"unsupported role {role!r} for slot {slot!r}")
