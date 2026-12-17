"""HuggingFace sequence-classification adapter (FOMC-RoBERTa anchor).

Gets the bare sentence only; prompt format/config never reaches it.
Heavy libraries are imported lazily.
"""
from __future__ import annotations

import time
from typing import Any

from runners.base import ADAPTER_VERSION, DecodeParams, RawOutput

NAME_TO_LABEL = {"dovish": 0, "hawkish": 1, "neutral": 2}
DEFAULT_ID2LABEL = {0: "dovish", 1: "hawkish", 2: "neutral"}


def normalise_id2label(raw: Any, num_labels: int | None = None) -> dict[int, str]:
    """Return ``{index: lowercase label name}`` from a model's id2label mapping."""
    out: dict[int, str] = {}
    if isinstance(raw, dict):
        for key, value in raw.items():
            try:
                idx = int(key)
            except (TypeError, ValueError):
                continue
            out[idx] = str(value).strip().lower()
    if not out:
        n = int(num_labels) if num_labels else 3
        for idx in range(n):
            out[idx] = DEFAULT_ID2LABEL.get(idx, str(idx))
    return out


class HfClassifierAdapter:
    """Classifier adapter returning argmax label, probabilities in meta."""

    kind = "classifier"
    retry_transient = False
    adapter_version = ADAPTER_VERSION

    def __init__(
        self,
        slot: str,
        model_id: str,
        model_revision: str,
        tokenizer_revision: str | None = None,
        quantisation: str = "fp32",
        id2label: dict[Any, Any] | None = None,
        decode_params: DecodeParams | None = None,
    ) -> None:
        self.slot = slot
        self.model_id = model_id
        self.model_revision = model_revision
        self.tokenizer_revision = tokenizer_revision or model_revision
        self.quantisation = quantisation or "fp32"
        self.id2label = dict(id2label) if id2label else None
        # Classifiers do not decode text; keep an explicit zero-token default.
        self.decode_params = decode_params or DecodeParams(max_new_tokens=0)
        self._label_map: dict[int, tuple[int, str]] = {}
        self._tokenizer: Any = None
        self._model: Any = None
        self._torch: Any = None
        self._prepared = False

    def _build_label_map(self) -> dict[int, tuple[int, str]]:
        raw = self.id2label or {}
        names = normalise_id2label(raw)
        mapping: dict[int, tuple[int, str]] = {}
        matched = False
        for idx, name in names.items():
            if name in NAME_TO_LABEL:
                mapping[idx] = (NAME_TO_LABEL[name], name)
                matched = True
        for idx in names:
            if idx in mapping:
                continue
            if matched:
                # Name unknown: fall back to positional id when it is a valid label.
                label_id = idx if idx in DEFAULT_ID2LABEL else 0
                mapping[idx] = (label_id, DEFAULT_ID2LABEL.get(label_id, str(idx)))
            else:
                mapping[idx] = (idx, DEFAULT_ID2LABEL.get(idx, str(idx)))
        return mapping

    def prepare(self) -> None:
        if self._prepared:
            return
        import torch  # type: ignore
        from transformers import (  # type: ignore
            AutoModelForSequenceClassification,
            AutoTokenizer,
        )

        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_id, revision=self.tokenizer_revision
        )
        self._model = AutoModelForSequenceClassification.from_pretrained(
            self.model_id,
            revision=self.model_revision,
            trust_remote_code=False,
        )
        self._model.eval()
        if self.id2label is None:
            config_map = getattr(self._model.config, "id2label", None)
            num_labels = getattr(self._model.config, "num_labels", None)
            self.id2label = normalise_id2label(config_map, num_labels)
        self._label_map = self._build_label_map()
        self._prepared = True

    def infer(
        self,
        prompt_text: str,
        *,
        label_tokens: dict[str, int] | None = None,
        decode: DecodeParams | None = None,
    ) -> RawOutput:
        if not self._prepared:
            self.prepare()
        torch = self._torch
        t0 = time.perf_counter()
        enc = self._tokenizer(
            prompt_text, return_tensors="pt", truncation=False, add_special_tokens=True
        )
        device = getattr(self._model, "device", None)
        if device is not None:
            enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            logits = self._model(**enc).logits[0]
            probs = torch.softmax(logits, dim=-1).tolist()
        probs = [float(p) for p in probs]
        argmax = max(range(len(probs)), key=lambda i: probs[i])
        default_id = argmax if argmax in DEFAULT_ID2LABEL else 0
        label_id, name = self._label_map.get(
            argmax, (default_id, DEFAULT_ID2LABEL.get(default_id, str(argmax)))
        )
        latency_ms = int((time.perf_counter() - t0) * 1000)
        return RawOutput(
            raw_text=name,
            parsed_label=int(label_id),
            parsed=True,
            input_tokens=0,
            output_tokens=0,
            cost_usd=0.0,
            latency_ms=latency_ms,
            meta={
                "probs": probs,
                "argmax": int(argmax),
                "id2label": {str(k): v for k, v in (self.id2label or {}).items()},
            },
        )

    def close(self) -> None:
        self._model = None
        self._tokenizer = None
        if self._torch is not None:
            try:
                if self._torch.cuda.is_available():
                    self._torch.cuda.empty_cache()
            except Exception:
                pass
        self._torch = None
        self._prepared = False
