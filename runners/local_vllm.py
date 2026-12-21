"""Local open-weights LLM adapter: vLLM primary, HuggingFace transformers fallback.

Heavy libraries (vllm, torch, transformers) are imported only inside methods.
"""
from __future__ import annotations

import gc
import sys
import time
from typing import Any, Callable

from runners.base import ADAPTER_VERSION, DecodeParams, RawOutput, apply_parser


def _cleanup_call(label: str, fn: Any) -> None:
    """Call an optional teardown hook; log failures instead of hiding them."""
    if not callable(fn):
        return
    try:
        fn()
    except Exception as exc:  # pragma: no cover - defensive teardown
        print(f"warning: vLLM {label} failed: {type(exc).__name__}: {exc}", file=sys.stderr)


class LocalVllmAdapter:
    """Greedy local LLM adapter over rendered prompt text."""

    kind = "llm"
    retry_transient = False
    adapter_version = ADAPTER_VERSION

    def __init__(
        self,
        slot: str,
        model_id: str,
        model_revision: str,
        tokenizer_revision: str | None = None,
        quantisation: str = "bf16",
        parse_fn: Callable[[str, dict[str, int]], Any] | None = None,
        max_model_len: int = 2048,
        decode_params: DecodeParams | None = None,
        dtype: str | None = None,
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.90,
    ) -> None:
        self.slot = slot
        self.model_id = model_id
        self.model_revision = model_revision
        self.tokenizer_revision = tokenizer_revision or model_revision
        self.quantisation = quantisation or "bf16"
        self.parse_fn = parse_fn
        self.max_model_len = int(max_model_len)
        self.decode_params = decode_params or DecodeParams()
        self.dtype = dtype  # None -> vLLM "auto"; on T4 pass "float16"
        self.tensor_parallel_size = int(tensor_parallel_size)
        self.gpu_memory_utilization = float(gpu_memory_utilization)
        self._backend: str | None = None
        self._llm: Any = None
        self._model: Any = None
        self._tokenizer: Any = None
        self._torch: Any = None
        self._prepared = False

    # ------------------------------------------------------------------ setup
    def prepare(self) -> None:
        if self._prepared:
            return
        try:
            from vllm import LLM  # type: ignore

            self._llm = LLM(
                model=self.model_id,
                revision=self.model_revision,
                tokenizer_revision=self.tokenizer_revision,
                dtype=self.dtype or "auto",
                max_model_len=self.max_model_len,
                tensor_parallel_size=self.tensor_parallel_size,
                gpu_memory_utilization=self.gpu_memory_utilization,
                trust_remote_code=False,
            )
            self._backend = "vllm"
            try:
                self._tokenizer = self._llm.get_tokenizer()
            except Exception:
                self._tokenizer = None
        except ImportError:
            import torch  # type: ignore
            from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

            self._torch = torch
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_id, revision=self.tokenizer_revision
            )
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                revision=self.model_revision,
                torch_dtype="auto",
                device_map="auto",
                trust_remote_code=False,
            )
            self._model.eval()
            self._backend = "transformers"
        self._prepared = True

    # ------------------------------------------------------------------ infer
    def _count_tokens(self, text: str) -> int:
        if self._tokenizer is None:
            return max(1, len(text) // 4)
        try:
            return len(self._tokenizer.encode(text, add_special_tokens=True))
        except Exception:
            return max(1, len(text) // 4)

    def infer(
        self,
        prompt_text: str,
        *,
        label_tokens: dict[str, int] | None,
        decode: DecodeParams,
    ) -> RawOutput:
        if not self._prepared:
            self.prepare()
        decode = decode or self.decode_params
        n_in = self._count_tokens(prompt_text)
        limit = self.max_model_len - int(decode.max_new_tokens)
        if n_in > limit:
            raise ValueError(
                f"prompt has {n_in} tokens, exceeding max_model_len={self.max_model_len} "
                f"with max_new_tokens={decode.max_new_tokens}; truncation is disabled"
            )
        t0 = time.perf_counter()
        if self._backend == "vllm":
            from vllm import SamplingParams  # type: ignore

            sp_kwargs: dict[str, Any] = {
                "max_tokens": int(decode.max_new_tokens),
                "temperature": float(decode.temperature) if decode.do_sample else 0.0,
            }
            if decode.stop:
                sp_kwargs["stop"] = list(decode.stop)
            sampling = SamplingParams(**sp_kwargs)
            outputs = self._llm.generate([prompt_text], sampling, use_tqdm=False)
            generation = outputs[0]
            completion = generation.outputs[0]
            raw = completion.text or ""
            in_tok = len(getattr(generation, "prompt_token_ids", None) or []) or n_in
            out_tok = len(getattr(completion, "token_ids", None) or [])
            meta: dict[str, Any] = {
                "backend": "vllm",
                "finish_reason": getattr(completion, "finish_reason", None),
                "dtype": self.dtype or "auto",
            }
        else:
            torch = self._torch
            enc = self._tokenizer(
                prompt_text, return_tensors="pt", truncation=False, add_special_tokens=True
            )
            device = getattr(self._model, "device", None)
            if device is not None:
                enc = {k: v.to(device) for k, v in enc.items()}
            in_tok = int(enc["input_ids"].shape[1])
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": int(decode.max_new_tokens),
                "do_sample": bool(decode.do_sample),
                "pad_token_id": getattr(self._tokenizer, "eos_token_id", None),
            }
            if decode.do_sample:
                gen_kwargs["temperature"] = float(decode.temperature)
            with torch.no_grad():
                out_ids = self._model.generate(**enc, **gen_kwargs)
            new_ids = out_ids[0][in_tok:]
            raw = self._tokenizer.decode(new_ids, skip_special_tokens=True)
            out_tok = int(new_ids.shape[0])
            meta = {"backend": "transformers"}
        latency_ms = int((time.perf_counter() - t0) * 1000)
        parsed, label = apply_parser(self.parse_fn, raw, label_tokens)
        return RawOutput(
            raw_text=raw,
            parsed_label=label,
            parsed=parsed,
            input_tokens=int(in_tok),
            output_tokens=int(out_tok),
            cost_usd=0.0,
            latency_ms=latency_ms,
            meta=meta,
        )

    # ------------------------------------------------------------------ close
    def close(self) -> None:
        llm = self._llm
        self._llm = None
        self._model = None
        self._tokenizer = None
        if llm is not None:
            # Stop the vLLM engine and its worker processes before another model
            # loads in the same process (for example Part B's L1,L2,L3 run).
            engine = getattr(llm, "llm_engine", None)
            core = getattr(engine, "engine_core", None)
            _cleanup_call("engine shutdown", getattr(core, "shutdown", None))
            del engine, core
            del llm
            # vLLM keeps process-global distributed state; clear it so a second
            # LLM(...) in the same process starts clean.
            try:
                import vllm.distributed as vdist  # type: ignore
            except Exception as exc:
                print(
                    f"warning: vLLM distributed import failed during close: {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                )
                vdist = None
            cleanup_fn = (
                getattr(vdist, "cleanup_dist_env_and_memory", None) if vdist is not None else None
            )
            if callable(cleanup_fn):
                _cleanup_call("distributed cleanup", cleanup_fn)
            else:
                _cleanup_call(
                    "model-parallel cleanup",
                    getattr(vdist, "destroy_model_parallel", None) if vdist is not None else None,
                )
                _cleanup_call(
                    "distributed environment cleanup",
                    getattr(vdist, "destroy_distributed_environment", None) if vdist is not None else None,
                )
        # Collect reference cycles so vLLM finalizers free GPU memory before the next slot.
        gc.collect()
        if self._torch is not None:
            try:
                if self._torch.cuda.is_available():
                    self._torch.cuda.empty_cache()
            except Exception:
                pass
        self._torch = None
        self._prepared = False
