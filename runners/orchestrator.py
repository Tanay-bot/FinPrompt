"""Run orchestration: cache-first loop, budget preflight, predictions and manifests.

Importing this module stays light: cache/budget are imported inside run_grid().
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from runners.base import (
    ADAPTER_VERSION,
    MANIFEST_SCHEMA,
    DecodeParams,
    make_prediction_row,
)

API_SLOTS = frozenset({"A1", "A2"})
DEFAULT_DATASET_REPO = "gtfintechlab/fomc_communication"


class OrchestratorError(RuntimeError):
    """Base error for orchestration failures."""


class DirtyWorktreeError(OrchestratorError):
    """Raised when require_clean is set and ``git status --porcelain`` is non-empty."""


@dataclass
class RunResult:
    run_id: str
    manifest_path: Path
    predictions_path: Path
    counts: dict[str, int]
    spend_usd: dict[str, float]


# --------------------------------------------------------------------- helpers
def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run_git(args: list[str], repo_dir: Path) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return 127, "", str(exc)
    return proc.returncode, proc.stdout, proc.stderr


def _git_info(repo_dir: Path) -> tuple[str | None, bool]:
    rc, out, _ = _run_git(["status", "--porcelain"], repo_dir)
    dirty = True if rc != 0 else bool(out.strip())
    rc2, out2, _ = _run_git(["rev-parse", "HEAD"], repo_dir)
    commit = out2.strip() if rc2 == 0 and out2.strip() else None
    return commit, dirty


def _package_versions() -> dict[str, str]:
    versions: dict[str, str] = {"python": platform.python_version()}
    try:
        from importlib import metadata
    except Exception:  # pragma: no cover - stdlib always present
        return versions
    for name in (
        "PyYAML",
        "numpy",
        "pandas",
        "torch",
        "transformers",
        "vllm",
        "accelerate",
        "openai",
        "anthropic",
        "huggingface_hub",
        "rapidfuzz",
        "matplotlib",
    ):
        try:
            versions[name.lower()] = metadata.version(name)
        except Exception:
            continue
    return versions


def _normalise_decode(adapter: Any) -> DecodeParams:
    dec = getattr(adapter, "decode_params", None)
    if dec is None:
        return DecodeParams()
    if isinstance(dec, DecodeParams):
        return dec
    if isinstance(dec, dict):
        return DecodeParams.from_dict(dec)
    to_dict = getattr(dec, "to_dict", None)
    if callable(to_dict):
        return DecodeParams.from_dict(to_dict())
    return DecodeParams()


def _decode_json(decode: DecodeParams) -> str:
    return json.dumps(decode.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _adapter_model_entry(adapter: Any) -> dict[str, Any]:
    revision = adapter.model_revision
    tokenizer_revision = getattr(adapter, "tokenizer_revision", None) or revision
    return {
        "slot": adapter.slot,
        "model_id": adapter.model_id,
        "model_revision": revision,
        "tokenizer_revision": tokenizer_revision,
        "quantisation": getattr(adapter, "quantisation", None),
        "adapter_version": getattr(adapter, "adapter_version", ADAPTER_VERSION),
    }


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _infer_with_retry(
    adapter: Any,
    prompt_text: str,
    label_tokens: dict[str, int] | None,
    decode: DecodeParams,
    max_attempts: int = 3,
) -> Any:
    retry = bool(getattr(adapter, "retry_transient", False)) or adapter.slot in API_SLOTS
    attempts = max(1, int(max_attempts)) if retry else 1
    for attempt in range(attempts):
        try:
            return adapter.infer(prompt_text, label_tokens=label_tokens, decode=decode)
        except Exception:
            if attempt + 1 >= attempts:
                raise
            time.sleep(min(0.5 * (2**attempt), 8.0))
    raise RuntimeError("unreachable")  # pragma: no cover


# --------------------------------------------------------------------- run_grid
def run_grid(
    *,
    task: Any,
    adapters: Any,
    configs: Any,
    split: str,
    dataset_revision: str,
    run_id: str,
    runs_dir: str | Path,
    cache: Any,
    budget: Any,
    render_fn: Any,
    require_clean: bool = True,
    examples: Any = None,
    command: str | None = None,
    dataset_repo: str | None = None,
    dataset_seed: int = 944601,
    dataset_sha256: str | None = None,
    dataset_n: int | None = None,
    config_set: dict[str, Any] | None = None,
    notes: str = "",
    repo_dir: str | Path | None = None,
) -> RunResult:
    """Run every (adapter, config, example) with cache-first, budget-checked calls."""
    from runners.cache import make_cache_key

    repo = Path(repo_dir) if repo_dir is not None else Path.cwd()
    started_utc = utc_now()

    # 1. Cleanliness gate happens before any adapter call or cache write.
    if require_clean:
        rc, out, err = _run_git(["status", "--porcelain"], repo)
        if rc != 0:
            raise DirtyWorktreeError(
                f"cannot verify worktree cleanliness in {repo}: {err.strip() or 'git status failed'}"
            )
        if out.strip():
            raise DirtyWorktreeError(
                "worktree is dirty (git status --porcelain is non-empty); "
                "commit or stash before a run with require_clean=True"
            )

    adapter_list: list[Any] = list(adapters) if isinstance(adapters, (list, tuple)) else [adapters]
    if not adapter_list:
        raise ValueError("run_grid needs at least one adapter")
    config_list: list[dict[str, Any]] = list(configs or [])
    for adapter in adapter_list:
        if getattr(adapter, "kind", None) not in {"llm", "classifier"}:
            raise ValueError(
                f"adapter {getattr(adapter, 'slot', adapter)!r} has unsupported kind "
                f"{getattr(adapter, 'kind', None)!r}"
            )
    if any(a.kind == "llm" for a in adapter_list) and not config_list:
        raise ValueError("configs must be non-empty when an LLM adapter is present")

    if examples is not None:
        example_list = list(examples)
    else:
        example_list = list(task.load_split(split, dataset_revision))
    if not example_list:
        raise ValueError("no examples to run")
    if dataset_n is not None and int(dataset_n) < len(example_list):
        raise ValueError(
            f"dataset_n ({dataset_n}) must be >= number of examples ({len(example_list)})"
        )

    out_dir = Path(runs_dir) / run_id
    predictions_path = out_dir / "predictions.jsonl"
    manifest_path = out_dir / "manifest.json"

    decode_by_slot = {a.slot: _normalise_decode(a) for a in adapter_list}
    decode_jsons = {slot: _decode_json(dec) for slot, dec in decode_by_slot.items()}

    planned = 0
    for adapter in adapter_list:
        if adapter.kind == "classifier":
            planned += len(example_list)
        else:
            planned += len(config_list) * len(example_list)

    rows: list[dict[str, Any]] = []
    cache_hits = 0
    new_calls = 0
    spend_estimate = 0.0
    spend_actual = 0.0
    failure: BaseException | None = None
    error_text: str | None = None

    def handle(
        adapter: Any,
        example: Any,
        config_id: str,
        prompt_text: str,
        prompt_hash: str,
        label_tokens: dict[str, int] | None,
        decode: DecodeParams,
        decode_json: str,
    ) -> None:
        nonlocal cache_hits, new_calls, spend_estimate, spend_actual
        key = make_cache_key(
            model_id=adapter.model_id,
            model_revision=adapter.model_revision,
            adapter_version=ADAPTER_VERSION,
            task_version=task.version,
            config_id=config_id,
            prompt_hash=prompt_hash,
            decode_params=decode.to_dict(),
            dataset_revision=dataset_revision,
            example_id=example.example_id,
        )
        hit = cache.get(key)
        if hit is not None:
            cache_hits += 1
            parsed = bool(hit.get("parsed"))
            predicted = hit.get("parsed_label") if parsed else None
            if predicted is not None:
                try:
                    predicted = int(predicted)
                except (TypeError, ValueError):
                    parsed, predicted = False, None
            else:
                parsed = False
            rows.append(
                make_prediction_row(
                    run_id=run_id,
                    example_id=example.example_id,
                    slot=adapter.slot,
                    model_id=adapter.model_id,
                    model_revision=adapter.model_revision,
                    config_id=config_id,
                    prompt_hash=prompt_hash,
                    raw_output=hit.get("raw_output", "") or "",
                    gold_label=int(example.label),
                    predicted_label=predicted,
                    parsed=parsed,
                    cached=True,
                    input_tokens=int(hit.get("input_tokens") or 0),
                    output_tokens=int(hit.get("output_tokens") or 0),
                    cost_usd=float(hit.get("cost_usd") or 0.0),
                    latency_ms=0,
                )
            )
            return

        est_in = _estimate_tokens(prompt_text)
        est_out = int(decode.max_new_tokens)
        estimate = float(budget.estimate_cost(adapter.slot, est_in, est_out))
        budget.preflight(estimate)
        raw = _infer_with_retry(adapter, prompt_text, label_tokens, decode)
        new_calls += 1
        spend_estimate += estimate
        out_cost = float(getattr(raw, "cost_usd", 0.0) or 0.0)
        spend_actual += out_cost
        in_toks = int(getattr(raw, "input_tokens", 0) or 0)
        out_toks = int(getattr(raw, "output_tokens", 0) or 0)
        parsed = bool(getattr(raw, "parsed", False))
        predicted = getattr(raw, "parsed_label", None)
        if parsed and predicted is not None:
            try:
                predicted = int(predicted)
            except (TypeError, ValueError):
                parsed, predicted = False, None
        else:
            parsed, predicted = False, None
        raw_text = getattr(raw, "raw_text", "") or ""
        cache.put(
            key,
            {
                "model_id": adapter.model_id,
                "model_revision": adapter.model_revision,
                "adapter_version": ADAPTER_VERSION,
                "task_version": task.version,
                "config_id": config_id,
                "prompt_hash": prompt_hash,
                "decode_params_json": decode_json,
                "dataset_revision": dataset_revision,
                "example_id": example.example_id,
                "raw_output": raw_text,
                "parsed_label": predicted,
                "parsed": parsed,
                "input_tokens": in_toks,
                "output_tokens": out_toks,
                "cost_usd": out_cost,
                "created_utc": utc_now(),
            },
        )
        budget.record(
            run_id=run_id,
            slot=adapter.slot,
            model_id=adapter.model_id,
            request_id=f"{run_id}:{adapter.slot}:{config_id}:{example.example_id}",
            input_tokens=in_toks,
            output_tokens=out_toks,
            cost_usd=out_cost,
            kind="call",
        )
        rows.append(
            make_prediction_row(
                run_id=run_id,
                example_id=example.example_id,
                slot=adapter.slot,
                model_id=adapter.model_id,
                model_revision=adapter.model_revision,
                config_id=config_id,
                prompt_hash=prompt_hash,
                raw_output=raw_text,
                gold_label=int(example.label),
                predicted_label=predicted,
                parsed=parsed,
                cached=False,
                input_tokens=in_toks,
                output_tokens=out_toks,
                cost_usd=out_cost,
                latency_ms=int(getattr(raw, "latency_ms", 0) or 0),
            )
        )

    try:
        for adapter in adapter_list:
            prep = getattr(adapter, "prepare", None)
            if callable(prep):
                prep()
        for adapter in adapter_list:
            decode = decode_by_slot[adapter.slot]
            decode_json = decode_jsons[adapter.slot]
            if adapter.kind == "classifier":
                for example in example_list:
                    bare = task.classifier_input(example)
                    handle(
                        adapter,
                        example,
                        "anchor-bare",
                        bare,
                        sha256_text(bare),
                        None,
                        decode,
                        decode_json,
                    )
            else:
                for config in config_list:
                    for example in example_list:
                        rendered = render_fn(config, example.text)
                        handle(
                            adapter,
                            example,
                            rendered.config_id,
                            rendered.text,
                            rendered.prompt_hash,
                            rendered.label_tokens,
                            decode,
                            decode_json,
                        )
    except BaseException as exc:  # noqa: BLE001 - keep the failure, mark the run failed
        failure = exc
        error_text = f"{type(exc).__name__}: {exc}"
    finally:
        for adapter in adapter_list:
            close = getattr(adapter, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass

    # Outputs are always written (a failed run is still recorded).
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(predictions_path, "w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    predictions_sha = sha256_file(predictions_path)

    parsed_n = sum(1 for r in rows if r["parsed"])
    correct_n = sum(1 for r in rows if r["correct"])
    counts = {
        "planned": int(planned),
        "attempted": int(cache_hits + new_calls),
        "cache_hits": int(cache_hits),
        "new_calls": int(new_calls),
        "parsed": int(parsed_n),
        "unparsed": int(len(rows) - parsed_n),
        "correct": int(correct_n),
        "missing": int(planned - len(rows)),
    }
    status = "complete" if failure is None and counts["missing"] == 0 else "failed"

    spend = {
        "estimate": round(float(spend_estimate), 10),
        "actual": round(float(spend_actual), 10),
        "ledger_total": float(budget.ledger_total()),
        "cap_usd": float(budget.cap_usd),
    }

    all_classifier = all(a.kind == "classifier" for a in adapter_list)
    cs = dict(config_set or {})
    cs.setdefault("name", "bare" if all_classifier else "custom")
    cs.setdefault("path", None)
    cs.setdefault("sha256", None)
    cs.setdefault("n_configs", 1 if all_classifier else len(config_list))
    cs["n_unique_prompts"] = int(len({r["prompt_hash"] for r in rows}))

    decode_dicts = [dec.to_dict() for dec in decode_by_slot.values()]
    if len({json.dumps(d, sort_keys=True) for d in decode_dicts}) == 1:
        decode_field: Any = decode_dicts[0]
    else:
        decode_field = {
            "by_slot": {slot: dec.to_dict() for slot, dec in decode_by_slot.items()}
        }

    final_notes = notes or ""
    if error_text:
        final_notes = (final_notes + "\n" if final_notes else "") + f"error: {error_text}"
    git_commit, git_dirty = _git_info(repo)

    manifest: dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA,
        "run_id": run_id,
        "status": status,
        "git_commit": git_commit,
        "git_dirty": bool(git_dirty),
        "started_utc": started_utc,
        "finished_utc": utc_now(),
        "command": command if command is not None else " ".join(sys.argv),
        "python": platform.python_version(),
        "package_versions": _package_versions(),
        "dataset": {
            "repo": dataset_repo or DEFAULT_DATASET_REPO,
            "revision": dataset_revision,
            "split": split,
            "seed": int(dataset_seed),
            "n": int(dataset_n) if dataset_n is not None else int(len(example_list)),
            "sha256": dataset_sha256,
        },
        "models": [_adapter_model_entry(a) for a in adapter_list],
        "task_version": task.version,
        "config_set": cs,
        "decode": decode_field,
        "counts": counts,
        "spend_usd": spend,
        "files": {"predictions": "predictions.jsonl", "predictions_sha256": predictions_sha},
        "notes": final_notes,
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    if failure is not None:
        raise failure

    return RunResult(
        run_id=run_id,
        manifest_path=manifest_path,
        predictions_path=predictions_path,
        counts=counts,
        spend_usd=spend,
    )
