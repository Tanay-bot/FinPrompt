#!/usr/bin/env python3
"""Part A runner CLI: run one model slot over a prompt-configuration grid.

Examples (from the repo root):
    python scripts/run_part_a.py --slot L1 --grid all56 --require-clean
    python scripts/run_part_a.py --slot A0 --grid bare --require-clean
    python scripts/run_part_a.py --slot L1 --pilot 20 --seed 20261217

Zero-budget release: API slots A1/A2 are disabled and rejected by the registry;
local slots and the anchor run on free-tier GPUs only.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

GRID_CHOICES = ["all56", "ofat", "random40", "api28", "bare"]


def _sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_yaml(path: Path) -> dict:
    import yaml

    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise SystemExit(f"{path}: expected a YAML mapping")
    return data


def _make_task(data_dir: Path):
    from tasks.fomc import FomcTask

    try:
        params = inspect.signature(FomcTask).parameters
    except (TypeError, ValueError):
        params = {}
    if "data_dir" in params:
        return FomcTask(data_dir=str(data_dir))
    return FomcTask()


def _read_json(path: Path) -> dict:
    if not path.is_file():
        raise SystemExit(f"missing config file: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _load_grid(configs_dir: Path, grid: str) -> tuple[list[dict], str, str | None, str | None]:
    """Return (config dicts, grid label, config-set path, config-set sha256)."""
    ofat_path = configs_dir / "grid_ofat.json"
    rand_path = configs_dir / "grid_random40.json"
    if grid == "bare":
        return [], "bare", None, None
    if grid == "ofat":
        ofat = _read_json(ofat_path)
        return [dict(e["config"]) for e in ofat["configs"]], grid, str(ofat_path), _sha256_file(ofat_path)
    if grid == "random40":
        rand = _read_json(rand_path)
        return [dict(e["config"]) for e in rand["configs"]], grid, str(rand_path), _sha256_file(rand_path)
    if grid == "all56":
        ofat = _read_json(ofat_path)
        rand = _read_json(rand_path)
        configs = [dict(e["config"]) for e in ofat["configs"]] + [dict(e["config"]) for e in rand["configs"]]
        combined = hashlib.sha256(ofat_path.read_bytes() + rand_path.read_bytes()).hexdigest()
        return configs, grid, f"{ofat_path}+{rand_path}", combined
    if grid == "api28":
        ofat = _read_json(ofat_path)
        rand = _read_json(rand_path)
        configs = [dict(e["config"]) for e in ofat["configs"]] + [
            dict(e["config"]) for e in rand["configs"] if e.get("api_reduced")
        ]
        combined = hashlib.sha256(ofat_path.read_bytes() + rand_path.read_bytes()).hexdigest()
        return configs, grid, f"{ofat_path}+{rand_path}[api_reduced]", combined
    raise SystemExit(f"unknown grid {grid!r}")


def _resolve_demo_pairs(task, configs_dir: Path, revision: str) -> list[tuple[int, str]]:
    picks_path = configs_dir / "demos_fomc.json"
    picks = _read_json(picks_path).get("picks", [])
    if len(picks) != 4:
        raise SystemExit(f"{picks_path}: expected 4 picks, got {len(picks)}")
    train = task.load_split("train", revision)
    by_id = {ex.example_id: ex for ex in train}
    pairs: list[tuple[int, str]] = []
    for pick in picks:
        example_id = pick.get("example_id")
        ex = by_id.get(example_id)
        if ex is None:
            raise SystemExit(f"demo pick {example_id!r} not found in the train split")
        if int(ex.label) != int(pick["label"]):
            raise SystemExit(
                f"demo pick {example_id!r}: label {ex.label} != demos_fomc.json {pick['label']}"
            )
        pairs.append((int(pick["label"]), ex.text.strip()))
    return pairs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run one finprompt Part A model slot over a prompt-format grid."
    )
    parser.add_argument("--slot", required=True, help="model slot: L1, L2, L3 or A0 (A1/A2 disabled)")
    parser.add_argument("--grid", choices=GRID_CHOICES, default="all56")
    parser.add_argument("--pilot", type=int, default=None, help="run only N deterministically sampled examples")
    parser.add_argument("--seed", type=int, default=20261217)
    parser.add_argument("--split", default="test")
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--cache", default="cache/responses.sqlite")
    parser.add_argument("--require-clean", action="store_true")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--configs-dir", default="configs")
    parser.add_argument("--data-dir", default="data/fomc_communication")
    parser.add_argument(
        "--dtype",
        choices=["auto", "float16", "bfloat16", "float32"],
        default=None,
        help="vLLM dtype; on T4 GPUs use float16 (auto may select bfloat16)",
    )
    parser.add_argument(
        "--tensor-parallel-size",
        type=int,
        default=1,
        help="vLLM tensor parallel size (2 on Kaggle 2x T4)",
    )
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--max-model-len", type=int, default=2048)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configs_dir = Path(args.configs_dir)
    data_dir = Path(args.data_dir)

    base = _load_yaml(configs_dir / "base.yaml")
    models = _load_yaml(configs_dir / "models.yaml")
    prices = _load_yaml(configs_dir / "prices.yaml")
    revision = str(base["dataset"]["revision"])

    from runners.base import DecodeParams
    from runners.budget import Budget, BudgetExceeded
    from runners.cache import ResponseCache
    from runners.orchestrator import DirtyWorktreeError, run_grid
    from runners.registry import RegistryError, build_adapter, select_slot

    try:
        entry = select_slot(models, args.slot)
    except RegistryError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    decode_cfg = dict(models.get("decode") or {})
    decode = DecodeParams.from_dict(decode_cfg) if decode_cfg else DecodeParams()

    task = _make_task(data_dir)
    examples = list(task.load_split(args.split, revision))
    if not examples:
        raise SystemExit("no examples loaded from the split")

    notes_parts: list[str] = []
    pre_sampled = None
    if args.pilot is not None:
        n = max(1, min(int(args.pilot), len(examples)))
        all_ids = sorted(ex.example_id for ex in examples)
        picked = set(random.Random(args.seed).sample(all_ids, n))
        pre_sampled = [ex for ex in examples if ex.example_id in picked]
        notes_parts.append(
            "pilot n=%d seed=%d ids=%s" % (len(pre_sampled), args.seed, ",".join(sorted(picked)))
        )
        examples = pre_sampled

    grid = args.grid
    role = entry.get("role")
    if role == "anchor" and grid != "bare":
        print(
            f"note: slot {args.slot} is the classifier anchor; forcing --grid bare (was {grid})",
            file=sys.stderr,
        )
        grid = "bare"
    if grid == "bare" and role != "anchor":
        print("error: --grid bare is only valid for the classifier anchor", file=sys.stderr)
        return 2

    configs, grid_label, grid_path, grid_sha = _load_grid(configs_dir, grid)

    demo_pairs: list[tuple[int, str]] | None = None
    if any(str(cfg.get("shots", "k0")) != "k0" for cfg in configs):
        demo_pairs = _resolve_demo_pairs(task, configs_dir, revision)

    def render_fn(config: dict, sentence: str):
        from perturb.render import render

        shots = config.get("shots", "k0")
        if shots == "k0":
            demos = None
        elif shots == "k4_A":
            demos = demo_pairs
        elif shots == "k4_B":
            demos = list(reversed(demo_pairs or []))
        else:
            raise ValueError(f"unknown shots level {shots!r}")
        return render(config, sentence, demos=demos)

    now = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    scope = "pilot" if args.pilot is not None else "parta"
    run_id = args.run_id or f"{now}_{scope}_{args.slot}_{grid_label}"

    config_set = {
        "name": f"{args.slot}_{grid_label}",
        "path": grid_path,
        "sha256": grid_sha,
        "n_configs": len(configs) if configs else 1,
    }

    cache_path = Path(args.cache)
    cache = ResponseCache(cache_path)
    budget = Budget(
        cap_usd=float((base.get("budget") or {}).get("cap_usd", 0.0)),
        prices=prices,
        db_path=cache_path,
    )
    used_argv = list(argv) if argv is not None else sys.argv[1:]
    command = "python scripts/run_part_a.py" + (" " + " ".join(used_argv) if used_argv else "")

    try:
        adapter = build_adapter(
            entry,
            parse_fn=task.parse_output,
            prices=prices,
            decode_params=decode,
            dtype=None if args.dtype in (None, "auto") else args.dtype,
            tensor_parallel_size=args.tensor_parallel_size,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_model_len=args.max_model_len,
        )
        dataset_sha = _sha256_file(data_dir / f"{args.split}.csv")
        result = run_grid(
            task=task,
            adapters=[adapter],
            configs=configs,
            split=args.split,
            dataset_revision=revision,
            run_id=run_id,
            runs_dir=args.runs_dir,
            cache=cache,
            budget=budget,
            render_fn=render_fn,
            require_clean=bool(args.require_clean),
            examples=pre_sampled,
            command=command,
            dataset_repo=str((base.get("dataset") or {}).get("repo", "gtfintechlab/fomc_communication")),
            dataset_seed=int((base.get("dataset") or {}).get("primary_seed", 944601)),
            dataset_sha256=dataset_sha,
            config_set=config_set,
            notes="; ".join(notes_parts),
        )
    except DirtyWorktreeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except BudgetExceeded as exc:
        print(f"budget refused: {exc}", file=sys.stderr)
        return 3
    finally:
        for obj in (cache, budget):
            close = getattr(obj, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass

    print(f"manifest: {result.manifest_path}")
    print(f"predictions: {result.predictions_path}")
    print("counts: " + json.dumps(result.counts, sort_keys=True))
    print("spend_usd: " + json.dumps(result.spend_usd, sort_keys=True))
    return 0 if result.counts.get("missing", 1) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
