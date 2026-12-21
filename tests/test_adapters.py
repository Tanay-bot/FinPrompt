"""Offline tests for adapters, registry and orchestrator (T10).

Uses fake adapters, a fake task and synthetic sentences only. No GPU, no
network, no API keys, no dataset text.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import sqlite3
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runners.base import (  # noqa: E402
    ADAPTER_VERSION,
    MANIFEST_SCHEMA,
    PREDICTION_FIELDS,
    DecodeParams,
    RawOutput,
    apply_parser,
    make_prediction_row,
)
from runners.budget import Budget, BudgetExceeded  # noqa: E402
from runners.cache import ResponseCache  # noqa: E402
from runners.orchestrator import (  # noqa: E402
    DirtyWorktreeError,
    RunResult,
    run_grid,
    sha256_file,
    sha256_text,
)
from runners.registry import (  # noqa: E402
    RegistryError,
    build_adapter,
    load_models,
    load_prices,
    select_slot,
)

REV = "6b0283f55f0005a6d38d49f271d795c21fccc1a3"
LABELS = ("dovish", "hawkish", "neutral")
MANIFEST_KEYS = {
    "schema_version",
    "run_id",
    "status",
    "git_commit",
    "git_dirty",
    "started_utc",
    "finished_utc",
    "command",
    "python",
    "package_versions",
    "dataset",
    "models",
    "task_version",
    "config_set",
    "decode",
    "counts",
    "spend_usd",
    "files",
    "notes",
}
RUN_ID = "20261217T000000Z_parta_L1_all56"


# --------------------------------------------------------------------- fakes
class FakeExample:
    def __init__(self, example_id: str, index: int, text: str, label: int):
        self.example_id = example_id
        self.index = index
        self.text = text
        self.label = int(label)
        self.label_name = LABELS[self.label]
        self.year = 2020
        self.split = "test"
        self.meta = {"orig_index": index}


def make_examples() -> list[FakeExample]:
    return [
        FakeExample("fomc-944601-test-0000", 0, "Synthetic sentence zero.", 0),
        FakeExample("fomc-944601-test-0001", 1, "Synthetic sentence one.", 1),
        FakeExample("fomc-944601-test-0002", 2, "Synthetic sentence two.", 2),
        FakeExample("fomc-944601-test-0003", 3, "Synthetic sentence three.", 1),
        FakeExample("fomc-944601-test-0004", 4, "Synthetic sentence four.", 0),
    ]


class FakeTask:
    name = "fomc"
    version = "fomc-task-1.0"
    labels = LABELS

    def __init__(self, examples: list[FakeExample] | None = None):
        self._examples = list(examples if examples is not None else make_examples())
        self.loaded: list[tuple[str, str]] = []

    def load_split(self, split: str, revision: str) -> list[FakeExample]:
        self.loaded.append((split, revision))
        return list(self._examples)

    def classifier_input(self, example) -> str:
        return example.text.strip()

    def parse_output(self, raw_text: str, label_tokens: dict[str, int]):
        if not raw_text:
            return SimpleNamespace(parsed=False, label=None, token=None)
        pattern = re.compile(
            r"(?<!\w)(" + "|".join(re.escape(t) for t in label_tokens) + r")(?!\w)",
            re.IGNORECASE,
        )
        best = None
        for match in pattern.finditer(raw_text):
            if best is None or match.start() < best.start():
                best = match
        if best is None:
            return SimpleNamespace(parsed=False, label=None, token=None)
        return SimpleNamespace(
            parsed=True, label=label_tokens[best.group(0).lower()], token=best.group(0)
        )


class FakeLLMAdapter:
    kind = "llm"
    adapter_version = ADAPTER_VERSION

    def __init__(
        self,
        slot: str = "L1",
        parse_fn=None,
        response_fn=None,
        model_id: str = "fake/llm-a",
        model_revision: str = "a" * 40,
        quantisation: str = "bf16",
        fail_first_n: int = 0,
        retry_transient: bool = False,
        decode_params: DecodeParams | None = None,
    ):
        self.slot = slot
        self.model_id = model_id
        self.model_revision = model_revision
        self.tokenizer_revision = model_revision
        self.quantisation = quantisation
        self.parse_fn = parse_fn
        self.response_fn = response_fn or (lambda prompt: "hawkish")
        self.decode_params = decode_params or DecodeParams()
        self.retry_transient = retry_transient
        self.fail_first_n = fail_first_n
        self.calls = 0
        self.attempts = 0
        self.prepared = 0
        self.closed = 0
        self.prompts: list[str] = []

    def prepare(self) -> None:
        self.prepared += 1

    def close(self) -> None:
        self.closed += 1

    def infer(self, prompt_text, *, label_tokens, decode):
        self.attempts += 1
        if self.fail_first_n > 0:
            self.fail_first_n -= 1
            raise RuntimeError("transient synthetic failure")
        self.calls += 1
        self.prompts.append(prompt_text)
        raw = self.response_fn(prompt_text)
        parsed, label = apply_parser(self.parse_fn, raw, label_tokens)
        return RawOutput(
            raw_text=raw,
            parsed_label=label,
            parsed=parsed,
            input_tokens=len(prompt_text) // 4,
            output_tokens=1,
            cost_usd=0.0,
            latency_ms=3,
            meta={},
        )


class FakeClassifierAdapter:
    kind = "classifier"
    adapter_version = ADAPTER_VERSION

    def __init__(self, slot: str = "A0"):
        self.slot = slot
        self.model_id = "gtfintechlab/FOMC-RoBERTa"
        self.model_revision = "c" * 40
        self.tokenizer_revision = "c" * 40
        self.quantisation = "fp32"
        self.decode_params = DecodeParams(max_new_tokens=0)
        self.calls = 0
        self.prepared = 0
        self.closed = 0
        self.prompts: list[str] = []

    def prepare(self) -> None:
        self.prepared += 1

    def close(self) -> None:
        self.closed += 1

    def infer(self, prompt_text, *, label_tokens=None, decode=None):
        self.calls += 1
        self.prompts.append(prompt_text)
        return RawOutput(
            raw_text="neutral",
            parsed_label=2,
            parsed=True,
            input_tokens=0,
            output_tokens=0,
            cost_usd=0.0,
            latency_ms=1,
            meta={"probs": [0.1, 0.2, 0.7]},
        )


def make_configs() -> list[dict]:
    return [
        {"separator": "newline", "verbalizer": "hdn", "shots": "k0"},
        {"separator": "pipe", "verbalizer": "hdn", "shots": "k0"},
    ]


def make_render_fn():
    def render_fn(config, sentence):
        text = f"INSTR {sentence} || cfg={config['separator']}/{config['verbalizer']}"
        return SimpleNamespace(
            config_id="cfg-fake-" + config["separator"],
            text=text,
            prompt_hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
            label_tokens={"hawkish": 1, "dovish": 0, "neutral": 2},
        )

    return render_fn


# --------------------------------------------------------------------- helpers
def init_repo(path: Path, dirty: bool = False) -> Path:
    path.mkdir(parents=True, exist_ok=True)

    def git(*args: str) -> None:
        subprocess.run(
            ["git", *args], cwd=str(path), check=True, capture_output=True, text=True
        )

    git("init", "-q")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.com")
    (path / "README.txt").write_text("x\n", encoding="utf-8")
    git("add", "README.txt")
    git("commit", "-q", "-m", "init")
    if dirty:
        (path / "README.txt").write_text("changed\n", encoding="utf-8")
    return path


def read_jsonl(path: Path) -> list[dict]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def run_once(
    tmp_path: Path,
    repo: Path,
    *,
    adapter,
    configs,
    task: FakeTask,
    render_fn,
    run_id: str = RUN_ID,
    cache_path: Path | None = None,
    budget: Budget | None = None,
    **kwargs,
):
    cache_path = cache_path or (tmp_path / "cache" / "responses.sqlite")
    cache = ResponseCache(cache_path)
    budget = budget or Budget(cap_usd=0.0, prices={"entries": []}, db_path=cache_path)
    try:
        return run_grid(
            task=task,
            adapters=adapter if isinstance(adapter, list) else [adapter],
            configs=configs,
            split="test",
            dataset_revision=REV,
            run_id=run_id,
            runs_dir=tmp_path / "runs",
            cache=cache,
            budget=budget,
            render_fn=render_fn,
            require_clean=True,
            repo_dir=repo,
            dataset_sha256="f" * 64,
            config_set={"name": "fake", "path": "x", "sha256": "y"},
            command="pytest",
            notes="unit test",
            **kwargs,
        )
    finally:
        for obj in (cache, budget):
            close = getattr(obj, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass


# --------------------------------------------------------------------- unit tests
def test_decode_params_and_helpers():
    decode = DecodeParams(temperature=0.0, max_new_tokens=8, do_sample=False, truncation=False, stop=None)
    assert decode.to_dict() == {
        "temperature": 0.0,
        "max_new_tokens": 8,
        "do_sample": False,
        "truncation": False,
        "stop": None,
    }
    assert DecodeParams.from_dict(decode.to_dict()) == decode
    with pytest.raises(ValueError):
        DecodeParams.from_dict({"temperature": 0.0, "bogus": 1})

    row = make_prediction_row(
        run_id="r", example_id="e", slot="L1", model_id="m", model_revision="rev",
        config_id="c", prompt_hash="h", raw_output="hawkish", gold_label=1,
        predicted_label=1, parsed=True, cached=False, input_tokens=3,
        output_tokens=1, cost_usd=0.0, latency_ms=1,
    )
    assert list(row) == list(PREDICTION_FIELDS)
    assert row["correct"] is True and row["parsed"] is True

    row2 = make_prediction_row(
        run_id="r", example_id="e", slot="L1", model_id="m", model_revision="rev",
        config_id="c", prompt_hash="h", raw_output="?", gold_label=1,
        predicted_label=None, parsed=True, cached=False, input_tokens=3,
        output_tokens=1, cost_usd=0.0, latency_ms=1,
    )
    assert row2["parsed"] is False and row2["predicted_label"] is None and row2["correct"] is False

    row3 = make_prediction_row(
        run_id="r", example_id="e", slot="L1", model_id="m", model_revision="rev",
        config_id="c", prompt_hash="h", raw_output="dovish", gold_label=1,
        predicted_label=0, parsed=False, cached=False, input_tokens=3,
        output_tokens=1, cost_usd=0.0, latency_ms=1,
    )
    assert row3["predicted_label"] is None and row3["parsed"] is False and row3["correct"] is False

    assert apply_parser(None, "hawkish", {"hawkish": 1}) == (False, None)
    assert apply_parser(lambda raw, lt: {"parsed": True, "label": 1}, "x", {"a": 1}) == (True, 1)
    assert apply_parser(lambda raw, lt: (True, 0), "x", {"a": 1}) == (True, 0)
    assert apply_parser(lambda raw, lt: SimpleNamespace(parsed=True, label=2), "x", {"a": 1}) == (True, 2)
    assert apply_parser(lambda raw, lt: SimpleNamespace(parsed=False, label=1), "x", {"a": 1}) == (False, None)
    assert apply_parser(lambda raw, lt: None, "x", {"a": 1}) == (False, None)

    def boom(raw, lt):
        raise RuntimeError("parser exploded")

    assert apply_parser(boom, "x", {"a": 1}) == (False, None)


# --------------------------------------------------------------------- orchestrator
def test_orchestrator_cache_manifest_and_predictions(tmp_path):
    repo = init_repo(tmp_path / "repo")
    task = FakeTask()
    render_fn = make_render_fn()
    configs = make_configs()
    adapter = FakeLLMAdapter(parse_fn=task.parse_output)
    cache_path = tmp_path / "cache" / "responses.sqlite"

    result = run_once(
        tmp_path, repo, adapter=adapter, configs=configs, task=task,
        render_fn=render_fn, cache_path=cache_path,
    )

    assert isinstance(result, RunResult)
    assert result.run_id == RUN_ID
    assert Path(result.manifest_path) == tmp_path / "runs" / RUN_ID / "manifest.json"
    assert Path(result.predictions_path) == tmp_path / "runs" / RUN_ID / "predictions.jsonl"
    expected_counts = {
        "planned": 10, "attempted": 10, "cache_hits": 0, "new_calls": 10,
        "parsed": 10, "unparsed": 0, "correct": 4, "missing": 0,
    }
    assert result.counts == expected_counts
    assert result.spend_usd == {"estimate": 0.0, "actual": 0.0, "ledger_total": 0.0, "cap_usd": 0.0}
    assert task.loaded == [("test", REV)]
    assert adapter.prepared == 1 and adapter.closed == 1 and adapter.calls == 10

    rows = read_jsonl(result.predictions_path)
    assert len(rows) == 10
    for row in rows:
        assert list(row) == list(PREDICTION_FIELDS)
        assert "text" not in row and "sentence" not in row
        assert row["run_id"] == RUN_ID and row["slot"] == "L1"
        assert row["model_id"] == "fake/llm-a" and row["model_revision"] == "a" * 40
        assert row["cached"] is False and row["parsed"] is True
        assert row["predicted_label"] == 1
        assert row["correct"] is (row["gold_label"] == 1)
    # deterministic order: config 0 examples 0..4, then config 1 examples 0..4
    assert [r["example_id"] for r in rows[:5]] == [f"fomc-944601-test-{i:04d}" for i in range(5)]
    assert [r["config_id"] for r in rows[:5]] == ["cfg-fake-newline"] * 5
    assert [r["config_id"] for r in rows[5:]] == ["cfg-fake-pipe"] * 5
    first_text = "INSTR Synthetic sentence zero. || cfg=newline/hdn"
    assert rows[0]["prompt_hash"] == sha256_text(first_text)
    assert rows[0]["gold_label"] == 0 and rows[0]["predicted_label"] == 1
    assert rows[0]["correct"] is False and rows[0]["raw_output"] == "hawkish"
    assert rows[1]["gold_label"] == 1 and rows[1]["correct"] is True
    assert adapter.prompts[0] == first_text

    manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))
    assert set(manifest) == MANIFEST_KEYS
    assert manifest["schema_version"] == MANIFEST_SCHEMA == "1.0"
    assert manifest["run_id"] == RUN_ID and manifest["status"] == "complete"
    assert manifest["git_dirty"] is False
    assert isinstance(manifest["git_commit"], str) and len(manifest["git_commit"]) == 40
    assert manifest["dataset"] == {
        "repo": "gtfintechlab/fomc_communication",
        "revision": REV,
        "split": "test",
        "seed": 944601,
        "n": 5,
        "sha256": "f" * 64,
    }
    assert manifest["models"] == [
        {
            "slot": "L1",
            "model_id": "fake/llm-a",
            "model_revision": "a" * 40,
            "tokenizer_revision": "a" * 40,
            "quantisation": "bf16",
            "adapter_version": ADAPTER_VERSION,
        }
    ]
    assert manifest["task_version"] == "fomc-task-1.0"
    assert manifest["config_set"] == {
        "name": "fake",
        "path": "x",
        "sha256": "y",
        "n_configs": 2,
        "n_unique_prompts": 10,
    }
    assert manifest["decode"] == DecodeParams().to_dict()
    assert manifest["counts"] == expected_counts
    assert manifest["spend_usd"] == {"estimate": 0.0, "actual": 0.0, "ledger_total": 0.0, "cap_usd": 0.0}
    assert manifest["files"] == {
        "predictions": "predictions.jsonl",
        "predictions_sha256": sha256_file(result.predictions_path),
    }
    assert manifest["command"] == "pytest" and manifest["notes"] == "unit test"

    with sqlite3.connect(cache_path) as conn:
        n_rows, cost_sum = conn.execute("SELECT COUNT(*), SUM(cost_usd) FROM ledger").fetchone()
    assert n_rows == 10 and cost_sum == 0.0


def test_second_run_is_all_cache_hits(tmp_path):
    repo = init_repo(tmp_path / "repo")
    task = FakeTask()
    render_fn = make_render_fn()
    configs = make_configs()
    cache_path = tmp_path / "cache" / "responses.sqlite"

    first_adapter = FakeLLMAdapter(parse_fn=task.parse_output)
    first = run_once(
        tmp_path, repo, adapter=first_adapter, configs=configs, task=task,
        render_fn=render_fn, cache_path=cache_path,
    )
    first_rows = read_jsonl(first.predictions_path)

    second_adapter = FakeLLMAdapter(parse_fn=task.parse_output)
    second = run_once(
        tmp_path, repo, adapter=second_adapter, configs=configs, task=task,
        render_fn=render_fn, cache_path=cache_path,
    )
    assert second.counts == {
        "planned": 10, "attempted": 10, "cache_hits": 10, "new_calls": 0,
        "parsed": 10, "unparsed": 0, "correct": 4, "missing": 0,
    }
    assert second_adapter.calls == 0 and second_adapter.attempts == 0
    assert second_adapter.prepared == 1 and second_adapter.closed == 1

    second_rows = read_jsonl(second.predictions_path)
    assert all(row["cached"] is True for row in second_rows)
    fields = [f for f in PREDICTION_FIELDS if f not in {"cached", "latency_ms"}]
    assert [{k: r[k] for k in fields} for r in first_rows] == [
        {k: r[k] for k in fields} for r in second_rows
    ]
    manifest = json.loads(Path(second.manifest_path).read_text(encoding="utf-8"))
    assert manifest["status"] == "complete"
    assert manifest["counts"]["new_calls"] == 0 and manifest["counts"]["cache_hits"] == 10
    assert manifest["spend_usd"]["ledger_total"] == 0.0
    with sqlite3.connect(cache_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM ledger").fetchone()[0] == 10
        assert conn.execute("SELECT COUNT(*) FROM responses").fetchone()[0] == 10


def test_classifier_ignores_config_and_renderer(tmp_path):
    repo = init_repo(tmp_path / "repo")
    task = FakeTask()

    def forbidden_render(config, sentence):  # pragma: no cover - must not run
        raise AssertionError("render_fn must never be called for a classifier adapter")

    adapter = FakeClassifierAdapter()
    result = run_once(
        tmp_path, repo, adapter=adapter, configs=make_configs(), task=task,
        render_fn=forbidden_render,
    )
    assert result.counts == {
        "planned": 5, "attempted": 5, "cache_hits": 0, "new_calls": 5,
        "parsed": 5, "unparsed": 0, "correct": 1, "missing": 0,
    }
    assert adapter.prompts == [ex.text.strip() for ex in task._examples]
    rows = read_jsonl(result.predictions_path)
    assert len(rows) == 5
    for row, ex in zip(rows, task._examples):
        assert row["config_id"] == "anchor-bare"
        assert row["prompt_hash"] == sha256_text(ex.text.strip())
        assert row["slot"] == "A0" and row["predicted_label"] == 2
        assert row["raw_output"] == "neutral"
        assert row["correct"] is (ex.label == 2)
        assert row["input_tokens"] == 0 and row["output_tokens"] == 0 and row["cost_usd"] == 0.0
    manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))
    assert manifest["status"] == "complete"
    assert manifest["config_set"]["n_configs"] == 1
    assert manifest["config_set"]["n_unique_prompts"] == 5
    assert manifest["models"][0]["slot"] == "A0"
    assert manifest["models"][0]["quantisation"] == "fp32"
    assert manifest["models"][0]["model_revision"] == "c" * 40

    # Classifier with an empty config list works too.
    adapter2 = FakeClassifierAdapter()
    result2 = run_once(
        tmp_path, repo, adapter=adapter2, configs=[], task=task,
        render_fn=forbidden_render, run_id="20261217T000001Z_parta_A0_bare",
    )
    assert result2.counts["planned"] == 5 and result2.counts["new_calls"] == 0
    assert result2.counts["cache_hits"] == 5


def test_mixed_adapters_planned_count(tmp_path):
    repo = init_repo(tmp_path / "repo")
    task = FakeTask()
    llm = FakeLLMAdapter(parse_fn=task.parse_output)
    clf = FakeClassifierAdapter()
    result = run_once(
        tmp_path, repo, adapter=[llm, clf], configs=[make_configs()[0]], task=task,
        render_fn=make_render_fn(),
    )
    assert result.counts["planned"] == 10 and result.counts["missing"] == 0
    rows = read_jsonl(result.predictions_path)
    assert [r["slot"] for r in rows] == ["L1"] * 5 + ["A0"] * 5
    manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))
    assert [m["slot"] for m in manifest["models"]] == ["L1", "A0"]
    assert set(manifest["decode"]["by_slot"]) == {"L1", "A0"}


def test_run_grid_dataset_n_override_records_full_split_size(tmp_path):
    repo = init_repo(tmp_path / "repo")
    task = FakeTask()
    llm = FakeLLMAdapter(parse_fn=task.parse_output)
    examples = task.load_split("test", REV)[:2]
    result = run_once(
        tmp_path, repo, adapter=[llm], configs=[make_configs()[0]], task=task,
        render_fn=make_render_fn(), examples=examples, dataset_n=5,
    )
    manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))
    assert manifest["dataset"]["n"] == 5
    assert result.counts["planned"] == 2  # calls cover the selected examples only
    with pytest.raises(ValueError, match="dataset_n"):
        run_once(
            tmp_path, repo, adapter=[llm], configs=[make_configs()[0]], task=task,
            render_fn=make_render_fn(), examples=examples, dataset_n=1, run_id="run-too-small",
        )


def test_parse_failure_counted_incorrect(tmp_path):
    repo = init_repo(tmp_path / "repo")
    task = FakeTask()
    adapter = FakeLLMAdapter(parse_fn=task.parse_output, response_fn=lambda prompt: "no label here")
    result = run_once(
        tmp_path, repo, adapter=adapter, configs=make_configs()[:1], task=task,
        render_fn=make_render_fn(),
    )
    assert result.counts == {
        "planned": 5, "attempted": 5, "cache_hits": 0, "new_calls": 5,
        "parsed": 0, "unparsed": 5, "correct": 0, "missing": 0,
    }
    rows = read_jsonl(result.predictions_path)
    assert all(r["parsed"] is False and r["predicted_label"] is None and r["correct"] is False for r in rows)
    assert rows[0]["raw_output"] == "no label here"
    manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))
    assert manifest["status"] == "complete" and manifest["counts"]["unparsed"] == 5


def test_require_clean_rejects_dirty_worktree_before_any_call(tmp_path):
    dirty_repo = init_repo(tmp_path / "dirty_repo", dirty=True)
    task = FakeTask()
    adapter = FakeLLMAdapter(parse_fn=task.parse_output)
    cache_path = tmp_path / "cache" / "responses.sqlite"

    with pytest.raises(DirtyWorktreeError):
        run_once(
            tmp_path, dirty_repo, adapter=adapter, configs=make_configs(), task=task,
            render_fn=make_render_fn(), cache_path=cache_path,
        )
    assert adapter.attempts == 0 and adapter.calls == 0 and adapter.prepared == 0
    assert not (tmp_path / "runs" / RUN_ID).exists()
    with sqlite3.connect(cache_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM responses").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM ledger").fetchone()[0] == 0

    # A directory that is not a git repository is refused as well.
    not_a_repo = tmp_path / "not_a_repo"
    not_a_repo.mkdir()
    adapter2 = FakeLLMAdapter(parse_fn=task.parse_output)
    with pytest.raises(DirtyWorktreeError):
        run_once(
            tmp_path, not_a_repo, adapter=adapter2, configs=make_configs(), task=task,
            render_fn=make_render_fn(), cache_path=tmp_path / "cache2" / "responses.sqlite",
        )
    assert adapter2.attempts == 0


def test_budget_exceeded_aborts_before_adapter_and_writes_failed_manifest(tmp_path):
    repo = init_repo(tmp_path / "repo")
    task = FakeTask()
    cache_path = tmp_path / "cache" / "responses.sqlite"
    prices = {
        "entries": [
            {
                "slot": "A1",
                "provider": "openai",
                "model_id": "fake-paid-model",
                "input_per_mtok": 1.0,
                "output_per_mtok": 2.0,
                "verified": True,
            }
        ]
    }
    budget = Budget(cap_usd=0.0, prices=prices, db_path=cache_path)
    adapter = FakeLLMAdapter(slot="A1", parse_fn=task.parse_output)

    with pytest.raises(BudgetExceeded):
        run_once(
            tmp_path, repo, adapter=adapter, configs=make_configs(), task=task,
            render_fn=make_render_fn(), cache_path=cache_path, budget=budget,
        )
    assert adapter.attempts == 0 and adapter.calls == 0
    manifest = json.loads((tmp_path / "runs" / RUN_ID / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "failed"
    assert manifest["counts"]["planned"] == 10
    assert manifest["counts"]["missing"] == 10
    assert manifest["counts"]["new_calls"] == 0 and manifest["counts"]["cache_hits"] == 0
    assert "error: BudgetExceeded" in manifest["notes"]
    rows = read_jsonl(tmp_path / "runs" / RUN_ID / "predictions.jsonl")
    assert rows == []
    with sqlite3.connect(cache_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM ledger").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM responses").fetchone()[0] == 0


def test_transient_retry_only_for_retry_adapters(tmp_path, monkeypatch):
    repo = init_repo(tmp_path / "repo")
    task = FakeTask()
    monkeypatch.setattr("runners.orchestrator.time.sleep", lambda seconds: None)

    flaky = FakeLLMAdapter(parse_fn=task.parse_output, retry_transient=True, fail_first_n=2)
    result = run_once(
        tmp_path, repo, adapter=flaky, configs=make_configs()[:1], task=task,
        render_fn=make_render_fn(), cache_path=tmp_path / "cache_ok" / "responses.sqlite",
    )
    assert result.counts["planned"] == 5 and result.counts["missing"] == 0
    assert flaky.attempts == 7 and flaky.calls == 5

    brittle = FakeLLMAdapter(parse_fn=task.parse_output, retry_transient=False, fail_first_n=1)
    with pytest.raises(RuntimeError):
        run_once(
            tmp_path, repo, adapter=brittle, configs=make_configs()[:1], task=task,
            render_fn=make_render_fn(), cache_path=tmp_path / "cache_fail" / "responses.sqlite",
            run_id="20261217T000002Z_parta_L1_ofat",
        )
    assert brittle.attempts == 1
    manifest = json.loads(
        (tmp_path / "runs" / "20261217T000002Z_parta_L1_ofat" / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["status"] == "failed" and manifest["counts"]["missing"] == 5
    assert "RuntimeError: transient synthetic failure" in manifest["notes"]


# --------------------------------------------------------------------- registry
@pytest.fixture(scope="module")
def models_cfg():
    return load_models(ROOT / "configs" / "models.yaml")


@pytest.fixture(scope="module")
def prices_cfg():
    return load_prices(ROOT / "configs" / "prices.yaml")


def _slot_entry(models: dict, slot: str) -> dict:
    return next(m for m in models["models"] if m["slot"] == slot)


def test_registry_selection_rules(models_cfg):
    entry = select_slot(models_cfg, "L1")
    assert entry["model_id"] == "Qwen/Qwen2.5-7B-Instruct"
    assert select_slot(models_cfg, "L2")["model_id"] == "mistralai/Mistral-7B-Instruct-v0.3"

    # L3 approval was verified 2026-12-17 at the pinned revision.
    assert select_slot(models_cfg, "L3")["model_id"] == "meta-llama/Llama-3.1-8B-Instruct"
    pending = copy.deepcopy(models_cfg)
    _slot_entry(pending, "L3")["access_approved"] = False
    with pytest.raises(RegistryError):  # gated slot needs access_approved: true
        select_slot(pending, "L3")
    with pytest.raises(RegistryError):  # A0 gated manual, access still awaiting review
        select_slot(models_cfg, "A0")
    for slot in ("A1", "A2"):  # disabled in the zero-budget release
        with pytest.raises(RegistryError):
            select_slot(models_cfg, slot)
    with pytest.raises(RegistryError):
        select_slot(models_cfg, "NOPE")

    approved = copy.deepcopy(models_cfg)
    _slot_entry(approved, "A0")["access_approved"] = True
    assert select_slot(approved, "A0")["model_id"] == "gtfintechlab/FOMC-RoBERTa"

    bad = copy.deepcopy(models_cfg)
    l1 = _slot_entry(bad, "L1")
    original = dict(l1)
    l1["model_id"] = None
    with pytest.raises(RegistryError):
        select_slot(bad, "L1")
    l1.clear()
    l1.update(original)
    l1["revision"] = "PIN-DAY0"
    with pytest.raises(RegistryError):
        select_slot(bad, "L1")
    l1["revision"] = original["revision"]
    l1["tokenizer_revision"] = None
    with pytest.raises(RegistryError):
        select_slot(bad, "L1")
    l1["tokenizer_revision"] = original["tokenizer_revision"]
    l1["revision"] = "   "
    with pytest.raises(RegistryError):
        select_slot(bad, "L1")


def test_registry_build_adapter_is_lazy_and_price_guarded(models_cfg, prices_cfg):
    before = {m for m in ("torch", "vllm", "transformers", "openai", "anthropic") if m in sys.modules}

    llm = build_adapter(select_slot(models_cfg, "L1"))
    assert llm.kind == "llm" and llm.slot == "L1" and llm.model_id == "Qwen/Qwen2.5-7B-Instruct"
    assert type(llm).__name__ == "LocalVllmAdapter"

    approved = copy.deepcopy(models_cfg)
    _slot_entry(approved, "A0")["access_approved"] = True
    clf = build_adapter(select_slot(approved, "A0"))
    assert clf.kind == "classifier" and clf.slot == "A0"
    assert type(clf).__name__ == "HfClassifierAdapter"

    # A1/A2 are disabled; even if enabled, unverified prices are refused before any call.
    enabled_api = copy.deepcopy(models_cfg)
    for slot, provider in (("A1", "openai"), ("A2", "anthropic")):
        entry = _slot_entry(enabled_api, slot)
        entry.update(
            {
                "enabled": True,
                "model_id": f"{provider}-fake-model",
                "revision": "rev-1",
                "tokenizer_revision": "rev-1",
            }
        )
    for slot in ("A1", "A2"):
        with pytest.raises(ValueError):
            build_adapter(select_slot(enabled_api, slot), prices=prices_cfg)
    with pytest.raises(ValueError):
        build_adapter(select_slot(enabled_api, "A1"), prices=None)

    good_prices = {
        "entries": [
            {
                "slot": "A1",
                "provider": "openai",
                "model_id": "openai-fake-model",
                "verified": True,
                "input_per_mtok": 0.2,
                "output_per_mtok": 0.8,
            },
            {
                "slot": "A2",
                "provider": "anthropic",
                "model_id": "anthropic-fake-model",
                "verified": True,
                "input_per_mtok": 0.25,
                "output_per_mtok": 1.0,
            },
        ]
    }
    openai_adapter = build_adapter(select_slot(enabled_api, "A1"), prices=good_prices)
    anthropic_adapter = build_adapter(select_slot(enabled_api, "A2"), prices=good_prices)
    assert openai_adapter.kind == "llm" and type(openai_adapter).__name__ == "OpenAiAdapter"
    assert anthropic_adapter.kind == "llm" and type(anthropic_adapter).__name__ == "AnthropicAdapter"

    after = {m for m in ("torch", "vllm", "transformers", "openai", "anthropic") if m in sys.modules}
    assert after == before


def test_importing_runners_does_not_import_heavy_libraries():
    code = (
        "import sys\n"
        "import runners, runners.registry, runners.orchestrator\n"
        "bad = [m for m in ('torch', 'vllm', 'transformers', 'openai', 'anthropic') if m in sys.modules]\n"
        "assert not bad, bad\n"
        "print('lazy-ok')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stderr
    assert "lazy-ok" in proc.stdout


def test_run_part_a_cli_help():
    script = ROOT / "scripts" / "run_part_a.py"
    assert script.is_file()
    proc = subprocess.run(
        [sys.executable, str(script), "--help"], cwd=str(ROOT), capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stderr
    assert "--slot" in proc.stdout and "--grid" in proc.stdout and "--require-clean" in proc.stdout


# ------------------------------------- real adapters with fake heavy libraries


class _EncTensor:
    def to(self, device):
        return self


def _fake_vllm_module(calls):
    import types

    mod = types.ModuleType("vllm")

    class SamplingParams:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class Completion:
        text = "hawkish"
        token_ids = [11, 12]
        finish_reason = "stop"

    class Output:
        outputs = [Completion()]
        prompt_token_ids = [1, 2, 3, 4, 5]

    class FakeTokenizer:
        def encode(self, text, add_special_tokens=True):
            return text.split()

    class LLM:
        def __init__(self, **kwargs):
            calls["init"] = kwargs

            def _shutdown():
                calls["engine_shutdown"] = True

            self.llm_engine = types.SimpleNamespace(
                engine_core=types.SimpleNamespace(shutdown=_shutdown)
            )

        def get_tokenizer(self):
            return FakeTokenizer()

        def generate(self, prompts, sampling, use_tqdm=False):
            calls["generate"] = {
                "prompts": list(prompts),
                "sampling": sampling.kwargs,
                "use_tqdm": use_tqdm,
            }
            return [Output()]

    mod.LLM = LLM
    mod.SamplingParams = SamplingParams
    dist = types.ModuleType("vllm.distributed")

    def _cleanup():
        calls["dist_cleanup"] = calls.get("dist_cleanup", 0) + 1

    dist.cleanup_dist_env_and_memory = _cleanup
    dist.destroy_model_parallel = lambda: calls.__setitem__("destroy_mp", True)
    dist.destroy_distributed_environment = lambda: calls.__setitem__("destroy_env", True)
    mod.distributed = dist
    return mod


def test_local_vllm_adapter_with_fake_vllm(monkeypatch):
    from runners.local_vllm import LocalVllmAdapter
    from tasks.fomc import FomcTask

    calls = {}
    fake_vllm = _fake_vllm_module(calls)
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm.distributed", fake_vllm.distributed)
    task = FomcTask()
    adapter = LocalVllmAdapter(
        slot="L1",
        model_id="Qwen/Qwen2.5-7B-Instruct",
        model_revision="a" * 40,
        parse_fn=task.parse_output,
        dtype="float16",
        tensor_parallel_size=2,
        gpu_memory_utilization=0.85,
        max_model_len=64,
    )
    adapter.prepare()
    assert calls["init"]["dtype"] == "float16"
    assert calls["init"]["tensor_parallel_size"] == 2
    assert calls["init"]["gpu_memory_utilization"] == 0.85
    assert calls["init"]["max_model_len"] == 64
    assert calls["init"]["revision"] == "a" * 40

    tokens = {"hawkish": 1, "dovish": 0, "neutral": 2}
    out = adapter.infer("Classify this.", label_tokens=tokens, decode=DecodeParams())
    assert out.raw_text == "hawkish"
    assert out.parsed is True and out.parsed_label == 1
    assert out.input_tokens == 5 and out.output_tokens == 2
    assert out.cost_usd == 0.0
    assert out.meta["backend"] == "vllm"
    assert calls["generate"]["sampling"]["temperature"] == 0.0
    assert calls["generate"]["sampling"]["max_tokens"] == 8
    assert calls["generate"]["use_tqdm"] is False

    # Truncation is disabled: an over-long prompt fails loudly instead of being cut.
    with pytest.raises(ValueError, match="truncation is disabled"):
        adapter.infer(" ".join(["word"] * 70), label_tokens=tokens, decode=DecodeParams())
    adapter.close()
    assert adapter._prepared is False
    # Sequential multi-slot runs must stop the engine and clear vLLM's
    # process-global distributed state before the next model loads.
    assert calls.get("engine_shutdown") is True
    assert calls.get("dist_cleanup") == 1
    assert "destroy_mp" not in calls and "destroy_env" not in calls


def test_local_vllm_close_is_gated_falls_back_and_logs_failures(monkeypatch, capsys):
    import types

    from runners.local_vllm import LocalVllmAdapter

    dist = types.ModuleType("vllm.distributed")
    calls = {"cleanup": 0, "destroy_mp": 0}

    def _cleanup():
        calls["cleanup"] += 1

    dist.cleanup_dist_env_and_memory = _cleanup
    vllm = types.ModuleType("vllm")
    vllm.distributed = dist
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.distributed", dist)

    adapter = LocalVllmAdapter(slot="L1", model_id="m", model_revision="a" * 40)
    adapter.close()  # never prepared: no global cleanup
    assert calls["cleanup"] == 0

    # Fallback hooks when cleanup_dist_env_and_memory is absent; failures are warnings.
    dist2 = types.ModuleType("vllm.distributed")

    def _boom(label):
        def _fn():
            raise RuntimeError(f"{label} boom")

        return _fn

    def _destroy_mp():
        calls["destroy_mp"] += 1

    dist2.destroy_model_parallel = _destroy_mp
    dist2.destroy_distributed_environment = _boom("env")
    monkeypatch.setitem(sys.modules, "vllm.distributed", dist2)
    vllm.distributed = dist2

    engine_core = types.SimpleNamespace(shutdown=_boom("shutdown"))
    adapter._llm = types.SimpleNamespace(
        llm_engine=types.SimpleNamespace(engine_core=engine_core)
    )
    adapter.close()
    adapter.close()  # double close: no extra cleanup
    err = capsys.readouterr().err
    assert calls["destroy_mp"] == 1
    assert "engine shutdown failed" in err
    assert "distributed environment cleanup failed" in err


def test_registry_threads_vllm_free_tier_options(models_cfg):
    entry = select_slot(models_cfg, "L1")
    adapter = build_adapter(
        entry,
        dtype="float16",
        tensor_parallel_size=2,
        gpu_memory_utilization=0.85,
        max_model_len=1024,
    )
    assert type(adapter).__name__ == "LocalVllmAdapter"
    assert adapter.dtype == "float16"
    assert adapter.tensor_parallel_size == 2
    assert adapter.gpu_memory_utilization == 0.85
    assert adapter.max_model_len == 1024


def _fake_torch_transformers(ptrs):
    import contextlib
    import math
    import types

    torch_mod = types.ModuleType("torch")

    @contextlib.contextmanager
    def no_grad():
        yield

    class _SoftmaxResult:
        def __init__(self, values):
            self._values = values

        def tolist(self):
            return list(self._values)

    def softmax(logits, dim=-1):
        top = max(logits)
        exps = [math.exp(x - top) for x in logits]
        total = sum(exps)
        return _SoftmaxResult([e / total for e in exps])

    torch_mod.no_grad = no_grad
    torch_mod.softmax = softmax
    tf = types.ModuleType("transformers")

    class _Tok:
        def __call__(self, text, return_tensors="pt", truncation=False, add_special_tokens=True):
            ptrs["last_text"] = text
            return {"input_ids": _EncTensor(), "attention_mask": _EncTensor()}

    class _Cfg:
        id2label = {0: "Dovish", 1: "Hawkish", 2: "Neutral"}
        num_labels = 3

    class _Output:
        def __init__(self, logits):
            self.logits = logits

    class _Model:
        device = "cpu"
        config = _Cfg()

        def eval(self):
            return self

        def __call__(self, **enc):
            ptrs["enc_keys"] = sorted(enc)
            return _Output([[0.1, 2.5, 0.4]])

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(model_id, revision=None):
            ptrs["tokenizer"] = (model_id, revision)
            return _Tok()

    class AutoModelForSequenceClassification:
        @staticmethod
        def from_pretrained(model_id, revision=None, trust_remote_code=False):
            ptrs["model"] = (model_id, revision, trust_remote_code)
            return _Model()

    tf.AutoTokenizer = AutoTokenizer
    tf.AutoModelForSequenceClassification = AutoModelForSequenceClassification
    return torch_mod, tf


def test_hf_classifier_adapter_with_fake_transformers(monkeypatch):
    from runners.hf_classifier import HfClassifierAdapter

    ptrs = {}
    torch_mod, tf = _fake_torch_transformers(ptrs)
    monkeypatch.setitem(sys.modules, "torch", torch_mod)
    monkeypatch.setitem(sys.modules, "transformers", tf)
    adapter = HfClassifierAdapter(
        slot="A0",
        model_id="gtfintechlab/FOMC-RoBERTa",
        model_revision="b" * 40,
        tokenizer_revision="b" * 40,
    )
    bare = "Inflation has remained elevated in recent months."
    out = adapter.infer(bare, label_tokens=None, decode=None)
    assert out.parsed is True and out.parsed_label == 1
    assert out.raw_text == "hawkish"
    assert out.cost_usd == 0.0 and out.input_tokens == 0 and out.output_tokens == 0
    assert abs(sum(out.meta["probs"]) - 1.0) < 1e-9
    assert ptrs["last_text"] == bare
    assert ptrs["model"] == ("gtfintechlab/FOMC-RoBERTa", "b" * 40, False)
    assert ptrs["tokenizer"] == ("gtfintechlab/FOMC-RoBERTa", "b" * 40)
    adapter.close()

    # Unknown label names fall back to positional ids (still mapped to our label ids).
    class _CfgUnknown:
        id2label = {0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"}
        num_labels = 3

    class _ModelUnknown:
        device = "cpu"
        config = _CfgUnknown()

        def eval(self):
            return self

        def __call__(self, **enc):
            class _Out:
                logits = [[0.1, 2.5, 0.4]]

            return _Out()

    torch2, tf2 = _fake_torch_transformers({})
    tf2.AutoModelForSequenceClassification = type(
        "AMSC", (), {"from_pretrained": staticmethod(lambda *a, **k: _ModelUnknown())}
    )
    monkeypatch.setitem(sys.modules, "torch", torch2)
    monkeypatch.setitem(sys.modules, "transformers", tf2)
    adapter2 = HfClassifierAdapter(
        slot="A0",
        model_id="gtfintechlab/FOMC-RoBERTa",
        model_revision="b" * 40,
        tokenizer_revision="b" * 40,
    )
    out2 = adapter2.infer(bare, label_tokens=None, decode=None)
    assert out2.parsed is True and out2.parsed_label == 1 and out2.raw_text == "hawkish"
    adapter2.close()


def test_run_part_a_cli_exposes_free_tier_gpu_flags():
    script = ROOT / "scripts" / "run_part_a.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--help"], cwd=str(ROOT), capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stderr
    for flag in ("--dtype", "--tensor-parallel-size", "--gpu-memory-utilization", "--max-model-len"):
        assert flag in proc.stdout
