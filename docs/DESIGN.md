# finprompt — Design & Interface Contract (W0)

*Version 1.1 · 2026-12-17 · Lead-owned contract. This file is the source of truth for implementation. v1.1 records the Day 0 decisions: gate signed, remote set, zero-budget scope.*

This file is self-contained and normative for the repository; the chat planning artifacts (01–21) are background only. Sections 2, 4, 5, 6 and 7 are binding on W1 code.

## 0. Status and gate

- **Prior-art gate (research): PASS_BOTH** (verified 2026-12-17; full report in planning artifact 02). Neither `gtfintechlab/fomc-hawkish-dovish/llm_prompt_test_labels/` (8 dataset variants × 3 seeds under one fixed prompt) nor Shah & Chava, *Zero is Not Hero Yet* (one hand-written prompt per task, zero-shot) varies prompt format on FOMC. Build **Part A + Part B**.
- **Human gate sign-off: `Signed: Tanay (user), 2026-12-17, verdict PASS_BOTH`.**
- Final `docs/PRIOR-ART.md` is written in W4 by `docs-priorart` from the gate report and one fresh search.
- **Day 0 decisions (2026-12-17):**
  - **GitHub remote:** `https://github.com/Tanay-bot/FinPrompt.git` (public, default branch `main`). Repo stays public at launch; LICENSE/CITATION holder is **finprompt contributors**; git author is `Tanay-bot <Tanay-bot@users.noreply.github.com>`.
  - **HF access:** the user requested `gtfintechlab/FOMC-RoBERTa` (gated manual, ~14-day review) and `meta-llama/Llama-3.1-8B-Instruct` (gated) on 2026-12-17. On 2026-12-17 `HF_TOKEN` (read) was checked: `meta-llama/Llama-3.1-8B-Instruct` is **approved** (HTTP 200 at pinned revision `0e9e39f2…`, L3 `access_approved: true`); `gtfintechlab/FOMC-RoBERTa` is **still awaiting review** (HTTP 403 `GatedRepo`, A0 `access_approved: false`). **Re-checked 2026-12-18 with the same token:** L3 still returns HTTP 200; A0 still returns HTTP 403 (`x-error-message`: request is awaiting a review from the repo authors), pinned revision unchanged (`1c0e40cc…`); A0 `access_approved: false` stays.
  - **Zero-budget release.** The user has no budget for API calls or GPU rental. The API arm (A1, A2; 28 configs) is **not run** and is excluded from all results. The API hard cap is **$0.00**. Local models run on free-tier GPUs only (Kaggle Notebooks free GPU, 2× T4, primary; Google Colab free, backup); no paid rental. Part A uses 3 local models on 56 configs + the anchor; Part B uses 4 classifiers (L1, L2, L3, A0).
  - `GITHUB_TOKEN` and `HF_TOKEN` were saved in project secrets on 2026-12-17. W0 and W1 commits (`32b0429`, `c3e03f1`, `accfe6c`) are pushed to `origin/main`.
- **Pre-run protocol amendments (2026-12-18, before any model inference):**
  - **Part B candidate pool is all years** (all document types), τ = 0.90 (`configs/parser.yaml` `candidate_pool: all`); same-year is a diagnostic only (`same_year_diagnostic` in `runs/partb/summary.json`). Reason: on the full parsed corpus (1,327/1,327 docs, 0 failures, 273,344 units) the dataset `year` column does not match source-document years; only 34 of 476 aligned pairs share the year. Same-year alignment recovers 40/496 (8.1%) vs all-years 476/496 (96.0%), with 444 exact normalized matches and CER mean 0.0027. Rows aligned on a different document year carry `year_fallback: true`.
  - **Part B extracted-run manifests record the full split size** (`dataset.n = 496`) through `run_grid(..., dataset_n=496)` even though inference runs on the aligned rows only; planned call counts stay per aligned example.
- HF commit revisions for L1–L3 (fetched from the HF API on 2026-12-17) and the anchor are pinned in `configs/models.yaml` and are verified again at download. A1/A2 are disabled with `model_id: null` and cannot be selected.

## 1. What we build

A measurement harness with two parts sharing one task interface, one scorer, one cache and one run-manifest format:

- **Part A — prompt-format robustness.** 8 meaning-preserving perturbations; 16 OFAT configs + 40 seeded random configs = 56 configs for 3 local open-weights models; `FOMC-RoBERTa` anchor on bare sentences in the same harness. The 28-config API arm (A1, A2) is not run in this zero-budget release. Headline: accuracy spread (best − worst config) per model.
- **Part B — error attribution.** Fetch 1,327 Federal Reserve documents, parse them with our own parser, align to the clean dataset sentences (all years, fuzzy ≥ 0.90; same-year is a diagnostic; see §0), score clean vs extracted with the same classifiers (L1, L2, L3, A0), and decompose end-to-end error: `E2E − E_clean = (M_right + net_flips)/N`, where `M_right` counts missing (unaligned) examples that were clean-right and `net_flips` counts aligned flips only. `M/N + net_flips/N` is the special case where every missing example was clean-right (`M_right = M`).

Per-model only — never pool models for the headline. Unparsed outputs count as incorrect. Every table reports n = 496.

## 2. Frozen constants

| Item | Value |
|---|---|
| Task | FOMC 3-way sentence stance; labels `0 = dovish, 1 = hawkish, 2 = neutral` |
| Dataset | HF `gtfintechlab/fomc_communication`, revision `6b0283f55f0005a6d38d49f271d795c21fccc1a3`, license CC-BY-NC-4.0 |
| Primary split | Seed **944601**, variant **split-combine**, test **n = 496** (Dovish 135, Hawkish 114, Neutral 247); train n = 1,984 (515 / 492 / 977) |
| Stable IDs | `fomc-944601-test-0000` … `-0495`, `fomc-944601-train-0000` … `-1983`: 0-based data-row position in the published split file; unique per row, not per text |
| Base config | all first levels → `separator=newline, order=inst_first, verbalizer=hdn, casing=lower, whitespace=single, delimiter=bare, enumeration=inline, shots=k0`; ID **`cfg-cef9e7ea`** (top-level `base_config_id`; `base_config` holds exactly the 8 config keys) |
| Pinned model revisions | L1 `a09a3545…`, L2 `c170c708…`, L3 `0e9e39f2…`, A0 `1c0e40cc…` (full SHAs in `configs/models.yaml`; verified at download) |
| Factor levels | separator `newline·pipe·colon`; order `inst_first·text_first`; verbalizer `hdn·ten·abc`; casing `lower·title·upper`; whitespace `single·double·trailing`; delimiter `bare·quoted·tagged`; enumeration `inline·bulleted·numbered`; shots `k0·k4_A·k4_B` |
| Grid | raw 4,374 → 3,792 unique prompt classes → 16 OFAT + 40 random = 56 local; API = 16 OFAT + first 12 random = **28** (defined, not run in this release) |
| Seeds | grid **20261217**, bootstrap **20261218**, audit **20261219**; bootstrap resamples 10,000 |
| Demo IDs (train, 0-based) | N1 `fomc-944601-train-1639` (neutral), H1 `fomc-944601-train-1497` (hawkish), D1 `fomc-944601-train-0469` (dovish), N2 `fomc-944601-train-0557` (neutral); order A = `[N1,H1,D1,N2]`, order B = reversed |
| Part B corpus | 1,327 Fed docs: 230 minutes, 63 press conferences, 1,034 speeches; parser version `fedparse-1.0`; primary τ = **0.90**, sweep `[0.80, 0.90, 0.95]`; audit 50 aligned pairs; anchor `gtfintechlab/FOMC-RoBERTa` revision `1c0e40cc6f364fe60f92482ffa496f65647f4a34` (CC-BY-NC-4.0, gated manual) |
| Budget & compute | API hard cap **$0.00** (zero-budget release: API arm not run); planned new calls **85,808** = local 84,816 (Part A 83,328 + Part B 1,488) + anchor 992; free-tier GPU only (Kaggle 2× T4 primary, Colab backup); planning estimate ≈ 6 GPU-hours at 350 calls/min, re-measured in the pilot |
| Versions | `TASK_VERSION=fomc-task-1.0`, `ADAPTER_VERSION=1.0`, `PARSER_VER=fedparse-1.0`, manifest schema `1.0`, metrics schema `1.0` |
| Runtime | Python **3.12** (workspace); `requires-python >= 3.11`; CI on Python 3.12 |

## 3. Repository layout

```text
finprompt/
├── LICENSE  README.md  CITATION.cff  pyproject.toml  .gitignore
├── .github/workflows/ci.yml
├── docs/        DESIGN.md  PRIOR-ART.md  LIMITATIONS.md  RUNBOOK.md
├── configs/     base.yaml  models.yaml  prices.yaml  grid_ofat.json  grid_random40.json
│                demos_fomc.json  parser.yaml
├── perturb/     __init__.py config.py factors.py render.py demos.py validate.py sampling.py
├── tasks/       __init__.py base.py fomc.py
├── runners/     __init__.py base.py cache.py budget.py local_vllm.py hf_classifier.py
│                api_openai.py api_anthropic.py orchestrator.py registry.py
├── attribute/   __init__.py fetch_sources.py parse_fed.py align.py evaluate_pair.py
├── report/      __init__.py metrics.py stats.py tables.py figures.py build.py
├── scripts/     download_data.py make_grids.py run_part_a.py run_part_b.py
│                build_corpus.py build_report.py verify_release.py
├── tests/       conftest.py + test_tasks.py test_perturb.py test_grids.py test_adapters.py
│                test_cache_budget.py test_metrics_stats.py test_parse_fed.py test_align.py
│                test_decomposition.py test_release.py + tests/fixtures/
├── report/      REPORT.md  metrics.json  tables/*.csv  figures/*.svg  run_manifests/*.json
└── (ignored)    data/  cache/  runs/
```

Ignore rules live in `.gitignore` (`data/`, `cache/`, `runs/`, SQLite files, `.env*`, caches). One writer per path; file owners are in planning sheet 18.

## 4. Data and record schemas

### 4.1 Example (in memory only)

`Example = {example_id: str, index: int, text: str, label: int (0/1/2), label_name: str, year: int|null, split: str ("train"|"test"), meta: {orig_index: int}}`. `text` is never written to tracked files or prediction records.

### 4.2 PerturbationConfig and config_id

8-key dict in fixed order: `separator, order, verbalizer, casing, whitespace, delimiter, enumeration, shots`.

```python
canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
config_id = "cfg-" + hashlib.sha256(canonical.encode()).hexdigest()[:8]
```

Every config object has exactly these 8 keys. `configs/base.yaml` holds the base config in `base_config` (8 keys) and its ID in top-level `base_config_id` (`cfg-cef9e7ea`). OFAT config IDs are frozen (planning sheet 16 and W1 `configs/grid_ofat.json`); examples: `separator=pipe → cfg-f003f2da`, `order=text_first → cfg-4ec1d501`, `verbalizer=abc → cfg-63cd8b70`, `shots=k4_A → cfg-560f8c9e`.

### 4.3 Prompt rendering contract (summary; full spec in planning artifact 08)

- Constants: `INSTR = "Classify the monetary policy stance expressed in the following FOMC sentence."`; `CUE = "Answer with exactly one label."`; option order always **hawkish, dovish, neutral**.
- Option table (token / verbalizers `hdn`, `ten`, `abc`):
  - hawkish (1) — "a tightening stance on monetary policy" — `hawkish` / `tightening` / `A`
  - dovish (0) — "an easing stance on monetary policy" — `dovish` / `easing` / `B`
  - neutral (2) — "neither a tightening nor an easing stance" — `neutral` / `neutral` / `C`
- Casing (`lower`/`title`/`upper`) applies to verbalizer tokens only, in options and demo labels. `abc` title and upper both give `A/B/C`. Glosses and fixed text are never cased.
- Options items are `f"{TOKEN}: {gloss}"`: `inline` joins with `"; "`; `bulleted` prefixes `"- "` on its own line; `numbered` prefixes `"1. "`, `"2. "`, `"3. "` on their own lines.
- Delimiter wraps every sentence (input and demos): `bare` = `s`; `quoted` = `"s"`; `tagged` = `<sentence>s</sentence>`.
- Input field: `f"Sentence: {delim(sentence)}"`. Demo field: `f"Sentence: {delim(demo)}\nLabel: {TOKEN[demo_label]}"` (internal newline always `\n`).
- `shots`: `k0` none; `k4_A` = `[N1,H1,D1,N2]`; `k4_B` = `[N2,D1,H1,N1]`.
- Order: `inst_first` = `[INSTR, options, demo fields…, input, CUE]`; `text_first` = `[input, INSTR, options, demo fields…, CUE]`.
- Separator joins top-level fields: `newline` `"\n"`, `pipe` `" | "`, `colon` `": "`.
- Whitespace, applied last to the joined prompt: `single` unchanged; `double` replaces every `"\n"` with `"\n\n"`; `trailing` adds one space to every line, including the final line.
- Base prompt (synthetic sentence `Inflation has remained elevated in recent months.`):

```text
Classify the monetary policy stance expressed in the following FOMC sentence.
hawkish: a tightening stance on monetary policy; dovish: an easing stance on monetary policy; neutral: neither a tightening nor an easing stance
Sentence: Inflation has remained elevated in recent months.
Answer with exactly one label.
```

- Demos: train rows eligible when text ends with `.`, has none of `" “ ” ;` or newlines, does not start with a digit, has 8–25 words, and its whitespace-normalized form does not occur in the test split; ranked per label by `sha256("finprompt-demo-v1|" + stripped_sentence)` ascending; N1 = neutral[0], H1 = hawkish[0], D1 = dovish[0], N2 = neutral[1]. `configs/demos_fomc.json` stores tags, example IDs, labels and full sha256 hashes only — **never text** (exact JSON shape in §6).
- Grids: `configs/grid_ofat.json` (16) and `configs/grid_random40.json` (40; `sample_index` 0-based; `api_reduced: true` for 0–11). Only the renderer builds prompts; the anchor adapter never calls it.
- Output parsing: `label_tokens` maps lowercased displayed tokens to label ids (`hdn`: hawkish 1, dovish 0, neutral 2; `ten`: tightening 1, easing 0, neutral 2; `abc`: a 1, b 0, c 2). Parser takes the **first** case-insensitive, word-boundary match; ignores punctuation and trailing explanation; no match → `parsed=false`, incorrect.

### 4.4 RawOutput and PredictionRecord

Adapter return: `RawOutput(raw_text, parsed_label, parsed, input_tokens, output_tokens, cost_usd, latency_ms, meta)`.

Each `runs/<run_id>/predictions.jsonl` line:

`run_id, example_id, slot, model_id, model_revision, config_id, prompt_hash, raw_output, gold_label, predicted_label (int|null), parsed (bool), correct (bool), cached (bool), input_tokens, output_tokens, cost_usd, latency_ms`.

No sentence text in prediction records. Anchor records: 496 rows with `config_id="anchor-bare"`, `prompt_hash=sha256(bare sentence)`; the analysis expands them to every config and asserts invariance.

### 4.5 Run manifest (`manifest.json`, schema 1.0)

Required keys: `schema_version, run_id, status ("complete"|"failed"), git_commit, git_dirty (false for final runs), started_utc, finished_utc, command, python, package_versions, dataset {repo, revision, split, seed, n, sha256}, models [{slot, model_id, model_revision, tokenizer_revision, quantisation, adapter_version}], task_version, config_set {name, path, sha256, n_configs, n_unique_prompts}, decode, counts {planned, attempted, cache_hits, new_calls, parsed, unparsed, correct, missing}, spend_usd {estimate, actual, ledger_total, cap_usd}, files {predictions, predictions_sha256}, notes`.

### 4.6 Cache and ledger (SQLite `cache/responses.sqlite`, WAL)

- **Cache key** = sha256 of canonical JSON of exactly 9 fields: `model_id, model_revision, adapter_version, task_version, config_id, prompt_hash, decode_params, dataset_revision, example_id`.
- `responses(key TEXT PRIMARY KEY, model_id, model_revision, adapter_version, task_version, config_id, prompt_hash, decode_params_json, dataset_revision, example_id, raw_output, parsed_label, parsed, input_tokens, output_tokens, cost_usd, created_utc)`.
- `ledger(seq INTEGER PRIMARY KEY AUTOINCREMENT, ts_utc, run_id, slot, model_id, request_id, input_tokens, output_tokens, cost_usd, kind)`.
- **Budget:** `preflight(estimate_usd)` raises `BudgetExceeded` when `ledger_total + estimate > cap_usd` ($0.00 in this release: local and anchor calls have zero-cost estimates and pass; any positive estimate raises before the first call); cache hits never charge the ledger; no bypass flag exists; prices only from `configs/prices.yaml`; any missing price or `verified:false` on a paid run raises before the first call. A1/A2 are disabled in `configs/models.yaml` and no API keys are held.

### 4.7 Part B records

- `RawDoc {doc_id, doc_type, doc_year, url, fetched_utc, sha256, path, status}`; `doc_id` = `mm-###` / `pc-##` / `sp-####` from master-file order.
- `Unit {unit_id, doc_id, doc_type, doc_year, url, unit_kind ("sentence"|"clause"), char_start, char_end, text}`.
- `AlignmentRow {example_id, year, status ("aligned"|"missing"), reason, doc_id, unit_id, unit_kind, similarity, aligned, tau, ambiguous_candidates, cer, edits_ins, edits_del, edits_sub, clean_norm_len, ext_norm_len}` (+ optional `year_fallback` flag when the matched document year differs from the dataset year).
- `Decomposition {n, missing, missing_clean_right, missing_clean_wrong, e_clean, e2e, delta, flips_right_to_wrong, flips_wrong_to_right, net_flips, identity_ok, recovery}`; flip counts cover aligned examples only; `identity_ok` asserts the exact identity `e2e - e_clean == (missing_clean_right + net_flips) / n` within 1e-12. The shortened form `(missing + net_flips) / n` holds only when `missing_clean_wrong == 0`.

## 5. Interfaces

```python
# tasks/base.py
class Task(Protocol):
    name: str; version: str; labels: tuple[str, ...]
    def load_split(self, split: str, revision: str) -> list[Example]: ...
    def classifier_input(self, example: Example) -> str: ...          # bare sentence
    def parse_output(self, raw_text: str, label_tokens: dict[str, int]) -> ParseResult: ...

# perturb/render.py
load_config(d: dict) -> PerturbationConfig
render(config, sentence: str, demos: Sequence[tuple[int, str]] | None = None) -> RenderedPrompt  # demos: (label_id, sentence_text) pairs
# RenderedPrompt = {config_id, text, prompt_hash, label_tokens}

# runners/base.py
class ModelAdapter(Protocol):
    slot: str; kind: str            # "llm" | "classifier"
    model_id: str; model_revision: str
    def prepare(self) -> None: ...
    def infer(self, prompt_text: str, *, label_tokens: dict[str, int] | None, decode: DecodeParams) -> RawOutput: ...
    def close(self) -> None: ...
# DecodeParams(temperature=0.0, max_new_tokens=8, do_sample=False, truncation=False, stop=None)

# runners/cache.py
def make_cache_key(*, model_id: str, model_revision: str, adapter_version: str, task_version: str,
                   config_id: str, prompt_hash: str, decode_params: dict | str,
                   dataset_revision: str, example_id: str) -> str: ...   # sha256 hex of canonical JSON of the 9 named fields
class ResponseCache:
    def __init__(self, path: str | Path = "cache/responses.sqlite") -> None: ...
    def get(self, key: str) -> dict | None: ...      # responses-row dict; parsed is bool
    def put(self, key: str, row: dict) -> None: ...  # insert; duplicate key left unchanged; created_utc defaults to now UTC
    def close(self) -> None: ...

# runners/budget.py
class BudgetExceeded(RuntimeError): ...
class Budget:
    def __init__(self, cap_usd: float, prices: dict | None = None,
                 db_path: str | Path = "cache/responses.sqlite") -> None: ...
    def ledger_total(self) -> float: ...
    def estimate_cost(self, slot: str, input_tokens: int, output_tokens: int) -> float: ...  # 0.0 for slots without a price entry; raises for unverified/null paid entries
    def preflight(self, estimate_usd: float) -> None: ...   # raises BudgetExceeded when ledger_total + estimate > cap_usd
    def record(self, *, run_id: str, slot: str, model_id: str, request_id: str, input_tokens: int,
               output_tokens: int, cost_usd: float, kind: str = "call", ts_utc: str | None = None) -> None: ...

# runners/orchestrator.py
run_grid(*, task, adapters, configs, split, dataset_revision, run_id, runs_dir, cache, budget,
         render_fn, require_clean=True, examples=None, dataset_n=None) -> RunResult  # RunResult(run_id, manifest_path, predictions_path, counts, spend_usd)
# `dataset_n` records the full split size in manifest.dataset.n (default len(examples)); Part B passes 496.

# attribute/
fetch_sources(master_dir, out_dir, rate_per_s=1.0) -> list[FetchRecord]
parse_document(raw_doc: RawDoc, parser_cfg: dict) -> list[Unit]
align_example(example: Example, units: list[Unit], tau: float, *, ignore_year: bool = False) -> AlignmentRow
# Primary pool: all years (configs/parser.yaml candidate_pool: all -> ignore_year=True in run_part_b.py);
# ignore_year=False searches same-year units only and is used for the same-year diagnostic.
evaluate_pair(clean_preds, extracted_preds, align_rows, n) -> Decomposition
```

Types: `ParseResult(parsed: bool, label: int | None, token: str | None)`; `RunResult(run_id, manifest_path, predictions_path, counts, spend_usd)`. `demos` entries are `(label_id, sentence_text)` pairs resolved from `configs/demos_fomc.json` picks via the train split; `None` or empty only for `k0`. `ResponseCache.put` row keys are the `responses` columns of §4.6 except `key` (`model_id` … `created_utc`); `decode_params` is canonicalized to compact sorted JSON and stored as `decode_params_json`.

Orchestrator order: (1) refuse when `require_clean` and `git status --porcelain` is non-empty; (2) for each (config, example) compute `prompt_hash` (classifier: bare sentence, `config_id="anchor-bare"`), build the cache key, return cache hits without charge; on miss estimate cost, `budget.preflight`, call adapter, write cache + ledger + prediction; (3) resume-safe; (4) write `manifest.json` at the end, `status="complete"` only when every planned record exists. Adapters are imported lazily by `runners/registry.py`; `import runners` must work without torch, vLLM, openai or anthropic installed.

## 6. Config files

| File | Status (W0) | Contents and exact shapes |
|---|---|---|
| `configs/base.yaml` | **Present** | Dataset pin/counts, `base_config` (8 keys) + `base_config_id`, levels, grid counts, seeds, budget ($0.00 cap, API off, no GPU rental), Part B thresholds |
| `configs/models.yaml` | **Present (L1–L3, A0 pinned; A1/A2 disabled — zero budget)** | Slots L1–L3, A0, A1–A2; decode defaults. Fields: `slot, provider, model_id, revision, tokenizer_revision, quantisation, role, configs, enabled, gated, license, notes` (+ optional `access`). `configs` is the count: 56 local, 1 anchor (bare input); A1/A2 keep the designed count 28 but are disabled. **Rules:** skip `enabled: false`; reject any selected slot whose `model_id`, `revision` or `tokenizer_revision` is null or starts with `PIN-`; never call a gated slot unless `configs/models.yaml` records `access_approved: true` for it (Lead sets it after HF approval) |
| `configs/prices.yaml` | **Present (inactive; verified:false)** | Entries per API slot: `slot, provider, model_id, input_per_mtok, output_per_mtok, effective_date, source_url, verified`; GPU rental rate 0.00 (free tier; no paid rental). Paid runs refuse `verified:false` or null/`PIN-` model IDs |
| `configs/grid_ofat.json` | W1 (perturb) | `{version, base_config_id, configs: [{index, config_id, label, config}]}` — 16 entries; `index` = 0-based enumeration position (base at 0) |
| `configs/grid_random40.json` | W1 (perturb) | `{version, seed, configs: [{sample_index, config_id, api_reduced, config}]}` — 40 entries in sampled order; `sample_index` = 0-based draw order (0–39); `api_reduced: true` for 0–11 |
| `configs/demos_fomc.json` | W1 (perturb) | `{version, hash_rule, picks: [{tag, example_id, label, sha256}]}` — 4 picks in order A `[N1,H1,D1,N2]` (order B = reversed); tags/IDs, labels and full hashes only; **no sentence text, no word counts** |
| `configs/parser.yaml` | W2 (partb-data) | `parser_ver, normalization rules, clause markers, tau_primary, tau_sweep, candidate_pool` (all-years primary; §0), master file pins |

All `config` objects contain exactly the 8 keys of §4.2; `index` and `sample_index` are 0-based integers. Config sets: local 56 = OFAT 16 + random 40; API 28 = OFAT 16 + random entries with `api_reduced: true` (defined, not run). `demos.py` maps each `tag` to `(label, sentence_text)` from the train split at render time and never writes sentence text to disk.

## 7. Metrics and `metrics.json`

Part A per model: accuracy per config; spread = max − min accuracy (pp) with paired-bootstrap 95% CI (10,000 resamples, seed 20261218, including config-selection uncertainty); weighted F1 secondary; OFAT delta vs base (pp), factor range, exact two-sided McNemar with Holm within the 15 contrasts per model; label-distribution shift (shares, Δ pp, TVD pp, flip rate, predicted majority). Random grid: additive residual descriptive. Anchor expanded from bare run, invariance asserted.

Part B per classifier: recovery = aligned / 496 (Wilson 95% CI); CER (mean, median, p90); `E_clean`, `E2E` (missing = error), `Δ` with paired-bootstrap 95% CI; flip counts both directions; identity check; aligned-only sensitivity; exact McNemar aligned-only secondary; 50-pair audit precision (Wilson CI); τ sweep. Aligned pairs use base config `cfg-cef9e7ea` for LLMs and bare input for the anchor; extracted side = 4 classifiers (L1, L2, L3, A0) × ≤ 496 calls = ≤ 1,984 calls.

`report/metrics.json` top-level keys (schema 1.0): `schema_version, generated_utc, git_commit, dataset {repo, revision, split, seed, n, label_counts}, seeds, headline, part_a {models: {slot: {n, n_configs, base_config, accuracy_spread_pp, spread_ci95, best{config_id, accuracy}, worst{…}, mean_accuracy, weighted_f1_spread_pp, per_config[], per_factor{}, label_shift{}, mcnemar_best_worst{b, c, p}}}}, part_b {n, tau, recovery, recovery_ci95, cer{mean, median, p90}, audit{n, confirmed, precision, ci95}, thresholds{}, classifiers{slot: {e_clean, e2e, delta_pp, delta_ci95, missing, missing_clean_right, flips{clean_right_to_extracted_wrong, clean_wrong_to_extracted_right}, aligned_only_delta_pp, identity_ok}}}, cost{planned_calls, realized_calls, gpu_hours, api_spend_usd, api_cap_usd}, provenance{manifests[], all_dirty_false}`. In this release `cost.planned_calls = 85808` and `cost.api_cap_usd = 0.0`.

README first line is generated from `metrics.json["headline"]` and verified against it by `scripts/verify_release.py`; before real runs the placeholder is `Headline pending real runs — see report/REPORT.md.` and strict verification rejects it.

## 8. Dependencies and Python

Python 3.12 (workspace), `requires-python = ">=3.11"`. Extras: `core` (huggingface_hub, PyYAML, numpy, pandas, tqdm); `local` (torch, transformers, vllm, accelerate); `hf` (torch, transformers); `api` (openai, anthropic); `parse` (beautifulsoup4, lxml, pypdf, rapidfuzz); `report` (matplotlib); `dev` (pytest, ruff). Stdlib covers SQLite, hashing, CSV/JSON; alignment similarity uses pinned `rapidfuzz`. CI installs `.[dev,parse,report]` only. Versions are pinned in `pyproject.toml` at W1/W2 and recorded in every manifest. The `torch` and `transformers` pins follow the exact requirements of `vllm==0.35.0` (`torch==2.14.0`, `transformers==5.25.1`); `numpy==2.3.5` keeps `.[local,parse]` resolvable on Python 3.11–3.13 (`mistral-common`, pulled in by vLLM, needs `numpy<2.4` on Python ≤3.12). Bump `vllm` first, then `torch` and `transformers`.

## 9. Naming and versioning

`run_id = <UTC YYYYMMDDTHHMMSSZ>_<scope>_<slot>_<grid>` (e.g., `20261218T101500Z_parta_L1_all56`, `..._partb_A0_bare`). Final manifests are copied to `report/run_manifests/<run_id>.json`; predictions stay in gitignored `runs/`. Tables: `report/tables/t1_spread.csv`, `t1_per_config.csv`, `t2_ofat.csv`, `t2_factor_range.csv`, `t3_label_shift.csv`, `t4_random_grid.csv`, `t4_residuals.csv`, `t5_mcnemar.csv`, `t6_decomposition.csv`, `t6b_threshold_sweep.csv`, `t7_audit.csv`, `t8_cost.csv`. Figures: `f1_spread.svg`, `f2_ofat.svg`, `f3_label_shift.svg`, `f4_decomposition.svg`.

## 10. Invariants and error handling

1. Only `perturb.render.render()` builds LLM prompts; the classifier adapter receives `task.classifier_input(example)`.
2. Unparsed output → `parsed=false`, counted incorrect, never dropped or retried with a different prompt.
3. Missing alignment counts as error in primary Part B; alignment table always has 496 rows with a status and reason.
4. No dataset sentence, demo text, real Fed raw text, audit worksheet, cache DB, prediction log or secret in tracked files. Tests use synthetic fixtures only. Allowed: example/config IDs, prompt templates, aggregate tables, short public-domain Fed excerpts (≤ 25 words).
5. Cache before adapter; cache key includes all 9 fields; no bypass flag for budget or cleanliness.
6. Final manifests require `dirty=false` and pinned revisions/versions/decode params; failures mark the run `failed`; resume reuses cache.
7. No hand-edited results: tables, figures and `metrics.json` are rebuilt by script; `build_report.py --check` proves determinism (ignoring `generated_utc`).
8. Gated failures follow the fallback ladders in the risk register; fallbacks are clearly labelled and recorded in `docs/LIMITATIONS.md`; the API cap is never raised mid-run. In this zero-budget release the API arm is not run; if L3 or A0 approval is still missing at run time, run the available slots, record the deviation, and never relabel a fallback.

## 11. W0 checklist (Day 0, 2026-12-17)

- [x] User read the two gate sources and signed section 0 (`Tanay`, 2026-12-17, PASS_BOTH).
- [x] GitHub: remote set to `https://github.com/Tanay-bot/FinPrompt.git`; `GITHUB_TOKEN` saved 2026-12-17; W0 and W1 commits pushed to `main` (through `c636082`).
- [x] HF access: requested for `gtfintechlab/FOMC-RoBERTa` (gated manual, ~14-day review) and `meta-llama/Llama-3.1-8B-Instruct` on 2026-12-17; `HF_TOKEN` saved 2026-12-17. Current approval state is recorded in §0 and `configs/models.yaml`.
- [x] Zero-budget decision recorded: no API keys; API arm A1/A2 disabled (`model_id: null`); cap $0.00; compute path = free-tier GPU (Kaggle 2× T4 primary, Colab backup), no rental.
- [x] W0 freeze files: `docs/DESIGN.md`, `configs/base.yaml`, `configs/models.yaml`, `configs/prices.yaml`, `.gitignore`, `LICENSE` (MIT, holder `finprompt contributors`).
