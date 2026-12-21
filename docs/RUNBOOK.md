# finprompt Runbook — Kaggle 2× T4 (Part A grid and Part B extracted evaluation)

This runbook runs two things on a free Kaggle Notebook with **GPU T4 x2**:

- **Part A:** the 56-config prompt grid on L1, L2 and L3, plus the A0 anchor (bare sentence) when access is approved.
- **Part B:** alignment, then the extracted-side evaluation on the aligned examples (L1, L2, L3; A0 when approved).

The API arm (A1, A2) is not run. The budget cap is $0.00.

**Gated model status (checked 2026-12-18):**

- L3 `meta-llama/Llama-3.1-8B-Instruct`: **approved**. A pinned file request with `HF_TOKEN` returns HTTP 200.
- A0 `gtfintechlab/FOMC-RoBERTa`: **not approved yet**. A pinned file request with `HF_TOKEN` returns HTTP 403 with the message *"Your request to access model gtfintechlab/FOMC-RoBERTa is awaiting a review from the repo authors."* `configs/models.yaml` keeps `access_approved: false` until approval arrives.

## 0. Before you start

- Kaggle notebook settings: **Accelerator = GPU T4 x2**, **Internet = On**. In **Session options → Persistence**, select **Files only** (if shown).
- Add a Kaggle secret named `HF_TOKEN` (Add-ons → Secrets) and switch it on for this notebook. Use the read token of the account that requested model access.
  - L1 and L2 are public. L3 and A0 need the token.
  - Never put the token in a file, a cell output or the repo.
- Free-tier limits (checked 2026-12-18): 2 × Tesla T4 (16 GB each, 29 GB RAM), 12 h per session, 20 idle minutes, 20 GB saved in `/kaggle/working`, scratch space outside `/kaggle/working` is wiped when the session ends, about 30 GPU-hours per week.
- Put the repo in `/kaggle/working/FinPrompt`. Put the Hugging Face model cache in `/kaggle/tmp/hf` (scratch), so model weights do not use the 20 GB saved space.
- Keep the git worktree clean. Every run command has `--require-clean`, which refuses to run when `git status --short` is not empty. All outputs go to gitignored `runs/`, `cache/` and `data/`.
- Keep the notebook, its saved versions and any state archive private. Outputs under `runs/`, `cache/` and `data/` hold dataset sentences and Federal Reserve text. Never commit or publish them.

## 1. Session setup (run once per session)

Run this cell (Python) to load the secret and set the model cache path:

```python
import os
from kaggle_secrets import UserSecretsClient

os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
os.environ["HF_HOME"] = "/kaggle/tmp/hf"
os.makedirs("/kaggle/tmp/hf", exist_ok=True)
```

Run every bash block below as a `%%bash` cell in this notebook. `%%bash` cells inherit these environment variables from the notebook kernel. If you use the separate Kaggle terminal instead, export `HF_TOKEN` and `HF_HOME=/kaggle/tmp/hf` there yourself.

Clone the repo (first time only), update it, and install the pinned dependencies:

```bash
cd /kaggle/working
test -d FinPrompt || git clone https://github.com/Tanay-bot/FinPrompt.git FinPrompt
cd /kaggle/working/FinPrompt
git pull --ff-only
python -m pip install -q --no-cache-dir -e ".[local,parse]"
```

Check the environment:

```bash
cd /kaggle/working/FinPrompt
python -c "import torch, vllm; print('torch', torch.__version__, 'vllm', vllm.__version__, 'gpus', torch.cuda.device_count())"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
df -h /kaggle/tmp /kaggle/working
git status --short
```

- Expect `gpus 2` and two `Tesla T4` lines.
- Expect no output from `git status --short`. If it prints anything, fix it before any run.

Check A0 access:

```bash
cd /kaggle/working/FinPrompt
python - <<'PY'
import os, urllib.error, urllib.request
url = ("https://huggingface.co/gtfintechlab/FOMC-RoBERTa/resolve/"
       "1c0e40cc6f364fe60f92482ffa496f65647f4a34/config.json")
req = urllib.request.Request(url, headers={"Authorization": f"Bearer {os.environ['HF_TOKEN']}"})
try:
    with urllib.request.urlopen(req, timeout=30) as r:
        print("A0 approved: HTTP", r.status)
except urllib.error.HTTPError as e:
    print("A0 not approved: HTTP", e.code, "-", e.headers.get("x-error-message"))
PY
```

On 2026-12-18 this prints:
`A0 not approved: HTTP 403 - Your request to access model gtfintechlab/FOMC-RoBERTa is awaiting a review from the repo authors.`

## 2. Dataset, corpus and alignment (CPU work, about 30–50 min)

```bash
cd /kaggle/working/FinPrompt
python scripts/download_data.py
python scripts/build_corpus.py --download-master
python scripts/run_part_b.py align --require-clean
```

Expected results:

- `download_data.py`: `test: n=496 ...`, `train: n=1984 ...`.
- `build_corpus.py`: `docs=1327 fetch_ok=1327 fetch_failed=0 parsed=1327 parse_failed=0`, `units=273344 sentences=221345 clauses=51999`.
- `run_part_b.py align` (several minutes):

  ```text
  examples=496 units=273344 tau=0.90 aligned=476 missing=20 recovery=0.9597
  cer={"mean": 0.002676, "median": 0.0, "p90": 0.0} ambiguous_total=1083 missing_reasons={"below threshold": 20}
  sweep={"0.80": 486, "0.90": 476, "0.95": 471}
  alignment: runs/partb/alignment.csv
  summary: runs/partb/summary.json
  audit worksheet: runs/audit/audit_worksheet.csv
  ```

The corpus fetch downloads 1,327 Federal Reserve documents at about 1 request per second. If the session stops, run the same command again; it resumes from cached files. If you restored a saved state archive (section 6), the same commands reuse `cache/raw_fed/` and `cache/parsed/` and finish in a few minutes without network requests.

## 3. Part A — prompt-format grid (GPU)

Run one slot at a time. Never run two GPU jobs at once.

**L1 pilot and full run.** The pilot runs 20 examples × 56 configs = 1,120 calls. Keep the model in `/kaggle/tmp/hf` between the pilot and the full run:

```bash
cd /kaggle/working/FinPrompt
python scripts/run_part_a.py --slot L1 --pilot 20 --seed 20261217 --grid all56 --require-clean --dtype float16 --tensor-parallel-size 2
```

Read the rate and estimate the full slot. The full run plans 27,776 calls (496 examples × 56 configs); after the pilot, 1,120 come from cache and 26,656 are new:

```bash
cd /kaggle/working/FinPrompt
python - <<'PY'
import glob, json
from datetime import datetime
def dt(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00"))
m = json.load(open(sorted(glob.glob("runs/*_pilot_L1_all56/manifest.json"))[-1]))
mins = (dt(m["finished_utc"]) - dt(m["started_utc"])).total_seconds() / 60
rate = m["counts"]["new_calls"] / max(mins, 1e-9)
print(f"status={m['status']} calls={m['counts']['new_calls']} minutes={mins:.1f} calls/min={rate:.1f} full_slot_eta_h={27776 / rate / 60:.1f}")
PY
```

The pilot time includes the model download and load, so the estimate is conservative. If one slot cannot fit in the remaining session time, split the slots across sessions and save state after each slot (section 6).

```bash
cd /kaggle/working/FinPrompt
python scripts/run_part_a.py --slot L1 --grid all56 --require-clean --dtype float16 --tensor-parallel-size 2
```

After the L1 full run, save the state with the steps in section 6 before you start L2. Do the same after the L2 and L3 full runs. A session restart deletes the run if it was not saved.

**L2 and L3.** Run one block at a time. The `rm -rf` line frees the previous model from the Hugging Face scratch cache; it does not remove `cache/responses.sqlite` or `runs/`. Each block runs the 20-example pilot and then the full run (drop the pilot line if you do not want it):

```bash
rm -rf /kaggle/tmp/hf
cd /kaggle/working/FinPrompt
python scripts/run_part_a.py --slot L2 --pilot 20 --seed 20261217 --grid all56 --require-clean --dtype float16 --tensor-parallel-size 2
python scripts/run_part_a.py --slot L2 --grid all56 --require-clean --dtype float16 --tensor-parallel-size 2
```

```bash
rm -rf /kaggle/tmp/hf
cd /kaggle/working/FinPrompt
python scripts/run_part_a.py --slot L3 --pilot 20 --seed 20261217 --grid all56 --require-clean --dtype float16 --tensor-parallel-size 2
python scripts/run_part_a.py --slot L3 --grid all56 --require-clean --dtype float16 --tensor-parallel-size 2
```

- Use `--dtype float16 --tensor-parallel-size 2` on T4. Do not use `auto`: T4 GPUs do not support bfloat16.
- `rm -rf /kaggle/tmp/hf` removes only the Hugging Face model cache on scratch (about 15–16 GB per model). Run it only between different model slots.
- Each full run writes `runs/<UTC>_parta_<slot>_all56/manifest.json` and `predictions.jsonl`. Exit code 0 and `"missing": 0` means complete.
- If a run is interrupted, run the same command again. Calls already in `cache/responses.sqlite` are reused.

**A0 anchor (only after approval).** Do not edit `configs/models.yaml` inside the Kaggle checkout (the worktree must stay clean). When approval arrives, record `access_approved: true` (and the approval date in `notes`) in `configs/models.yaml` on `main`, commit and push it. Then run:

```bash
cd /kaggle/working/FinPrompt
git pull --ff-only
git status --short
python scripts/run_part_a.py --slot A0 --pilot 20 --seed 20261217 --grid bare --require-clean
python scripts/run_part_a.py --slot A0 --grid bare --require-clean
```

- The full anchor run plans 496 calls (after the 20-call pilot, 20 come from cache and 476 are new). `--dtype` and `--tensor-parallel-size` are not needed for A0.
- Until `configs/models.yaml` has `access_approved: true` for A0, the registry refuses the slot. Do not bypass the registry.
- Expected output: `runs/<UTC>_parta_A0_bare/manifest.json` with planned 496 and missing 0.

## 4. Part B — extracted evaluation (GPU)

Prerequisites:

- The three full Part A runs for L1, L2 and L3 are complete.
- `runs/partb/alignment.csv` exists (section 2).
- `evaluate` finds the clean Part A predictions in `runs/` automatically: the base config `cfg-cef9e7ea` rows of the all56 runs.

Three 7–8B models need about 50 GB in `/kaggle/tmp/hf` in total (files already cached there count). Check free space and the current cache size:

```bash
df -h /kaggle/tmp
du -sh /kaggle/tmp/hf
```

Run the three local classifiers in one command:

```bash
cd /kaggle/working/FinPrompt
python scripts/run_part_b.py evaluate --slots L1,L2,L3 --require-clean --dtype float16 --tensor-parallel-size 2
```

What it does:

- Each slot closes its vLLM engine and clears vLLM's distributed state before the next slot loads.
- If a later slot fails to load after an earlier slot finished (GPU memory or distributed-state error), rerun the same command with `VLLM_WORKER_MULTIPROC_METHOD=spawn` set before `python`. Completed slots are reused from the cache.
- Preflight: checks the clean Part A predictions and the alignment for every slot before any inference.
- Recomputes the threshold sweep from `cache/parsed` and checks that `runs/partb/alignment.csv` matches it.
- Runs the extracted sentence for each aligned example: 486 examples per slot (the union of aligned examples at τ = 0.80, 0.90 and 0.95).
- Writes after each slot:
  - `runs/<UTC>_partb_<slot>_base/manifest.json` (dataset.n = 496, planned = 486) and `predictions.jsonl`
  - `runs/partb/thresholds.json`
  - `runs/partb_eval.json`
- Prints one line per slot, for example `L1: n=496 missing=20 e_clean=... e2e=... delta_pp=... identity_ok=True`.
- Exit code 0 means all requested slots finished.
- The final `runs/partb/thresholds.json` and `runs/partb_eval.json` must come from one `evaluate` command with the full slot list. After a partial run, a failed run or a single-slot re-run, run the full list again so both files contain every classifier.

After A0 is approved and `python scripts/run_part_a.py --slot A0 --grid bare` is complete, run all four classifiers in one command:

```bash
cd /kaggle/working/FinPrompt
python scripts/run_part_b.py evaluate --slots L1,L2,L3,A0 --require-clean --dtype float16 --tensor-parallel-size 2
```

- L1–L3 make 0 new calls when `cache/responses.sqlite` is present (same cache keys), but all three models still download or load again. A0 makes 486 new calls.
- This one command writes `thresholds.json` and `partb_eval.json` with all four classifiers.
- Do not finish with a subset command such as `--slots A0` alone: any subset run overwrites `thresholds.json` and `partb_eval.json` with only the slots in that command.

## 5. Check the outputs

```bash
cd /kaggle/working/FinPrompt
python - <<'PY'
import glob, json
for p in sorted(glob.glob("runs/*/manifest.json")):
    m = json.load(open(p))
    c = m["counts"]
    print(p.split("/")[1], m["status"], f"dirty={m['git_dirty']}", f"n={m['dataset']['n']}",
          f"planned={c['planned']}", f"missing={c['missing']}", f"new={c['new_calls']}",
          f"spend={m['spend_usd']['actual']}")
PY
git status --short
```

Expected final rows:

- `..._parta_L1_all56`, `..._parta_L2_all56`, `..._parta_L3_all56`: `complete`, `dirty=False`, `n=496`, `planned=27776`, `missing=0`.
- `..._parta_A0_bare` (when run): `complete`, `dirty=False`, `n=496`, `planned=496`, `missing=0`.
- `..._partb_L1_base`, `..._partb_L2_base`, `..._partb_L3_base` (and `..._partb_A0_base`): `complete`, `dirty=False`, `n=496`, `planned=486`, `missing=0`.
- `git status --short` prints nothing.

## 6. Save state and resume

An interactive Kaggle session ends after 20 idle minutes or 12 hours. A running cell keeps the session active; keep the tab open while a command runs. When the session ends, `/kaggle/tmp/hf`, installed packages and the clone are lost. **`/kaggle/working` is also wiped** unless you saved it first: a plain Quick Save does NOT save output files, and persistence is not on by default.

**Before the first run.** In **Session options → Persistence**, select **Files only** (if your notebook shows this setting). It must be on before the session stops.

**After each full slot (L1, L2, L3):**

1. Save a version with output files: **Save Version → Quick Save → Advanced settings → Save output: Always** (or **For this version**), then save. Open the version's **Output** tab and confirm that `FinPrompt/runs/` and `FinPrompt/cache/` are listed.
2. Make the state archive and download it from the notebook file browser (Output pane → `finprompt_state.tgz` → download):

   ```bash
   cd /kaggle/working/FinPrompt
   tar -czf /kaggle/working/finprompt_state.tgz data cache runs
   ls -lh /kaggle/working/finprompt_state.tgz
   ```

   Expect at least 43 MB (about 43 MB after Step 2, larger after each full slot).

Keep the notebook, saved versions and state archive private: they contain dataset sentences and Federal Reserve text. Never commit them.

**Resume in a new session.** Run the setup in section 1 (secret, clone, install). Then restore the state from ONE of these sources:

- **A saved version output.** Attach it: **Add Input → Your Work → Notebook Output Files →** the version you saved. Find where it is mounted:

  ```bash
  python - <<'PY'
  from pathlib import Path
  for pat in ("responses.sqlite", "*_parta_L1_all56", "test.csv"):
      print(pat, [str(p) for p in Path("/kaggle/input").rglob(pat)][:3])
  PY
  ```

  `OLD` is the folder that holds `data/`, `cache/` and `runs/`. Find it and copy the three folders into the repo (the `chmod` line makes the copies writable; `/kaggle/input` is read-only):

  ```bash
  OLD=$(dirname "$(dirname "$(find /kaggle/input -name responses.sqlite | head -n 1)")")
  echo "$OLD" && ls "$OLD"
  cp -aT "$OLD/data" /kaggle/working/FinPrompt/data
  cp -aT "$OLD/cache" /kaggle/working/FinPrompt/cache
  cp -aT "$OLD/runs" /kaggle/working/FinPrompt/runs
  chmod -R u+w /kaggle/working/FinPrompt/data /kaggle/working/FinPrompt/cache /kaggle/working/FinPrompt/runs
  ```

  If `ls "$OLD"` does not show `data`, `cache` and `runs`, set `OLD` by hand from the `rglob` output.

- **A downloaded archive.** Put `finprompt_state.tgz` in `/kaggle/working/FinPrompt/` (upload it in the notebook file browser, or attach it as a private Kaggle dataset) and extract it:

  ```bash
  cd /kaggle/working/FinPrompt
  tar -xzf finprompt_state.tgz && rm finprompt_state.tgz
  ```

Check the restored state:

```bash
cd /kaggle/working/FinPrompt
python - <<'PY'
import glob, json, sqlite3
from pathlib import Path
print("test.csv:", Path("data/fomc_communication/test.csv").is_file())
print("alignment.csv:", Path("runs/partb/alignment.csv").is_file())
for p in sorted(glob.glob("runs/*/manifest.json")):
    m = json.load(open(p))
    c = m["counts"]
    print(p.split("/")[1], m["status"], f"planned={c['planned']}", f"new={c['new_calls']}", f"missing={c['missing']}")
db = Path("cache/responses.sqlite")
if db.is_file():
    con = sqlite3.connect(db)
    for row in con.execute("select model_id, count(*) from responses group by model_id"):
        print("cache", row[0], row[1])
else:
    print("no cache db")
PY
```

Then run the normal commands. The check above shows each restored slot with `complete` and `missing=0`; its calls come from `cache/responses.sqlite`, so the next run of that slot makes no new model calls (the model still loads, a few minutes). State that matters: `runs/` (manifests, predictions, `runs/partb/`, `runs/audit/audit_worksheet.csv`), `cache/responses.sqlite`, `cache/parsed/`, `cache/raw_fed/`, and `data/`.

## 7. After these runs

- Manual audit: download `runs/audit/audit_worksheet.csv` and fill it. Then score it with `python scripts/run_part_b.py audit-score --worksheet runs/audit/audit_worksheet.csv --alignment runs/partb/alignment.csv` (default output `runs/partb/audit.json`).
- Final report: `scripts/build_report.py` needs `runs/partb/{alignment.csv,audit.json,thresholds.json}`, the A0 clean run (`report/build.py` requires the anchor), and the full `runs/` predictions. Install the `report` extra (`pip install -e ".[report]"`) for that step.
