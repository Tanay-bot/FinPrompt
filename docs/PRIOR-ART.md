# Prior Art and Novelty Position

*Last checked: 2026-12-18. Prior-art gate: **PASS_BOTH** (2026-12-17).*

This file records the gate question, the direct evidence from the two lab sources, the decision, the closest prior work, the Part B framing, the claims finprompt does not make, and the fresh pre-release search. The binding gate record is in [`docs/DESIGN.md`](DESIGN.md) §0.

## 1. Gate question and decision rule

Before committing to Part A, we checked two sources that could already contain a systematic prompt-format robustness study on FOMC stance classification:

| Source to read | Question |
|---|---|
| `gtfintechlab/fomc-hawkish-dovish` → directory `llm_prompt_test_labels/` and its generator `code_model/chatgpt_api_run.py` | What is in the directory? Does it systematically vary prompt *format* on FOMC? |
| Shah & Chava, *Zero is Not Hero Yet* (arXiv:2305.16633), method section | Does it systematically vary prompt format on FOMC? |

**Decision rule:**

| Finding | Action |
|---|---|
| Neither source systematically varies prompt *format* on FOMC | Build **Part A + Part B** |
| Either source already does | Drop Part A; build Part B alone |

**Gate outcome:** **PASS_BOTH.** The research check was completed on 2026-12-17 with direct file/API checks and parallel web research. The human sign-off is recorded in [`docs/DESIGN.md`](DESIGN.md) §0: `Signed: Tanay (user), 2026-12-17, verdict PASS_BOTH`. A fresh search on 2026-12-18 found no direct overlap that changes the decision (see §8).

## 2. Finding 1 — `llm_prompt_test_labels/` is a dataset × seed sweep, not a prompt-format sweep

**Evidence checked 2026-12-17 and again 2026-12-18:**

- The directory `https://github.com/gtfintechlab/fomc-hawkish-dovish/tree/main/llm_prompt_test_labels` contains **24 CSV files and no code**: 8 dataset variants × 3 seeds (`5768`, `78516`, `944601`). The variants cover the combined, meeting-minutes (`mm`), press-conference (`pc`) and speech (`sp`) datasets, each with and without sentence splitting (`lab-manual-combine` / `lab-manual-split-combine`, `mm` / `mm-split`, `pc` / `pc-split`, `sp` / `sp-split`).
- A representative CSV header is `true_label,original_sent,text_output`: gold label, sentence and ChatGPT response. It has no prompt templates, prompt IDs or experiment grid.
- The generator is `code_model/chatgpt_api_run.py` (checked 2026-12-18). Line 27 holds **one fixed prompt string**. The script loops over `seed in [5768, 78516, 944601]` and eight `data_category` values, and writes `llm_prompt_test_labels/chatgpt_{data_category}_{seed}.csv`. It calls `gpt-3.5-turbo` with `temperature=0.0` and `max_tokens=1000`.
- The fixed prompt is an instruction to classify an FOMC sentence into `'HAWKISH'`, `'DOVISH'` or `'NEUTRAL'`, with a short gloss for each label, and to put the label in the first line and a short explanation in the second. It is the same fixed zero-shot template described in *Trillion Dollar Words* (Shah, Paturi & Chava, ACL 2023). No alternative prompt wording, field order, separator, label name, casing, delimiter, option enumeration or few-shot order is tested.

**What varies:** dataset type, sentence-splitting variant and random seed.

**What does not vary:** prompt format.

**Finding: NO systematic prompt-format variation.**

## 3. Finding 2 — *Zero is Not Hero Yet* uses one prompt per task

Shah & Chava, *Zero is Not Hero Yet: Benchmarking Zero-Shot Performance of LLMs for Financial Tasks*, arXiv:2305.16633v1 (working paper, 26 May 2023; also SSRN 4458613).

- The paper benchmarks zero-shot ChatGPT (`gpt-3.5-turbo`, temperature 0, 1,000 max tokens) and two open models (Dolly-V2-12B, H2O-12B) against fine-tuned RoBERTa on four tasks: FOMC hawkish-dovish-neutral, sentiment, numerical claim detection and named entity recognition.
- §3.2 states: “For each task, we design separate prompts...”. The design uses **one hand-written prompt per task**, applied to the test split only, with no demonstrations.
- The FOMC prompt is the single template quoted in the `chatgpt_api_run.py` script in §2. The paper reports no alternative phrasings, label names, field orders, delimiters or few-shot orders. Its limitations note that few-shot prompting is not benchmarked.
- Reported FOMC weighted F1 (mean ± std over 3 seeds): RoBERTa-base **0.6990 ± 0.0182**; ChatGPT-3.5-Turbo **0.5837 ± 0.0155**.

**Finding: NO prompt-format sweep on FOMC or on any other task.**

## 4. Decision

> **PASS_BOTH (2026-12-17): build Part A + Part B.**

Neither lab source systematically varies prompt format on FOMC, so Part A does not repeat their published work. Part A is also not a blank field: general and financial-domain prompt-sensitivity work exists and must be cited (§5). We position finprompt as adding FOMC-specific, controlled prompt-format measurement in a shared harness with an anchor and an extraction-side study.

## 5. Closest prior work

### 5.1 Prompt sensitivity and prompt design

| Work | What it shows | Relation to finprompt |
|---|---|---|
| **Sclar, Choi, Tsvetkov & Suhr (2024)**, ICLR 2024 (arXiv:2310.11324), *Quantifying Language Models' Sensitivity to Spurious Features in Prompt Design or: How I learned to start worrying about prompt formatting* | Meaning-preserving prompt-format changes move general-NLP accuracy by up to **76 points** (LLaMA-2-13B, few-shot). Format performance correlates only weakly between models. Recommends reporting performance ranges across plausible formats (FormatSpread). | Principal precedent for systematic prompt-format sensitivity. Not FOMC stance; no fine-tuned anchor, per-factor FOMC grid or label-distribution shift analysis. |
| **Gupta, Sharma & Zhao (2024)**, EMNLP Industry (ACL Anthology 2024.emnlp-industry.88), *Systematic Evaluation of Long-Context LLMs on Financial Concepts* | Evaluates long-context GPT-4 models on financial-concept tasks. Prompt ablations show continued sensitivity to the placement of the task instruction and to minor markdown formatting. | Long-context financial concept tasks, not FOMC stance; no anchor or controlled 8-factor format grid. |
| **Zhao et al. (2024)**, NAACL Industry (ACL Anthology 2024.naacl-industry.23), *Optimizing LLM Based Retrieval Augmented Generation Pipelines in the Financial Domain* | Benchmarks 6 LLMs in 15 retrieval scenarios with 9 prompts over 2 financial datasets and studies how prompts, retrieval and models affect answer quality. | RAG answer pipelines, not a controlled prompt-format benchmark for FOMC stance; no fine-tuned anchor. |
| **Lu & Huo (2025)**, FinNLP 2025 (ACL Anthology 2025.finnlp-1.15), *Financial Named Entity Recognition: How Far Can LLM Go?* | Systematic evaluation of LLMs and prompting methods on financial NER; identifies five representative failure types. | NER task and prompt *styles*, not cosmetic meaning-preserving format changes on FOMC; no anchor. |
| **Aguda et al. (2024)**, LREC-COLING 2024 (ACL Anthology 2024.lrec-main.885), *Large Language Models as Financial Data Annotators: A Study on Effectiveness and Efficiency* | Compares GPT-4, PaLM 2 and MPT Instruct with expert and crowd annotations on financial relation extraction; prompt customisation by relation group matters; introduces a reliability index. | Financial annotation and relation extraction, not FOMC stance classification or label-distribution shift. |
| **Matlin, Okamoto, Pardawala, Yang & Chava (2025)**, Findings of ACL 2025 (ACL Anthology 2025.findings-acl.1164; arXiv:2506.15846), *Financial Language Model Evaluation (FLaME)* | Benchmarks 23 foundation LMs over 20 finance NLP tasks. States that it conducted only zero-shot evaluations and that “Adaptation (i.e. model prompting techniques) are not covered”. Reports label-formatting failures. | Evaluation of benchmark-ready inputs, not raw-document extraction cost; no prompt-format robustness grid. See §6 for the exact wording and the inference we do not attribute to FLaME. |

### 5.2 FOMC-specific and fresh W4 search neighbours (checked 2026-12-18)

| Work | What it shows | Relation to finprompt |
|---|---|---|
| **Kawahara (2024)**, NLP2024 (ANLP), *LLM を用いたタカハトセンチメント付与タスクの検証* (Verification of hawkish-dovish sentiment assignment using LLMs) | Uses the Shah et al. FOMC data to test prompt engineering: Shah's base prompt vs an annotation-guideline prompt, plus 1, 3 or 10 similar training examples. Finds that the guideline prompt beats fine-tuned RoBERTa-large on two of three datasets for GPT-4 and GPT-4-Turbo, while few-shot gains are limited. | Closest **prompt-engineering** precedent on FOMC sentence sentiment. It varies prompt content and examples, not a systematic family of meaning-preserving cosmetic formats, and has no anchor or label-shift analysis. |
| **Mantion, Kianmanesh Rad, Morel, Faure & Schillaci (2024)**, SSRN 4769112, *Analysis and Mitigation of ChatGPT's Dovish Bias on Classifying Fedspeak* | Uses about 600 expert-labelled Fed-speech quotes for binary hawkish/dovish classification (neutral removed). Reports that requesting a numeric label and an explanation raises AUC by 0.18, and studies temperature, threshold shifting and fine-tuning. | Shows that small prompt changes can matter on Fedspeak, but with a binary expert dataset and selected prompt designs, not a systematic three-class format-robustness benchmark. |
| **Schlee, Lukassen & Weisser (2026)**, arXiv:2608.11753, *LabelFusion-TS: Fusing Large Language Models, Transformer Encoders, and Financial Time Series for Monetary-Policy Stance Classification* | FOMC sentence stance classification with a fixed Shah et al. prompt, fine-tuned RoBERTa, a prompted LLM and time-series transformers. Appendix B aligns released benchmark sentences back to source documents for publication dates: exact matches to per-document sentence files (1,203), then normalised containment matching in raw text (489), excluding ambiguous and unmatched sentences (1,692/2,312 = 73%). States that the release `year` column “disagrees with the date of the matched document for the large majority of sentences and is not used”. | Closest **source-alignment** precedent for Part B. It recovers document dates and excludes ambiguous/unmatched sentences; it does not measure how extraction changes downstream error, does not decompose missing vs flipped predictions, and does not sweep prompt formats. Its year-mismatch finding independently supports our all-years candidate-pool amendment (§7). |
| **Kanganis & Keith (2026)**, Findings of ACL 2026 (ACL Anthology 2026.findings-acl.32), *Op-Fed: Opinion, Stance, and Monetary Policy Annotations on FOMC Transcripts Using Active Learning* | Releases 1,044 human-annotated FOMC transcript sentences with context. Reports that 65% of instances require context beyond the sentence and that a top closed-weight LLM reaches 0.61 zero-shot stance accuracy against a 0.89 human baseline. | A new FOMC stance dataset and context-dependence result; no systematic prompt-format sweep and no raw HTML/PDF extraction-error attribution. Reinforces the context limitation in [`docs/LIMITATIONS.md`](LIMITATIONS.md). |
| **Jiménez-Preciado, Durán-Saldivar, Cruz-Aké & Venegas-Martínez (2025)**, *Mathematics* 13(20):3255, *Hawkish or Dovish? That Is the Question: Agentic Retrieval of FED Monetary Policy Report* | Agentic RAG pipeline with GPT-4o over 26 semiannual Monetary Policy Reports, with a four-part validation suite. Notes prompt/model sensitivity as a limitation. | Document-level central-bank stance, not sentence-level FOMC statement classification or a format-robustness study. |
| **Tang & Yang (2026)**, arXiv:2603.14313, *Mind the Shift: Decoding Monetary Policy Stance from FOMC Statements with Large Language Models* | Annotation-free representation-learning method for statement-level stance (Delta-Consistent Scoring) that also reports sentence-level hawkish-dovish classification and compares against LLM-as-judge baselines. | Adjacent FOMC stance methodology, not prompt-format robustness or raw-document extraction error attribution. |

**Defensible novelty statement for Part A:** “To our knowledge, based on the literature checked through 2026-12-18, finprompt is the first systematic measurement of prompt-format robustness for FOMC hawkish/dovish/neutral sentence classification, with per-factor effects, label-distribution shift, and a format-invariant fine-tuned anchor in the same harness.” Always keep “to our knowledge” and cite Sclar et al. and the finance precedents above; do not use an unqualified “first ever” claim.

## 6. Part B framing: what the prior work does and does not measure

### 6.1 FLaME: literal statements vs our inference

**Literal statements in FLaME (checked in the ACL Anthology PDF on 2026-12-18):**

- “In order to gather so many results from high-cost proprietary models, we conducted only zero-shot evaluations.”
- “Adaptation (i.e. model prompting techniques) are not covered within this paper...”
- “Our prompt tuning was done on Llama 3 8B for cost reasons. While this improved performance on that specific model, it may not fully generalize to others.”
- Its error analysis notes that some models “fail to replicate the exact label formatting”; for multiclass tasks, LMs “sometimes invent new labels or produce minor syntactic variations (balance-not-updated vs. balance_not_updated).”

**What is our inference, not a FLaME quote:** The phrase “evaluation on pre-processed items” does **not** appear in the FLaME paper. We infer that FLaME evaluates benchmark-ready, dataset-curated inputs and supplies preprocessing code; it does not reconstruct FOMC sentences from raw Federal Reserve documents or quantify the cost of doing so. Any statement about preprocessing in our docs or report must keep that distinction.

### 6.2 Trillion Dollar Words

Shah, Paturi & Chava (ACL 2023) document their own collection pipeline: fetching Fed pages, BeautifulSoup/Selenium/manual cleaning, regex cleaning, NLTK tokenisation, dictionary filtering, sampling, and contrast splitting at “but/however/even though/although/while/;”. They do **not** measure how much that extraction step costs downstream classifiers. Their `llm_prompt_test_labels/` outputs use one fixed prompt (§2).

### 6.3 LabelFusion-TS (2026)

LabelFusion-TS Appendix B recovers publication dates for 1,692 of 2,312 unique benchmark sentences (73%) by exact matching to per-document sentence files (1,203) and normalised containment matching in raw documents (489). It excludes sentences that match more than one document date and sentences that match no document. It also reports that the release `year` column disagrees with the matched document date for the large majority of sentences and is not used. That is a **source-date recovery procedure**, not an extraction-error audit: it drops unresolved cases instead of charging them as errors, and it does not compare clean-input vs extracted-input classifier error. We cite it as the closest Part B precedent and as independent evidence for our year-mismatch finding.

### 6.4 Other extraction and format-error precedents

BizBench (Krumdick et al., ACL 2024) and PIXIU/FLARE (Xie et al., 2023) document strict-match and output-format failures in financial evaluation. We do not claim that nobody studies extraction errors or format sensitivity. The specific gap finprompt targets is **raw Federal Reserve document to FOMC benchmark sentence extraction, measured as a decomposition of end-to-end classifier error**.

**Defensible Part B claim:** “Decompose end-to-end FOMC stance error into extraction error and model error, and publish the method and a reproducibility harness.” Do not claim to be first to study extraction errors in finance.

## 7. Connection to the Part B protocol amendment

Our Part B primary alignment uses an all-years candidate pool at τ = 0.90; same-year alignment is a diagnostic only (pre-run amendment of 2026-12-18, before any model inference; see [`docs/DESIGN.md`](DESIGN.md) §0 and [`configs/parser.yaml`](../configs/parser.yaml)). The reason is empirical: on our parsed corpus, only 34 of 476 aligned pairs share the dataset `year` and the matched source-document year; same-year alignment recovers 40/496 sentences (8.06%) vs 476/496 (95.97%) for all years. LabelFusion-TS independently reports the same release-year mismatch in Appendix B. Rows aligned across a different document year carry `year_fallback: true`.

## 8. Fresh W4 search (2026-12-18)

**Purpose:** complete the residual check required before launch: one fresh search for new arXiv, ACL Anthology, SSRN, Google Scholar-indexed or GitHub work on FOMC prompt-format robustness, prompt perturbation, or FOMC raw-document extraction attribution.

**Searches run:** indexed web and academic searches for FOMC prompt-format robustness, prompt sensitivity and perturbation; FOMC-RoBERTa, `llm_prompt_test_labels`, FLaME, Trillion Dollar Words and Zero is Not Hero Yet; FOMC raw Federal Reserve document extraction, benchmark provenance and missing-sentence attribution; targeted ACL Anthology, arXiv, SSRN and GitHub queries. Primary pages for the newly found papers were inspected on 2026-12-18.

**Result:** No paper or repository found in this search combines (a) a systematic meaning-preserving prompt-format robustness study on three-class FOMC sentence stance with (b) raw Federal Reserve document to benchmark extraction error attribution. The closest new works are listed in §5.2: Kawahara (2024) and Mantion et al. (2024) study prompt engineering on FOMC/Fedspeak but not a systematic format grid; LabelFusion-TS (2026) does sentence-to-source date alignment but not extraction-error attribution; Op-Fed (2026) releases a new contextual FOMC dataset; Jiménez-Preciado et al. (2025) and Tang & Yang (2026) are adjacent stance-measurement methods.

**Search limits:** Google Scholar results were noisy, and code that exists only in unindexed GitHub repositories may be missed. This is a negative search result, not proof that no overlapping work exists. **The gate decision PASS_BOTH stands.** The novelty statements above stay bounded by the search date and include “to our knowledge”.

## 9. What we will not claim

- **No “first prompt-sensitivity study in finance” and no unqualified “first ever”.** Sclar et al. (general prompt formatting), Gupta et al., Zhao et al., Lu & Huo, Aguda et al., Kawahara (2024) and Mantion et al. (2024) are prior work. Our claim is limited to systematic format robustness on FOMC sentence stance.
- **No “LLMs are bad” framing.** We measure the spread and error decomposition on this benchmark and model set; we do not make broad capability claims.
- **No causal market claims or investment advice.** We measure benchmark classification error, not returns or market reactions.
- **No misquotation of FLaME.** “Evaluation on pre-processed items” is our inference from FLaME's method; it is not a quote. FLaME's own statements are zero-shot scope, prompt/adaptation not covered, and prompt tuning on Llama 3 8B for cost reasons.
- **No claim that Trillion Dollar Words ignored extraction.** It documents its collection pipeline; it does not quantify the downstream classifier cost of rebuilding sentences.
- **No claim that our parser is the dataset authors' pipeline.** Extraction cost is measured for `fedparse-1.0` only.
- **No claim that the hosted FOMC-RoBERTa checkpoint reproduces the paper's reported number.** The model card lists no metrics; we report our measured accuracy for the pinned revision and cite the paper as context only. The anchor's zero spread is by construction (bare input, config ignored), not an empirical robustness result.
- **No claim that extraction errors are unstudied.** BizBench and PIXIU/FLARE document format and strict-match failures; the gap is raw Fed document to FOMC benchmark extraction on this task.

## 10. Attribution, licenses and sources

**License and attribution.** Code is MIT. The FOMC dataset (`gtfintechlab/fomc_communication`) and the `gtfintechlab/FOMC-RoBERTa` checkpoint are **CC BY-NC 4.0** (non-commercial, attribution required) and are **not redistributed**. Aggregate results are derived from the CC BY-NC dataset and model and are shared under CC BY-NC 4.0. This is independent research, not affiliated with or endorsed by Georgia Tech or the Financial Services Innovation Lab.

**All URLs checked 2026-12-18 (gate sources 2026-12-17 and 2026-12-18):**

- Gate source 1: `https://github.com/gtfintechlab/fomc-hawkish-dovish` → `llm_prompt_test_labels/` (24 CSVs), `code_model/chatgpt_api_run.py`, `data/master_files/`, `training_data/test-and-training/`
- Dataset: `https://huggingface.co/datasets/gtfintechlab/fomc_communication` (CC BY-NC 4.0; revision `6b0283f55f0005a6d38d49f271d795c21fccc1a3`)
- Anchor model: `https://huggingface.co/gtfintechlab/FOMC-RoBERTa` (gated manual; revision `1c0e40cc6f364fe60f92482ffa496f65647f4a34`; CC BY-NC 4.0)
- Shah, Paturi & Chava (2023), *Trillion Dollar Words: A New Financial Dataset, Task & Market Analysis*, ACL 2023: https://aclanthology.org/2023.acl-long.368/ · https://arxiv.org/abs/2305.07972 · DOI 10.18653/v1/2023.acl-long.368
- Shah & Chava (2023), *Zero is Not Hero Yet: Benchmarking Zero-Shot Performance of LLMs for Financial Tasks*: https://arxiv.org/abs/2305.16633 · SSRN 4458613
- Matlin, Okamoto, Pardawala, Yang & Chava (2025), *Financial Language Model Evaluation (FLaME)*: https://aclanthology.org/2025.findings-acl.1164/ · https://arxiv.org/abs/2506.15846 · https://github.com/gtfintechlab/FLaME
- Sclar, Choi, Tsvetkov & Suhr (2024), ICLR 2024: https://arxiv.org/abs/2310.11324 · https://proceedings.iclr.cc/paper_files/paper/2024/hash/6c0e99d736da621403018ca7b32b1a4d-Abstract-Conference.html
- Gupta, Sharma & Zhao (2024), EMNLP Industry: https://aclanthology.org/2024.emnlp-industry.88/ · https://arxiv.org/abs/2412.15386 · DOI 10.18653/v1/2024.emnlp-industry.88
- Zhao et al. (2024), NAACL Industry: https://aclanthology.org/2024.naacl-industry.23/ · DOI 10.18653/v1/2024.naacl-industry.23
- Lu & Huo (2025), FinNLP: https://aclanthology.org/2025.finnlp-1.15/ · https://arxiv.org/abs/2501.02237
- Aguda et al. (2024), LREC-COLING: https://aclanthology.org/2024.lrec-main.885/ · https://arxiv.org/abs/2403.18152
- Kawahara (2024), NLP2024 (ANLP): https://anlp.jp/proceedings/annual_meeting/2024/pdf_dir/C6-1.pdf
- Mantion, Kianmanesh Rad, Morel, Faure & Schillaci (2024), SSRN 4769112: https://ssrn.com/abstract=4769112 · DOI 10.2139/ssrn.4769112 · author-hosted PDF: https://www.artefact.com/files/cad2d63dbc03cc32c2f43c05dffcfc00.pdf
- Schlee, Lukassen & Weisser (2026), LabelFusion-TS: https://arxiv.org/abs/2608.11753 · https://arxiv.org/html/2608.11753v1
- Kanganis & Keith (2026), Op-Fed, Findings of ACL 2026: https://aclanthology.org/2026.findings-acl.32/ · DOI 10.18653/v1/2026.findings-acl.32
- Jiménez-Preciado, Durán-Saldivar, Cruz-Aké & Venegas-Martínez (2025), *Mathematics* 13(20):3255: https://www.mdpi.com/2227-7390/13/20/3255 · DOI 10.3390/math13203255
- Tang & Yang (2026), *Mind the Shift*: https://arxiv.org/abs/2603.14313
- Krumdick et al. (2024), BizBench, ACL 2024: https://aclanthology.org/2024.acl-long.452/ · https://arxiv.org/abs/2311.06602
- Xie et al. (2023), PIXIU: https://arxiv.org/abs/2306.05443

**How to cite finprompt:** see [`CITATION.cff`](../CITATION.cff). Please also cite the FOMC dataset paper (Shah, Paturi & Chava, 2023) and the anchor model card / *Zero is Not Hero Yet* (Shah & Chava, 2023) when using the dataset or anchor.
