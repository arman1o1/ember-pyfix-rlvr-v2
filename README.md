language:

* en
  license: apache-2.0
  task_categories:

* text-generation
  tags:

* rlvr

* grpo

* sft

* dpo

* python

* multi-file

* code-repair

* synthetic

* verifiable-rewards

* muse-ember-1.1
  pretty_name: Ember PyFix RLVR v2
  size_categories:

* n<1K

# Ember PyFix RLVR v2 (`ember-pyfix-rlvr-v2`)

A **100% deterministically verified** single-file and multi-file Python bug-fixing dataset for **RLVR / GRPO**, **SFT**, and **DPO**, synthesized using Meta's **Muse Ember 1.1** (`muse-ember-1.1`) and independently re-verified via isolated `pytest` execution, AST static safety checks, and `ruff` linting.

Every environment uses **pure Python 3.10+ standard library** (zero third-party dependencies, zero file/network I/O, zero `subprocess`/`eval`/`exec`), making it fast and safe to run inside CPU-only RLVR reward sandboxes.

## Verified Dataset Summary

| Metric | Value | 
| ----- | ----- | 
| Generator Model | `muse-ember-1.1` (Meta Model API `/v1/responses`) | 
| Total Verified Problems | **530** (**418** multi-file + **112** single-file) | 
| Difficulty Split | **275 `hard`**, **255 `medium`** | 
| Total Verified `pytest` Unit Tests | **4,929** (avg. **9.30** tests/problem) | 
| Independent Audit (`buggy` fails, `ref` passes 100%, `SFT` passes 100%) | **530 / 530 (100%)** | 
| Verified SFT Rows (`ember_pyfix_sft_v2.jsonl`) | **530** | 
| Verified DPO Preference Pairs (`ember_pyfix_dpo_v2.jsonl`) | **192** (183 verified hard-negative partial-fix pairs + 9 natural on-policy failure pairs) | 
| Rollouts Evaluated | **831** (**98.07%** pass rate) | 
| Verified Tokens Processed | **8,420,414** total (1,890,471 input / 6,529,943 output / 2,757,531 reasoning) | 

## Architecture & Domain Coverage

* **Multi-File Systems (`418` problems across 12 domains):** `distributed_systems_consensus` (38), `storage_engines_indexing` (38), `data_pipelines_streaming` (37), `finance_accounting_billing` (37), `databases_query_execution` (36), `ml_training_inference_systems` (36), `concurrency_async_schedulers` (35), `devtools_vcs_build_systems` (34), `networking_protocols_http` (33), `scientific_geometry_simulation` (33), `security_auth_policy` (33), `compilers_interpreters_ast` (28).

* **Single-File Core (`112` problems across 10 domains):** `algorithms_dp_graphs` (12), `concurrency_rate_limiting` (12), `ml_post_training_infra` (12), `streaming_etl_pipelines` (12), `data_structures` (11), `numerical_finance_datetime` (11), `parsing_serialization` (11), `query_ast_rules` (11), `security_validation` (11), `text_diff_tokenization` (9).

## Files Included

* `ember_pyfix_rlvr_v2.parquet` / `ember_pyfix_rlvr_v2.jsonl`: All **530** unified RLVR environments (`arch_type`, `files_buggy`, `files_reference`, `test_code`, `problem_statement`, `bug_report`, `prompt_messages`, `rollouts`).

* `ember_pyfix_sft_v2.jsonl`: **530** OpenAI/TRL `messages` rows where every assistant completion passes 100% of hidden `pytest` tests.

* `ember_pyfix_dpo_v2.jsonl`: **192** TRL `DPOTrainer` preference pairs (`prompt`, `chosen`, `rejected`, `pair_type`, `chosen_tests_passed`, `rejected_tests_passed`, `total_tests`) where every `chosen` solution passes 100% of hidden tests and every `rejected` solution is syntactically valid but deterministically fails at least 1 hidden test.

* `dataset_stats_v2.json`: Full generation telemetry, yield, rejection breakdown, and token totals.

* `build_ember_rlvr_v2.py` & `seeds_v2.py`: Resumable async multi-file generator and 490-seed curriculum (reads `MODEL_API_KEY` from environment).

## Quickstart with Hugging Face `datasets` & TRL

```
from datasets import load_dataset

# 1. RLVR / GRPOTrainer environments
rlvr = load_dataset("parquet", data_files="ember_pyfix_rlvr_v2.parquet", split="train")
print(len(rlvr), rlvr[0]["arch_type"], rlvr[0]["total_tests"])

# 2. SFTTrainer split (530 verified passing completions)
sft = load_dataset("json", data_files="ember_pyfix_sft_v2.jsonl", split="train")

# 3. DPOTrainer split (192 execution-verified chosen/rejected pairs)
dpo = load_dataset("json", data_files="ember_pyfix_dpo_v2.jsonl", split="train")

```