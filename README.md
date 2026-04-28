# Sudoku Verify Artifact

This artifact releases the code needed to inspect and reproduce the paper's evaluation design:

- Sudoku generation and canonical symbolic solving.
- Frozen benchmark loading and generation.
- Stepwise trace verification for `naked_single` and `hidden_single`.
- Provider-backed model evaluation through the OpenAI Responses API or an OpenAI-compatible endpoint.
- Relabeling controls for technique names and digit identities.
- Balanced HS/NS probe code.
- Analysis scripts for regenerating paper diagnostics from completed runs.

Raw full-run experiment directories, provider interaction logs, and precomputed aggregate result files are not included in this compact release. The benchmark loader, balanced probe, and analysis scripts are included so these outputs can be regenerated against the frozen splits.

## Dataset

The canonical dataset host is Hugging Face:

`https://huggingface.co/datasets/anon-lab/SudokuJustify`

If the benchmark files are not already present locally, download them from Hugging Face and place them under `benchmark/` so that paths such as `benchmark/v1/test.jsonl` and `benchmark/v1_balanced_attribution/test.jsonl` are available.

One convenient option is:

```bash
git clone https://huggingface.co/datasets/anon-lab/SudokuJustify benchmark
```

## Contents

```text
src/                      Benchmark, verifier, model runner, relabeling, and balanced probe code
benchmark/                Local benchmark directory expected by the CLI
scripts/analysis/         Paper-analysis scripts for completed runs
```

## Installation

From this directory:

```bash
python -m pip install -e .
```

No non-standard Python dependency is required for the symbolic benchmark and verifier. Provider-backed runs use the OpenAI Responses API or an OpenAI-compatible endpoint.

If the review environment does not have a Python build backend installed, the code can also be run without installation:

```bash
PYTHONPATH=src python -m cli --help
```

## Reproduction

### Build the benchmark

```bash
sudoku-verify build-benchmark \
  --output-dir benchmark \
  --dataset-id v1_rebuilt \
  --test-count 200 \
  --clues 30 \
  --start-seed 0
```

The commands below assume the frozen splits are available locally under `benchmark/`, either because they are bundled with the artifact or because they were downloaded from Hugging Face.

### GPT-5.4-mini (OpenAI API)

```bash
export OPENAI_API_KEY=...
sudoku-verify experiment-llm \
  --benchmark benchmark/v1/test.jsonl \
  --benchmark-limit 200 \
  --model gpt-5.4-mini \
  --url https://api.openai.com/v1/responses \
  --candidate-mode oracle \
  --rollout-mode lenient-value \
  --max-concurrency 5 \
  --output-dir experiments/gpt-5.4-mini
```

### GPT-5.4-mini with thinking mode enabled (OpenAI API)

```bash
export OPENAI_API_KEY=...
sudoku-verify experiment-llm \
  --benchmark benchmark/v1/test.jsonl \
  --benchmark-limit 200 \
  --model gpt-5.4-mini \
  --url https://api.openai.com/v1/responses \
  --reasoning-effort high \
  --candidate-mode oracle \
  --rollout-mode lenient-value \
  --max-concurrency 5 \
  --output-dir experiments/gpt-5.4-mini-think
```

### GPT-5.4 (OpenAI API)

```bash
export OPENAI_API_KEY=...
sudoku-verify experiment-llm \
  --benchmark benchmark/v1/test.jsonl \
  --benchmark-limit 200 \
  --model gpt-5.4 \
  --url https://api.openai.com/v1/responses \
  --candidate-mode oracle \
  --rollout-mode lenient-value \
  --max-concurrency 5 \
  --output-dir experiments/gpt-5.4
```

### Qwen3.5-27B via vLLM

Start a vLLM server, then:

```bash
sudoku-verify experiment-llm \
  --benchmark benchmark/v1/test.jsonl \
  --benchmark-limit 200 \
  --model Qwen/Qwen3.5-27B \
  --url http://HOST:PORT/v1/responses \
  --candidate-mode oracle \
  --rollout-mode lenient-value \
  --max-concurrency 5 \
  --output-dir experiments/qwen3.5-27b
```

With thinking mode enabled:

```bash
sudoku-verify experiment-llm \
  --benchmark benchmark/v1/test.jsonl \
  --benchmark-limit 200 \
  --model Qwen/Qwen3.5-27B \
  --url http://HOST:PORT/v1/responses \
  --think \
  --thinking-token-budget 256 \
  --candidate-mode oracle \
  --rollout-mode lenient-value \
  --max-concurrency 5 \
  --output-dir experiments/qwen3.5-27b-think
```

### Balanced HS/NS attribution probe — GPT-5.4-mini

```bash
sudoku-balanced-probe run \
  --dataset benchmark/v1_balanced_attribution/test.jsonl \
  --model gpt-5.4-mini \
  --url https://api.openai.com/v1/responses \
  --output outputs/balanced_probe_gpt.json
```

## Reproducing Paper Diagnostics

The scripts in `scripts/analysis/` operate on completed experiment run directories that contain `records.jsonl`, `summary.json`, and per-sample verification artifacts.

Examples:

```bash
python scripts/analysis/bootstrap_metrics.py \
  experiments/gpt-5.4-mini \
  --iterations 200 \
  --seed 0 \
  --output-json outputs/bootstrap.json \
  --output-md outputs/bootstrap.md
```

```bash
python scripts/analysis/review_diagnostics.py \
  experiments/gpt-5.4-mini \
  --output-json outputs/diagnostics.json \
  --output-md outputs/diagnostics.md
```

## Expected Scope

The artifact is intended to support:

- verifying that each benchmark record has a canonical Sudoku solution and symbolic trace;
- checking the verifier's behavior on valid and invalid traces;
- rerunning evaluation slices;
- inspecting the relabeling and balanced probe controls that support the paper's analysis.

It is not intended to include every raw exploratory run or provider event log.
