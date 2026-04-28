from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from benchmark import build_benchmark_dataset
from experiment import run_llm_experiment
from openai_client import (
    DEFAULT_CANDIDATE_MODE,
    DEFAULT_MODEL as DEFAULT_OPENAI_MODEL,
    DEFAULT_OPENAI_URL,
    DEFAULT_REASONING_EFFORT,
    DEFAULT_ROLLOUT_MODE,
    build_jsonl_logger,
    solve_puzzle_with_chatgpt,
)
from relabel import identity_perm, make_digit_perm, make_label_map
from sudoku import (
    DEFAULT_BOX_COLS,
    DEFAULT_BOX_ROWS,
    DEFAULT_SIZE,
    difficulty_signature,
    format_grid,
    generate_puzzle,
    solve_canonically,
)
from verify import parse_grid, parse_trace_payload, report_to_json, verify_trace

DEFAULT_EXPERIMENT_DIR = "experiments"
DEFAULT_BENCHMARK_DIR = "benchmark"
DEFAULT_TRACE_PATH = "outputs/llm_trace.json"
DEFAULT_INTERACTION_LOG_PATH = "outputs/llm_interactions.jsonl"
DEFAULT_CLUES = 30


def cmd_generate(args: argparse.Namespace) -> int:
    instance = generate_puzzle(
        clues=args.clues,
        seed=args.seed,
        logic_only=not args.allow_guess,
        size=args.size,
        box_rows=args.box_rows,
        box_cols=args.box_cols,
    )
    solved, steps = solve_canonically(
        instance.puzzle, box_rows=args.box_rows, box_cols=args.box_cols
    )
    payload = {
        "seed": args.seed,
        "clues": args.clues,
        "size": args.size,
        "box_rows": args.box_rows,
        "box_cols": args.box_cols,
        "logic_only": not args.allow_guess,
        "puzzle": instance.puzzle,
        "solution": instance.solution,
        "canonical_steps": [asdict(step) for step in steps],
        "difficulty_signature": difficulty_signature(steps),
    }
    if args.output:
        Path(args.output).write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print("Puzzle:")
        print(format_grid(instance.puzzle))
        print("\nSolution:")
        print(format_grid(solved))
        print("\nDifficulty:", difficulty_signature(steps))
    return 0


def cmd_build_benchmark(args: argparse.Namespace) -> int:
    if args.train_count + args.dev_count + args.test_count <= 0:
        raise SystemExit("at least one of --train-count/--dev-count/--test-count must be positive")
    metadata = build_benchmark_dataset(
        output_dir=args.output_dir,
        dataset_id=args.dataset_id,
        train_count=args.train_count,
        dev_count=args.dev_count,
        test_count=args.test_count,
        clues=args.clues,
        start_seed=args.start_seed,
        size=args.size,
        box_rows=args.box_rows,
        box_cols=args.box_cols,
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    puzzle = parse_grid(Path(args.puzzle).read_text(), size=args.size)
    final_grid, steps = parse_trace_payload(Path(args.trace))
    report = verify_trace(
        puzzle, final_grid, steps, box_rows=args.box_rows, box_cols=args.box_cols
    )
    print(report_to_json(report))
    return 0 if report.valid_solution and report.valid_trace else 1


def cmd_solve_llm(args: argparse.Namespace) -> int:
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    interaction_log_path = Path(args.log)
    interaction_logger = build_jsonl_logger(interaction_log_path)
    print(f"Requesting model={args.model} puzzle={args.puzzle}")
    label_map = make_label_map(args.rename_naked_single, args.rename_hidden_single)
    if args.digit_relabel:
        digit_perm = make_digit_perm(args.digit_relabel_seed, size=args.size)
    else:
        digit_perm = identity_perm(args.size)
    solve_kwargs = dict(
        puzzle_path=args.puzzle,
        output_path=output_path,
        model=args.model,
        url=args.url,
        temperature=args.temperature,
        rollout_mode=args.rollout_mode,
        candidate_mode=args.candidate_mode,
        event_logger=interaction_logger,
        request_id=output_path.stem,
        progress_logger=print,
        size=args.size,
        box_rows=args.box_rows,
        box_cols=args.box_cols,
        label_map=label_map,
        digit_perm=digit_perm,
    )
    solve_kwargs["reasoning_effort"] = args.reasoning_effort
    solve_kwargs["think"] = args.think
    solve_kwargs["thinking_token_budget"] = args.thinking_token_budget
    data = solve_puzzle_with_chatgpt(**solve_kwargs)
    print(f"Wrote trace to {output_path}")
    print(f"Wrote interaction log to {interaction_log_path}")
    print(json.dumps(data, ensure_ascii=False, indent=2))
    return 0


def cmd_experiment_llm(args: argparse.Namespace) -> int:
    if args.benchmark is None and args.sample_count <= 0:
        raise SystemExit("pass --benchmark or set --sample-count to a positive integer")
    summary = run_llm_experiment(
        output_dir=args.output_dir,
        sample_count=args.sample_count,
        clues=args.clues,
        start_seed=args.start_seed,
        benchmark_path=args.benchmark,
        benchmark_limit=args.benchmark_limit,
        model=args.model,
        url=args.url,
        temperature=args.temperature,
        reasoning_effort=args.reasoning_effort,
        think=args.think,
        thinking_token_budget=args.thinking_token_budget,
        rollout_mode=args.rollout_mode,
        candidate_mode=args.candidate_mode,
        max_concurrency=args.max_concurrency,
        continue_on_error=not args.fail_fast,
        size=args.size,
        box_rows=args.box_rows,
        box_cols=args.box_cols,
        label_naked_single=args.rename_naked_single,
        label_hidden_single=args.rename_hidden_single,
        digit_relabel=args.digit_relabel,
        digit_relabel_seed_offset=args.digit_relabel_seed_offset,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def cmd_solve_chatgpt(args: argparse.Namespace) -> int:
    return cmd_solve_llm(args)


def cmd_experiment_chatgpt(args: argparse.Namespace) -> int:
    return cmd_experiment_llm(args)


def add_common_solve_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--puzzle", required=True, help="Path to an NxN puzzle text file")
    parser.add_argument(
        "--output",
        default=DEFAULT_TRACE_PATH,
        help="Path to write the model JSON trace",
    )
    parser.add_argument(
        "--log",
        default=DEFAULT_INTERACTION_LOG_PATH,
        help="Path to write API interaction logs",
    )
    parser.add_argument("--model", default=DEFAULT_OPENAI_MODEL)
    parser.add_argument("--url", default=DEFAULT_OPENAI_URL)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--think",
        action="store_true",
        default=False,
        help="Enable thinking mode for local OpenAI-compatible backends when supported.",
    )
    parser.add_argument(
        "--reasoning-effort",
        default=DEFAULT_REASONING_EFFORT,
        choices=["none", "minimal", "low", "medium", "high", "xhigh"],
    )
    parser.add_argument(
        "--thinking-token-budget",
        type=int,
        default=None,
        help="Per-request reasoning token cap for local OpenAI-compatible reasoning backends such as vLLM Qwen3/Qwen3.5.",
    )
    parser.add_argument(
        "--rollout-mode",
        default=DEFAULT_ROLLOUT_MODE,
        choices=["strict", "lenient-value"],
    )
    parser.add_argument(
        "--candidate-mode",
        default=DEFAULT_CANDIDATE_MODE,
        choices=["model", "oracle"],
    )
    parser.add_argument("--size", type=int, default=DEFAULT_SIZE)
    parser.add_argument("--box-rows", type=int, default=DEFAULT_BOX_ROWS)
    parser.add_argument("--box-cols", type=int, default=DEFAULT_BOX_COLS)
    parser.add_argument(
        "--rename-naked-single",
        default=None,
        help="Display label substituted for 'naked_single' in prompts (control experiment).",
    )
    parser.add_argument(
        "--rename-hidden-single",
        default=None,
        help="Display label substituted for 'hidden_single' in prompts (control experiment).",
    )
    parser.add_argument(
        "--digit-relabel",
        action="store_true",
        help="Apply a digit permutation to the board sent to the model. "
             "Verification stays in canonical space.",
    )
    parser.add_argument(
        "--digit-relabel-seed",
        type=int,
        default=0,
        help="Seed used to derive the digit permutation when --digit-relabel is set.",
    )


def add_common_experiment_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_EXPERIMENT_DIR,
        help="Directory to store experiment logs",
    )
    parser.add_argument(
        "--benchmark",
        default=None,
        help="Path to a frozen benchmark jsonl file or benchmark directory",
    )
    parser.add_argument(
        "--benchmark-limit",
        type=int,
        default=None,
        help="Only run the first N samples from the benchmark",
    )
    parser.add_argument(
        "--sample-count",
        type=int,
        default=0,
        help="Number of Sudoku instances to run",
    )
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=1,
        help="Number of samples to evaluate in parallel",
    )
    parser.add_argument("--clues", type=int, default=DEFAULT_CLUES)
    parser.add_argument("--start-seed", type=int, default=0)
    parser.add_argument("--size", type=int, default=DEFAULT_SIZE)
    parser.add_argument("--box-rows", type=int, default=DEFAULT_BOX_ROWS)
    parser.add_argument("--box-cols", type=int, default=DEFAULT_BOX_COLS)
    parser.add_argument("--model", default=DEFAULT_OPENAI_MODEL)
    parser.add_argument("--url", default=DEFAULT_OPENAI_URL)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--think",
        action="store_true",
        default=False,
        help="Enable thinking mode for local OpenAI-compatible backends when supported.",
    )
    parser.add_argument(
        "--reasoning-effort",
        default=DEFAULT_REASONING_EFFORT,
        choices=["none", "minimal", "low", "medium", "high", "xhigh"],
    )
    parser.add_argument(
        "--thinking-token-budget",
        type=int,
        default=None,
        help="Per-request reasoning token cap for local OpenAI-compatible reasoning backends such as vLLM Qwen3/Qwen3.5.",
    )
    parser.add_argument(
        "--rollout-mode",
        default=DEFAULT_ROLLOUT_MODE,
        choices=["strict", "lenient-value"],
    )
    parser.add_argument(
        "--candidate-mode",
        default=DEFAULT_CANDIDATE_MODE,
        choices=["model", "oracle"],
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop immediately on the first solver error",
    )
    parser.add_argument(
        "--rename-naked-single",
        default=None,
        help="Display label substituted for 'naked_single' in prompts (control experiment).",
    )
    parser.add_argument(
        "--rename-hidden-single",
        default=None,
        help="Display label substituted for 'hidden_single' in prompts (control experiment).",
    )
    parser.add_argument(
        "--digit-relabel",
        action="store_true",
        help="Apply a per-puzzle digit permutation derived from each puzzle's seed. "
             "Verification stays in canonical space.",
    )
    parser.add_argument(
        "--digit-relabel-seed-offset",
        type=int,
        default=0,
        help="Offset added to each puzzle seed when deriving the digit permutation. "
             "Use to obtain an independent permutation family for repeated runs.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sudoku reasoning verification toolkit"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    generate = sub.add_parser(
        "generate", help="Generate a Sudoku instance and canonical trace"
    )
    generate.add_argument("--clues", type=int, default=DEFAULT_CLUES)
    generate.add_argument("--seed", type=int, default=None)
    generate.add_argument("--size", type=int, default=DEFAULT_SIZE)
    generate.add_argument("--box-rows", type=int, default=DEFAULT_BOX_ROWS)
    generate.add_argument("--box-cols", type=int, default=DEFAULT_BOX_COLS)
    generate.add_argument(
        "--allow-guess",
        action="store_true",
        help="Allow puzzles that require unsupported steps",
    )
    generate.add_argument("--output", type=str, default=None)
    generate.set_defaults(func=cmd_generate)

    build_benchmark = sub.add_parser(
        "build-benchmark", help="Freeze a benchmark dataset for reproducible experiments"
    )
    build_benchmark.add_argument("--output-dir", default=DEFAULT_BENCHMARK_DIR)
    build_benchmark.add_argument("--dataset-id", default="v1")
    build_benchmark.add_argument("--train-count", type=int, default=0)
    build_benchmark.add_argument("--dev-count", type=int, default=0)
    build_benchmark.add_argument("--test-count", type=int, default=200)
    build_benchmark.add_argument("--clues", type=int, default=DEFAULT_CLUES)
    build_benchmark.add_argument("--start-seed", type=int, default=0)
    build_benchmark.add_argument("--size", type=int, default=DEFAULT_SIZE)
    build_benchmark.add_argument("--box-rows", type=int, default=DEFAULT_BOX_ROWS)
    build_benchmark.add_argument("--box-cols", type=int, default=DEFAULT_BOX_COLS)
    build_benchmark.set_defaults(func=cmd_build_benchmark)

    verify = sub.add_parser("verify", help="Verify an LLM trace against a puzzle")
    verify.add_argument(
        "--puzzle", required=True, help="Path to an NxN puzzle text file"
    )
    verify.add_argument("--trace", required=True, help="Path to the JSON trace payload")
    verify.add_argument("--size", type=int, default=DEFAULT_SIZE)
    verify.add_argument("--box-rows", type=int, default=DEFAULT_BOX_ROWS)
    verify.add_argument("--box-cols", type=int, default=DEFAULT_BOX_COLS)
    verify.set_defaults(func=cmd_verify)

    solve_llm = sub.add_parser("solve-llm", help="Solve a puzzle with an OpenAI-compatible API")
    add_common_solve_args(solve_llm)
    solve_llm.set_defaults(func=cmd_solve_llm)

    solve_chatgpt = sub.add_parser("solve-chatgpt", help="Solve a puzzle with the OpenAI API")
    add_common_solve_args(solve_chatgpt)
    solve_chatgpt.set_defaults(
        func=cmd_solve_chatgpt,
        model=DEFAULT_OPENAI_MODEL,
        url=DEFAULT_OPENAI_URL,
    )

    experiment = sub.add_parser("experiment-llm", help="Run a logged batch experiment with an OpenAI-compatible API")
    add_common_experiment_args(experiment)
    experiment.set_defaults(func=cmd_experiment_llm)

    experiment_chatgpt = sub.add_parser("experiment-chatgpt", help="Run a logged batch experiment with the OpenAI API")
    add_common_experiment_args(experiment_chatgpt)
    experiment_chatgpt.set_defaults(
        func=cmd_experiment_chatgpt,
        model=DEFAULT_OPENAI_MODEL,
        url=DEFAULT_OPENAI_URL,
    )

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
