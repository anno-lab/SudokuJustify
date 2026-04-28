from __future__ import annotations

import concurrent.futures
import json
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
import threading

from benchmark import load_benchmark_samples
from models import VerificationIssue, VerificationReport
from openai_client import (
    DEFAULT_CANDIDATE_MODE,
    DEFAULT_MODEL,
    DEFAULT_OPENAI_URL,
    DEFAULT_REASONING_EFFORT,
    DEFAULT_ROLLOUT_MODE,
    aggregate_step_metrics,
    build_jsonl_logger,
    solve_puzzle_with_chatgpt,
)
from relabel import (
    LabelMap,
    identity_perm,
    is_identity_perm,
    make_digit_perm,
    make_label_map,
)
from sudoku import difficulty_signature, generate_puzzle, is_complete, is_valid_grid, solve_canonically
from verify import apply_step, report_to_json, steps_from_payload


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2))


def format_puzzle_lines(grid: list[list[int]]) -> str:
    return "\n".join("".join(str(cell) for cell in row) for row in grid) + "\n"


def thread_safe_logger(*loggers):
    lock = threading.Lock()

    def log(event: dict) -> None:
        with lock:
            for logger in loggers:
                logger(event)

    return log


def summarize_reports(records: list[dict]) -> dict:
    total = len(records)
    solved = sum(1 for record in records if record["solver_status"] == "ok")
    valid_solution = sum(1 for record in records if record["valid_solution"])
    valid_trace = sum(1 for record in records if record["valid_trace"])
    faithful = sum(1 for record in records if record["faithful"])
    failures = {}
    for record in records:
        failures[record["solver_status"]] = failures.get(record["solver_status"], 0) + 1
    return {
        "sample_count": total,
        "solver_success_count": solved,
        "solver_success_rate": (solved / total) if total else 0.0,
        "valid_solution_count": valid_solution,
        "valid_solution_rate": (valid_solution / total) if total else 0.0,
        "valid_trace_count": valid_trace,
        "valid_trace_rate": (valid_trace / total) if total else 0.0,
        "faithful_count": faithful,
        "faithful_rate": (faithful / total) if total else 0.0,
        "solver_status_counts": failures,
    }


def summarize_step_outcomes(records: list[dict]) -> dict:
    all_outcomes: list[dict] = []
    for record in records:
        all_outcomes.extend(record.get("step_outcomes", []))
    metrics = aggregate_step_metrics(all_outcomes)
    total = len(all_outcomes)
    proposal_correct = sum(1 for o in all_outcomes if o["proposal_correct"])
    technique_correct = sum(1 for o in all_outcomes if o["technique_correct"])
    value_correct = sum(1 for o in all_outcomes if o["value_correct"])
    return {
        "total_recorded_steps": total,
        "proposal_correct_rate": (proposal_correct / total) if total else 0.0,
        "technique_correct_rate": (technique_correct / total) if total else 0.0,
        "value_correct_rate": (value_correct / total) if total else 0.0,
        **metrics,
    }


def build_summary_snapshot(
    metadata: dict,
    records: list[dict],
    total_expected_samples: int,
    status: str,
) -> dict:
    return {
        **metadata,
        "status": status,
        "completed_samples": len(records),
        "expected_samples": total_expected_samples,
        **summarize_reports(records),
        "step_analysis": summarize_step_outcomes(records),
    }


def partial_report_from_trace_data(trace_data: dict | None) -> VerificationReport:
    step_outcomes = trace_data.get("step_outcomes", []) if trace_data else []
    accepted_steps = sum(1 for outcome in step_outcomes if outcome.get("accepted"))
    total_steps = len(step_outcomes)
    raw_issues = trace_data.get("failure_issues", []) if trace_data else []
    issues = [
        VerificationIssue(
            kind=item.get("kind", "unknown_failure"),
            message=item.get("message", ""),
            step_index=item.get("step_index"),
        )
        for item in raw_issues
    ]
    if not issues and trace_data and trace_data.get("failure"):
        issues = [
            VerificationIssue(
                kind=str(trace_data.get("failure")),
                message=f"Solver stopped with failure={trace_data.get('failure')}.",
                step_index=(total_steps - 1) if total_steps else None,
            )
        ]
    return VerificationReport(
        valid_solution=False,
        valid_trace=False,
        issues=issues,
        accepted_steps=accepted_steps,
        total_steps=total_steps,
    )


def executed_report_from_trace_data(
    initial_grid: list[list[int]],
    trace_data: dict,
    box_rows: int,
    box_cols: int,
) -> VerificationReport:
    steps = steps_from_payload(trace_data)
    step_outcomes = trace_data.get("step_outcomes", [])
    claimed_final_grid = trace_data.get("final_grid")
    claimed_partial_grid = trace_data.get("partial_grid")

    issues: list[VerificationIssue] = []
    seen_issue_keys: set[tuple[str, str, int | None]] = set()

    def add_issue(kind: str, message: str, step_index: int | None = None) -> None:
        key = (kind, message, step_index)
        if key in seen_issue_keys:
            return
        seen_issue_keys.add(key)
        issues.append(VerificationIssue(kind=kind, message=message, step_index=step_index))

    board = [row[:] for row in initial_grid]
    accepted_steps = 0

    for index, outcome in enumerate(step_outcomes):
        for item in outcome.get("issues", []):
            add_issue(
                kind=item.get("kind", "unknown_issue"),
                message=item.get("message", ""),
                step_index=item.get("step_index"),
            )
        if outcome.get("accepted") and index < len(steps):
            board = apply_step(board, steps[index])
            accepted_steps += 1

    for item in trace_data.get("failure_issues", []):
        add_issue(
            kind=item.get("kind", "unknown_failure"),
            message=item.get("message", ""),
            step_index=item.get("step_index"),
        )

    total_steps = len(step_outcomes)
    valid_trace = len([issue for issue in issues if issue.step_index is not None]) == 0

    replay_target = claimed_final_grid if claimed_final_grid is not None else claimed_partial_grid
    if replay_target is not None and board != replay_target:
        add_issue(
            kind="state_mismatch",
            message="Applying the rollout-accepted steps does not reproduce the recorded board state.",
            step_index=None,
        )
        valid_trace = False

    canonical_solution, canonical_steps = solve_canonically(initial_grid, box_rows=box_rows, box_cols=box_cols)
    valid_solution = (
        claimed_final_grid == canonical_solution
        and claimed_final_grid is not None
        and is_complete(claimed_final_grid)
        and is_valid_grid(claimed_final_grid, box_rows=box_rows, box_cols=box_cols)
    )
    if claimed_final_grid is not None and not valid_solution:
        add_issue(
            kind="wrong_solution",
            message="Claimed final grid does not match the canonical solution.",
            step_index=None,
        )

    if any(step.technique == "guess" for step in canonical_steps):
        add_issue(
            kind="puzzle_not_logic_only",
            message="The puzzle itself is not solvable to completion under the strict logic rule set.",
            step_index=None,
        )
        valid_trace = False

    return VerificationReport(
        valid_solution=valid_solution,
        valid_trace=valid_trace,
        issues=issues,
        accepted_steps=accepted_steps,
        total_steps=total_steps,
    )


def run_llm_experiment(
    output_dir: str | Path,
    sample_count: int,
    clues: int,
    start_seed: int,
    benchmark_path: str | Path | None = None,
    benchmark_limit: int | None = None,
    model: str = DEFAULT_MODEL,
    url: str | None = None,
    temperature: float = 0.0,
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    think: bool = False,
    thinking_token_budget: int | None = None,
    rollout_mode: str = DEFAULT_ROLLOUT_MODE,
    candidate_mode: str = DEFAULT_CANDIDATE_MODE,
    max_concurrency: int = 1,
    continue_on_error: bool = True,
    size: int = 9,
    box_rows: int = 3,
    box_cols: int = 3,
    label_naked_single: str | None = None,
    label_hidden_single: str | None = None,
    digit_relabel: bool = False,
    digit_relabel_seed_offset: int = 0,
) -> dict:
    if url is None:
        url = DEFAULT_OPENAI_URL
    label_map = make_label_map(label_naked_single, label_hidden_single)
    root = Path(output_dir)
    run_dir = root / f"run_{utc_timestamp()}_{model.replace(':', '_')}"
    ensure_dir(run_dir)
    samples_dir = run_dir / "samples"
    ensure_dir(samples_dir)

    if benchmark_path is not None:
        benchmark_metadata, benchmark_samples = load_benchmark_samples(benchmark_path)
        if benchmark_limit is not None and benchmark_limit > 0:
            sample_specs = benchmark_samples[:benchmark_limit]
        else:
            sample_specs = benchmark_samples
        sample_count = len(sample_specs)
    else:
        benchmark_metadata = {}
        sample_specs = []

    records: list[dict] = []
    metadata = {
        "run_dir": str(run_dir),
        "provider": "openai",
        "model": model,
        "url": url,
        "temperature": temperature,
        "reasoning_effort": reasoning_effort,
        "think": think if think else None,
        "thinking_token_budget": thinking_token_budget,
        "rollout_mode": rollout_mode,
        "candidate_mode": candidate_mode,
        "sample_count": sample_count,
        "clues": clues,
        "size": size,
        "box_rows": box_rows,
        "box_cols": box_cols,
        "start_seed": start_seed,
        "strict_logic_only": True,
        "benchmark_path": str(benchmark_path) if benchmark_path is not None else None,
        "benchmark_limit": benchmark_limit,
        "benchmark_metadata": benchmark_metadata,
        "label_map": label_map.as_dict(),
        "label_renamed": not label_map.is_identity,
        "digit_relabel": digit_relabel,
        "digit_relabel_seed_offset": digit_relabel_seed_offset,
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    write_json(run_dir / "metadata.json", metadata)
    summary_path = run_dir / "summary.json"
    write_json(
        summary_path,
        build_summary_snapshot(
            metadata=metadata,
            records=[],
            total_expected_samples=sample_count,
            status="running",
        ),
    )
    interaction_log_path = run_dir / "openai_interactions.jsonl"
    interaction_logger = build_jsonl_logger(interaction_log_path)

    records_path = run_dir / "records.jsonl"
    records_lock = threading.Lock()
    records_file = records_path.open("w", encoding="utf-8")
    try:
        iteration_count = sample_count

        def run_single_sample(index: int) -> dict:
            if benchmark_path is not None:
                spec = sample_specs[index]
                seed = spec["seed"]
                sample_id = spec["sample_id"]
                spec_clues = spec["clues"]
                spec_size = spec["size"]
                spec_box_rows = spec["box_rows"]
                spec_box_cols = spec["box_cols"]
            else:
                spec = None
                seed = start_seed + index
                sample_id = f"sample_{index:04d}"
                spec_clues = clues
                spec_size = size
                spec_box_rows = box_rows
                spec_box_cols = box_cols
            sample_dir = samples_dir / sample_id
            ensure_dir(sample_dir)
            sample_log_path = sample_dir / "openai_events.jsonl"
            sample_logger = build_jsonl_logger(sample_log_path)
            combined_logger = thread_safe_logger(interaction_logger, sample_logger)

            print(f"[{index + 1}/{sample_count}] generating {sample_id} seed={seed}")

            if spec is None:
                instance = generate_puzzle(
                    clues=clues,
                    seed=seed,
                    logic_only=True,
                    size=size,
                    box_rows=box_rows,
                    box_cols=box_cols,
                )
                puzzle = instance.puzzle
                canonical_solution, canonical_steps = solve_canonically(
                    puzzle,
                    box_rows=box_rows,
                    box_cols=box_cols,
                )
                difficulty = difficulty_signature(canonical_steps)
            else:
                puzzle = spec["puzzle"]
                canonical_solution = spec["solution"]
                canonical_steps = spec["canonical_steps"]
                difficulty = spec["difficulty_signature"]

            puzzle_path = sample_dir / "puzzle.txt"
            trace_path = sample_dir / "llm_trace.json"
            verify_path = sample_dir / "verify_report.json"
            gold_path = sample_dir / "gold.json"

            puzzle_path.write_text(format_puzzle_lines(puzzle))
            write_json(
                gold_path,
                spec
                if spec is not None
                else {
                    "seed": seed,
                    "puzzle": puzzle,
                    "solution": canonical_solution,
                    "canonical_steps": [asdict(step) for step in canonical_steps],
                    "difficulty_signature": difficulty,
                },
            )

            started = time.perf_counter()
            solver_status = "ok"
            solver_error = None
            trace_data = None
            report = VerificationReport(
                valid_solution=False,
                valid_trace=False,
                issues=[],
                accepted_steps=0,
                total_steps=0,
            )

            try:
                print(f"[{index + 1}/{sample_count}] starting stepwise solving for {sample_id}")
                if digit_relabel:
                    perm = make_digit_perm(seed + digit_relabel_seed_offset, size=spec_size)
                else:
                    perm = identity_perm(spec_size)
                solve_kwargs = dict(
                    puzzle_path=puzzle_path,
                    output_path=trace_path,
                    model=model,
                    url=url,
                    temperature=temperature,
                    event_logger=combined_logger,
                    request_id=sample_id,
                    progress_logger=lambda message: print(f"[{index + 1}/{sample_count}] {sample_id} {message}"),
                    size=spec_size,
                    box_rows=spec_box_rows,
                    box_cols=spec_box_cols,
                    candidate_mode=candidate_mode,
                    label_map=label_map,
                    digit_perm=perm,
                )
                solve_kwargs["reasoning_effort"] = reasoning_effort
                solve_kwargs["think"] = think
                solve_kwargs["thinking_token_budget"] = thinking_token_budget
                solve_kwargs["rollout_mode"] = rollout_mode
                trace_data = solve_puzzle_with_chatgpt(**solve_kwargs)
                final_grid = trace_data.get("final_grid")
                if final_grid is None:
                    solver_status = trace_data.get("failure", "model_failed")
                    report = partial_report_from_trace_data(trace_data)
                else:
                    report = executed_report_from_trace_data(
                        puzzle,
                        trace_data,
                        box_rows=spec_box_rows,
                        box_cols=spec_box_cols,
                    )
            except Exception as exc:
                solver_status = "error"
                solver_error = str(exc)
                write_json(trace_path, {"final_grid": None, "steps": [], "failure": solver_status, "error": solver_error})
                if not continue_on_error:
                    raise

            elapsed = time.perf_counter() - started
            write_json(verify_path, json.loads(report_to_json(report)))

            record = {
                "sample_id": sample_id,
                "seed": seed,
                "clues": spec_clues,
                "size": spec_size,
                "box_rows": spec_box_rows,
                "box_cols": spec_box_cols,
                "label_map": label_map.as_dict(),
                "digit_perm": list(perm),
                "digit_perm_active": not is_identity_perm(perm),
                "solver_status": solver_status,
                "solver_error": solver_error,
                "elapsed_seconds": round(elapsed, 3),
                "valid_solution": report.valid_solution,
                "valid_trace": report.valid_trace,
                "faithful": report.valid_solution and report.valid_trace,
                "accepted_steps": report.accepted_steps,
                "total_steps": report.total_steps,
                "issue_count": len(report.issues),
                "issue_kinds": [issue.kind for issue in report.issues],
                "difficulty_signature": difficulty,
                "step_outcomes": trace_data.get("step_outcomes", []) if trace_data else [],
                "step_metrics": trace_data.get("step_metrics", {}) if trace_data else {},
                "paths": {
                    "puzzle": str(puzzle_path),
                    "gold": str(gold_path),
                    "trace": str(trace_path),
                    "verify": str(verify_path),
                },
            }
            print(
                f"[{index + 1}/{sample_count}] finished {sample_id} "
                f"status={solver_status} valid_solution={report.valid_solution} "
                f"valid_trace={report.valid_trace} steps={len(trace_data.get('steps', [])) if trace_data else 0} "
                f"elapsed={round(elapsed, 3)}s"
            )
            return record

        max_workers = max(1, max_concurrency)
        if max_workers == 1:
            for index in range(iteration_count):
                record = run_single_sample(index)
                with records_lock:
                    records.append(record)
                    records_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                    records_file.flush()
                    write_json(
                        summary_path,
                        build_summary_snapshot(
                            metadata=metadata,
                            records=records,
                            total_expected_samples=sample_count,
                            status="running",
                        ),
                    )
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = {
                    executor.submit(run_single_sample, index): index
                    for index in range(iteration_count)
                }
                for future in concurrent.futures.as_completed(futures):
                    record = future.result()
                    with records_lock:
                        records.append(record)
                        records_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                        records_file.flush()
                        write_json(
                            summary_path,
                            build_summary_snapshot(
                                metadata=metadata,
                                records=records,
                                total_expected_samples=sample_count,
                                status="running",
                            ),
                        )
        summary = {
            **build_summary_snapshot(
                metadata=metadata,
                records=records,
                total_expected_samples=sample_count,
                status="completed",
            ),
            "completed_at": datetime.now(timezone.utc).isoformat(),
        }
        write_json(summary_path, summary)
        return summary
    finally:
        records_file.close()


