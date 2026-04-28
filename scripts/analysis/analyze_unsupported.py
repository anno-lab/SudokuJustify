from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from sudoku import format_grid, next_logical_step  # noqa: E402


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def find_event_log(sample_dir: Path) -> Path | None:
    for name in ("openai_events.jsonl",):
        candidate = sample_dir / name
        if candidate.exists():
            return candidate
    return None


def classify_phase(sample_dir: Path) -> tuple[str | None, str | None]:
    event_log = find_event_log(sample_dir)
    if event_log is None:
        return None, None

    last_finished: dict | None = None
    for event in read_jsonl(event_log):
        if event.get("event") == "request_finished":
            last_finished = event

    if last_finished is None:
        return None, None

    phase = last_finished.get("phase")
    response_text = last_finished.get("response_text")
    return phase, response_text


def format_step(step) -> dict:
    if step is None:
        return {}
    return {
        "technique": step.technique,
        "row": step.row,
        "col": step.col,
        "value": step.value,
        "candidates": step.candidates,
        "unit_type": step.unit_type,
        "unit_index": step.unit_index,
    }


def analyze_run(run_dir: Path, example_limit: int) -> dict:
    metadata_path = run_dir / "metadata.json"
    records_path = run_dir / "records.jsonl"
    if not metadata_path.exists():
        raise FileNotFoundError(f"missing metadata.json in {run_dir}")
    if not records_path.exists():
        raise FileNotFoundError(f"missing records.jsonl in {run_dir}")

    metadata = read_json(metadata_path)
    records = read_jsonl(records_path)

    unsupported_records = [record for record in records if record.get("solver_status") == "unsupported"]
    phase_counts: Counter[str] = Counter()
    truth_counts: Counter[str] = Counter()
    examples: list[dict] = []

    for record in unsupported_records:
        trace_path = ROOT / record["paths"]["trace"]
        trace = read_json(trace_path)
        partial_grid = trace.get("partial_grid")
        if partial_grid is None:
            continue

        next_step = next_logical_step(
            partial_grid,
            box_rows=record.get("box_rows"),
            box_cols=record.get("box_cols"),
        )
        truth_label = "correct_unsupported" if next_step is None else "false_unsupported"
        truth_counts[truth_label] += 1

        sample_dir = trace_path.parent
        phase, response_text = classify_phase(sample_dir)
        phase_counts[phase or "unknown"] += 1

        if len(examples) < example_limit:
            examples.append(
                {
                    "sample_id": record["sample_id"],
                    "phase": phase,
                    "truth_label": truth_label,
                    "accepted_steps": record.get("accepted_steps"),
                    "total_steps": record.get("total_steps"),
                    "response_text": response_text,
                    "next_logical_step": format_step(next_step),
                    "board": format_grid(partial_grid),
                }
            )

    total = len(unsupported_records)
    return {
        "run_dir": str(run_dir),
        "provider": metadata.get("provider"),
        "model": metadata.get("model"),
        "candidate_mode": metadata.get("candidate_mode"),
        "rollout_mode": metadata.get("rollout_mode"),
        "think": metadata.get("think"),
        "sample_count": len(records),
        "unsupported_total": total,
        "correct_unsupported_count": truth_counts.get("correct_unsupported", 0),
        "false_unsupported_count": truth_counts.get("false_unsupported", 0),
        "correct_unsupported_rate": (truth_counts.get("correct_unsupported", 0) / total) if total else 0.0,
        "false_unsupported_rate": (truth_counts.get("false_unsupported", 0) / total) if total else 0.0,
        "phase_counts": dict(sorted(phase_counts.items())),
        "examples": examples,
    }


def render_markdown(results: list[dict]) -> str:
    lines = [
        "# Unsupported Analysis",
        "",
        "| Model | Provider | Candidate | Rollout | Think | Unsupported | Correct | False | False Rate | Proposal-Phase | Technique-Phase |",
        "| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in results:
        phase_counts = item.get("phase_counts", {})
        lines.append(
            "| {model} | {provider} | {candidate} | {rollout} | {think} | {total} | {correct} | {false} | {false_rate:.3f} | {proposal} | {technique} |".format(
                model=item.get("model"),
                provider=item.get("provider"),
                candidate=item.get("candidate_mode"),
                rollout=item.get("rollout_mode"),
                think=item.get("think"),
                total=item.get("unsupported_total"),
                correct=item.get("correct_unsupported_count"),
                false=item.get("false_unsupported_count"),
                false_rate=item.get("false_unsupported_rate", 0.0),
                proposal=phase_counts.get("proposal", 0),
                technique=phase_counts.get("technique", 0),
            )
        )

    for item in results:
        lines.extend(
            [
                "",
                f"## {item.get('model')} ({item.get('run_dir')})",
                "",
                f"- unsupported total: {item.get('unsupported_total')}",
                f"- correct unsupported: {item.get('correct_unsupported_count')}",
                f"- false unsupported: {item.get('false_unsupported_count')}",
                f"- phase counts: {json.dumps(item.get('phase_counts', {}), ensure_ascii=False)}",
            ]
        )
        if item.get("examples"):
            lines.append("")
            lines.append("### Examples")
            for example in item["examples"]:
                lines.extend(
                    [
                        "",
                        f"- `{example['sample_id']}` | phase=`{example['phase']}` | label=`{example['truth_label']}`",
                        f"  response: `{example['response_text']}`",
                        f"  next logical step: `{json.dumps(example['next_logical_step'], ensure_ascii=False)}`",
                    ]
                )
    lines.append("")
    return "\n".join(lines)


def resolve_run_dirs(args_runs: list[str]) -> list[Path]:
    if args_runs:
        return [Path(path).resolve() for path in args_runs]
    experiments_dir = ROOT / "experiments"
    return sorted(path.resolve() for path in experiments_dir.glob("run_*") if path.is_dir())


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze correct vs false unsupported outcomes.")
    parser.add_argument("runs", nargs="*", help="Run directories under experiments/")
    parser.add_argument(
        "--example-limit",
        type=int,
        default=3,
        help="How many example unsupported cases to include per run.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        help="Optional path to write machine-readable JSON results.",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        help="Optional path to write a Markdown report.",
    )
    args = parser.parse_args()

    run_dirs = resolve_run_dirs(args.runs)
    results: list[dict] = []
    for run_dir in run_dirs:
        try:
            result = analyze_run(run_dir, example_limit=args.example_limit)
        except FileNotFoundError:
            continue
        if result["unsupported_total"] > 0:
            results.append(result)

    payload = {"runs": results}
    markdown = render_markdown(results)

    if args.output_json is not None:
        args.output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.output_md is not None:
        args.output_md.write_text(markdown, encoding="utf-8")

    print(markdown)


if __name__ == "__main__":
    main()
