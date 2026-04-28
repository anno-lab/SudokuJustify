from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from sudoku import candidates, clone_grid  # noqa: E402
from verify import apply_step, parse_grid, step_from_payload  # noqa: E402


MAIN_ORACLE_RUNS = [
    ROOT / "experiments/run_20260415T161339Z_gpt-5.4",
    ROOT / "experiments/run_20260409T122010Z_gpt-5.4-mini",
    ROOT / "experiments/run_20260415T161001Z_gemma4_31b",
    ROOT / "experiments/run_20260409T134957Z_qwen3.5_9b",
    ROOT / "experiments/run_20260409T151414Z_qwen3.5_27b",
]

STEP_RE = re.compile(r"step_(\d+)")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def resolve_path(path: str | Path) -> Path:
    target = Path(path)
    return target if target.is_absolute() else ROOT / target


def pct(value: float) -> float:
    return value * 100.0


def rate(num: int, den: int) -> float:
    return num / den if den else 0.0


def step_index_from_request_id(request_id: str | None) -> int | None:
    if not request_id:
        return None
    match = STEP_RE.search(request_id)
    return int(match.group(1)) if match else None


def parse_response_text(text: str | None) -> dict[str, Any] | None:
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def parse_proposal_from_prompt(prompt: str | None) -> dict[str, Any] | None:
    if not prompt or "\nProposal:\n" not in prompt:
        return None
    raw = prompt.rsplit("\nProposal:\n", 1)[-1].strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None


def sample_event_path(sample_dir: Path) -> Path | None:
    for name in ("openai_events.jsonl",):
        path = sample_dir / name
        if path.exists():
            return path
    return None


def extract_step_events(sample_dir: Path) -> dict[int, dict[str, Any]]:
    path = sample_event_path(sample_dir)
    if path is None:
        return {}

    steps: dict[int, dict[str, Any]] = defaultdict(dict)
    for event in read_jsonl(path):
        idx = step_index_from_request_id(event.get("request_id"))
        if idx is None:
            idx = event.get("step_index")
        if idx is None:
            continue

        bucket = steps[int(idx)]
        kind = event.get("event")
        phase = event.get("phase")

        if kind == "request_finished" and phase == "proposal":
            payload = parse_response_text(event.get("response_text"))
            if payload is not None:
                bucket["raw_proposal_response"] = payload
                if payload.get("proposal") is not None:
                    bucket.setdefault("proposal", payload["proposal"])
        elif kind == "request_finished" and phase == "technique":
            payload = parse_response_text(event.get("response_text"))
            if payload is not None:
                bucket["raw_technique_response"] = payload
                if payload.get("classification") is not None:
                    bucket["classification"] = payload["classification"]
        elif kind == "request_started" and phase == "technique":
            proposal = parse_proposal_from_prompt(event.get("prompt"))
            if proposal is not None:
                bucket["proposal"] = proposal
        elif kind in {"step_accepted", "step_soft_accepted", "step_rejected"}:
            if event.get("proposal") is not None:
                bucket["proposal"] = event["proposal"]
            if event.get("classification") is not None:
                bucket["classification"] = event["classification"]
        elif kind == "proposal_rejected":
            if event.get("proposal") is not None:
                bucket["proposal"] = event["proposal"]
    return dict(steps)


def hidden_single_units(
    board: list[list[int]],
    row: int,
    col: int,
    value: int,
    box_rows: int,
    box_cols: int,
) -> list[tuple[str, int]]:
    size = len(board)
    units: list[tuple[str, int, list[tuple[int, int]]]] = []
    units.append(("row", row, [(row, c) for c in range(size)]))
    units.append(("col", col, [(r, col) for r in range(size)]))
    box_index = (row // box_rows) * (size // box_cols) + (col // box_cols)
    br = (row // box_rows) * box_rows
    bc = (col // box_cols) * box_cols
    units.append(
        (
            "box",
            box_index,
            [(r, c) for r in range(br, br + box_rows) for c in range(bc, bc + box_cols)],
        )
    )

    hits: list[tuple[str, int]] = []
    for unit_type, unit_index, cells in units:
        supporting = [
            (r, c)
            for r, c in cells
            if board[r][c] == 0 and value in candidates(board, r, c, box_rows=box_rows, box_cols=box_cols)
        ]
        if supporting == [(row, col)]:
            hits.append((unit_type, unit_index))
    return hits


def exclusive_gold_label(
    board: list[list[int]],
    proposal: dict[str, Any] | None,
    box_rows: int,
    box_cols: int,
) -> str | None:
    if proposal is None:
        return None
    size = len(board)
    row = proposal.get("row")
    col = proposal.get("col")
    value = proposal.get("value")
    if not isinstance(row, int) or not isinstance(col, int) or not isinstance(value, int):
        return None
    if not (0 <= row < size and 0 <= col < size):
        return None
    if board[row][col] != 0:
        return None
    actual = sorted(candidates(board, row, col, box_rows=box_rows, box_cols=box_cols))
    if value not in actual:
        return None
    if len(actual) == 1:
        return "naked_single"
    if hidden_single_units(board, row, col, value, box_rows=box_rows, box_cols=box_cols):
        return "hidden_single"
    return None


def wilson_ci(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    phat = successes / n
    denom = 1.0 + z * z / n
    center = (phat + z * z / (2 * n)) / denom
    half = z * math.sqrt((phat * (1 - phat) + z * z / (4 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def bin_key(value: int) -> str:
    if value == 0:
        return "0"
    if value <= 5:
        return "1-5"
    if value <= 10:
        return "6-10"
    if value <= 20:
        return "11-20"
    if value <= 40:
        return "21-40"
    return "41+"


def f1(tp: int, fp: int, fn: int) -> float:
    denom = 2 * tp + fp + fn
    return (2 * tp / denom) if denom else 0.0


def classify_issue(kind: str | None, error: str | None = None) -> str:
    text = f"{kind or ''} {error or ''}".lower()
    if "timeout" in text or "timed out" in text:
        return "timeout_or_api_error"
    if "json" in text or "schema" in text or "unit_index" in text or "unit_type" in text:
        return "invalid_json_or_schema"
    known = {
        "unsupported",
        "candidate_mismatch",
        "missing_candidates",
        "illegal_value",
        "overwrite",
        "naked_single_mismatch",
        "naked_single_not_forced",
        "hidden_single_evidence_mismatch",
        "missing_unit_evidence",
        "unexpected_unit_evidence",
        "state_mismatch",
        "wrong_solution",
        "index_error",
    }
    if kind in known:
        return kind
    if kind in {"invalid_proposal", "invalid_step", "error"}:
        return kind
    return kind or "unknown"


def analyze_run(run_dir: Path) -> dict[str, Any]:
    metadata = read_json(run_dir / "metadata.json")
    records = read_jsonl(run_dir / "records.jsonl")
    model = metadata.get("model") or run_dir.name
    provider = metadata.get("provider")
    candidate_mode = metadata.get("candidate_mode")
    rollout_mode = metadata.get("rollout_mode")

    accepted_lengths = [int(record.get("accepted_steps", 0)) for record in records]
    total_lengths = [int(record.get("total_steps", 0)) for record in records]
    accepted_bins = Counter(bin_key(value) for value in accepted_lengths)
    total_bins = Counter(bin_key(value) for value in total_lengths)

    all_outcomes = [outcome for record in records for outcome in record.get("step_outcomes", [])]
    lenient_rates = {
        "proposal": rate(sum(1 for o in all_outcomes if o.get("proposal_correct")), len(all_outcomes)),
        "value": rate(sum(1 for o in all_outcomes if o.get("value_correct")), len(all_outcomes)),
        "technique": rate(sum(1 for o in all_outcomes if o.get("technique_correct")), len(all_outcomes)),
        "steps": len(all_outcomes),
    }

    strict_outcomes: list[dict[str, Any]] = []
    strict_accepted_lengths: list[int] = []
    strict_completion = 0
    for record in records:
        record_strict_accepted = 0
        record_ok = True
        for outcome in record.get("step_outcomes", []):
            strict_outcomes.append(outcome)
            strict_step_ok = (
                outcome.get("accepted")
                and outcome.get("accepted_mode") == "strict"
                and outcome.get("proposal_correct")
                and outcome.get("value_correct")
                and outcome.get("technique_correct")
                and not outcome.get("issues")
            )
            if strict_step_ok:
                record_strict_accepted += 1
                continue
            record_ok = False
            break
        if record_ok and record.get("faithful"):
            strict_completion += 1
        strict_accepted_lengths.append(record_strict_accepted)

    strict_rates = {
        "proposal": rate(sum(1 for o in strict_outcomes if o.get("proposal_correct")), len(strict_outcomes)),
        "value": rate(sum(1 for o in strict_outcomes if o.get("value_correct")), len(strict_outcomes)),
        "technique": rate(sum(1 for o in strict_outcomes if o.get("technique_correct")), len(strict_outcomes)),
        "steps": len(strict_outcomes),
        "completion": rate(strict_completion, len(records)),
    }

    exact_completion_successes = sum(1 for record in records if record.get("faithful"))
    ci_low, ci_high = wilson_ci(exact_completion_successes, len(records))

    failure_counter: Counter[str] = Counter()
    record_failure_counter: Counter[str] = Counter()
    for record in records:
        record_categories: set[str] = set()
        if record.get("solver_status") not in {None, "ok"}:
            record_categories.add(classify_issue(record.get("solver_status"), record.get("solver_error")))
        if record.get("solver_error"):
            record_categories.add(classify_issue("error", record.get("solver_error")))
        for kind in record.get("issue_kinds", []):
            record_categories.add(classify_issue(kind))
        for outcome in record.get("step_outcomes", []):
            for issue in outcome.get("issues", []):
                record_categories.add(classify_issue(issue.get("kind")))
        if not record_categories and record.get("faithful"):
            record_categories.add("completed")
        for category in record_categories:
            record_failure_counter[category] += 1
        failure_counter.update(record_categories)

    technique_counts = {
        "opportunities": 0,
        "gold": Counter(),
        "pred": Counter(),
        "tp": Counter(),
        "fp": Counter(),
        "fn": Counter(),
        "correct_by_gold": Counter(),
        "total_by_gold": Counter(),
    }

    for record in records:
        trace_path = resolve_path(record["paths"]["trace"])
        puzzle_path = resolve_path(record["paths"]["puzzle"])
        trace = read_json(trace_path)
        board = parse_grid(puzzle_path.read_text(encoding="utf-8"), size=record.get("size"))
        events_by_step = extract_step_events(trace_path.parent)
        steps = trace.get("steps", [])
        accepted_idx = 0

        for outcome in record.get("step_outcomes", []):
            step_index = int(outcome.get("step_index", accepted_idx))
            event_info = events_by_step.get(step_index, {})
            proposal = event_info.get("proposal")
            classification = event_info.get("classification")
            predicted_label = classification.get("technique") if isinstance(classification, dict) else None

            if outcome.get("accepted") and accepted_idx < len(steps):
                step_payload = steps[accepted_idx]
                proposal = proposal or {
                    "row": step_payload["row"],
                    "col": step_payload["col"],
                    "value": step_payload["value"],
                    "candidates": step_payload.get("candidates", []),
                }
                predicted_label = predicted_label or step_payload.get("technique")

            gold = exclusive_gold_label(
                board,
                proposal,
                box_rows=int(record.get("box_rows", 3)),
                box_cols=int(record.get("box_cols", 3)),
            )
            if outcome.get("value_correct") and gold in {"naked_single", "hidden_single"}:
                pred = predicted_label if predicted_label in {"naked_single", "hidden_single"} else "unsupported"
                correct = bool(outcome.get("technique_correct")) and pred == gold
                technique_counts["opportunities"] += 1
                technique_counts["gold"][gold] += 1
                technique_counts["pred"][pred] += 1
                technique_counts["total_by_gold"][gold] += 1
                if correct:
                    technique_counts["correct_by_gold"][gold] += 1
                    technique_counts["tp"][gold] += 1
                else:
                    technique_counts["fn"][gold] += 1
                    if pred in {"naked_single", "hidden_single"}:
                        technique_counts["fp"][pred] += 1

            if outcome.get("accepted") and accepted_idx < len(steps):
                step = step_from_payload({"step": steps[accepted_idx]})
                if step is not None:
                    board = apply_step(board, step)
                accepted_idx += 1

    labels = ["naked_single", "hidden_single"]
    macro_f1 = sum(
        f1(
            technique_counts["tp"][label],
            technique_counts["fp"][label],
            technique_counts["fn"][label],
        )
        for label in labels
    ) / len(labels)

    return {
        "run_dir": str(run_dir),
        "model": model,
        "provider": provider,
        "candidate_mode": candidate_mode,
        "rollout_mode": rollout_mode,
        "n_records": len(records),
        "rollout_lengths": {
            "accepted_mean": statistics.mean(accepted_lengths) if accepted_lengths else 0.0,
            "accepted_median": statistics.median(accepted_lengths) if accepted_lengths else 0.0,
            "accepted_max": max(accepted_lengths) if accepted_lengths else 0,
            "total_mean": statistics.mean(total_lengths) if total_lengths else 0.0,
            "total_median": statistics.median(total_lengths) if total_lengths else 0.0,
            "total_max": max(total_lengths) if total_lengths else 0,
            "accepted_bins": dict(accepted_bins),
            "total_bins": dict(total_bins),
        },
        "lenient_rates": lenient_rates,
        "strict_simulated": {
            **strict_rates,
            "accepted_mean": statistics.mean(strict_accepted_lengths) if strict_accepted_lengths else 0.0,
            "accepted_median": statistics.median(strict_accepted_lengths) if strict_accepted_lengths else 0.0,
            "accepted_max": max(strict_accepted_lengths) if strict_accepted_lengths else 0,
        },
        "completion_exact_ci": {
            "successes": exact_completion_successes,
            "n": len(records),
            "rate": rate(exact_completion_successes, len(records)),
            "wilson_low": ci_low,
            "wilson_high": ci_high,
        },
        "failure_taxonomy_record_counts": dict(record_failure_counter),
        "technique_attribution_value_correct": {
            "opportunities": technique_counts["opportunities"],
            "gold_counts": dict(technique_counts["gold"]),
            "pred_counts": dict(technique_counts["pred"]),
            "accuracy_by_gold": {
                label: rate(technique_counts["correct_by_gold"][label], technique_counts["total_by_gold"][label])
                for label in labels
            },
            "macro_f1": macro_f1,
            "tp": dict(technique_counts["tp"]),
            "fp": dict(technique_counts["fp"]),
            "fn": dict(technique_counts["fn"]),
        },
    }


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |"]
    out.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        out.append("| " + " | ".join(row) + " |")
    return "\n".join(out)


def render_markdown(results: list[dict[str, Any]]) -> str:
    lines = ["# Review Diagnostics", ""]

    rows = []
    for item in results:
        ci = item["completion_exact_ci"]
        rows.append(
            [
                str(item["model"]),
                str(item["n_records"]),
                f"{pct(ci['rate']):.1f}",
                f"[{pct(ci['wilson_low']):.1f}, {pct(ci['wilson_high']):.1f}]",
            ]
        )
    lines.extend(
        [
            "## Exact Completion Intervals",
            "",
            markdown_table(["Model", "n", "Completion", "Wilson 95% CI"], rows),
            "",
        ]
    )

    rows = []
    for item in results:
        t = item["technique_attribution_value_correct"]
        gold = t["gold_counts"]
        pred = t["pred_counts"]
        rows.append(
            [
                str(item["model"]),
                str(t["opportunities"]),
                str(gold.get("hidden_single", 0)),
                f"{pct(t['accuracy_by_gold'].get('hidden_single', 0.0)):.1f}",
                f"{pct(t['accuracy_by_gold'].get('naked_single', 0.0)):.1f}",
                f"{pct(t['macro_f1']):.1f}",
                f"{pct(rate(pred.get('hidden_single', 0), t['opportunities'])):.1f}",
                f"{pct(rate(gold.get('hidden_single', 0), t['opportunities'])):.1f}",
            ]
        )
    lines.extend(
        [
            "## Technique Attribution on Value-Correct Attempts",
            "",
            markdown_table(
                [
                    "Model",
                    "Opp.",
                    "Gold HS",
                    "HS Acc.",
                    "NS Acc.",
                    "Macro-F1",
                    "Pred HS%",
                    "Gold HS%",
                ],
                rows,
            ),
            "",
        ]
    )

    rows = []
    for item in results:
        r = item["rollout_lengths"]
        bins = r["accepted_bins"]
        rows.append(
            [
                str(item["model"]),
                f"{r['accepted_mean']:.1f}",
                f"{r['accepted_median']:.1f}",
                str(r["accepted_max"]),
                str(bins.get("0", 0)),
                str(bins.get("1-5", 0)),
                str(bins.get("6-10", 0)),
                str(bins.get("11-20", 0)),
                str(bins.get("21-40", 0)),
                str(bins.get("41+", 0)),
            ]
        )
    lines.extend(
        [
            "## Accepted Rollout Lengths",
            "",
            markdown_table(
                ["Model", "Mean", "Median", "Max", "0", "1-5", "6-10", "11-20", "21-40", "41+"],
                rows,
            ),
            "",
        ]
    )

    rows = []
    for item in results:
        l = item["lenient_rates"]
        s = item["strict_simulated"]
        rows.append(
            [
                str(item["model"]),
                str(l["steps"]),
                f"{pct(l['value']):.1f}",
                f"{pct(l['technique']):.1f}",
                str(s["steps"]),
                f"{pct(s['value']):.1f}",
                f"{pct(s['technique']):.1f}",
                f"{pct(s['completion']):.1f}",
            ]
        )
    lines.extend(
        [
            "## Simulated Strict vs. Lenient-Value",
            "",
            markdown_table(
                [
                    "Model",
                    "Lenient steps",
                    "Lenient value",
                    "Lenient tech.",
                    "Strict steps",
                    "Strict value",
                    "Strict tech.",
                    "Strict completion",
                ],
                rows,
            ),
            "",
        ]
    )

    taxonomy_keys = [
        "unsupported",
        "invalid_proposal",
        "invalid_step",
        "candidate_mismatch",
        "overwrite",
        "illegal_value",
        "naked_single_mismatch",
        "naked_single_not_forced",
        "hidden_single_evidence_mismatch",
        "invalid_json_or_schema",
        "timeout_or_api_error",
    ]
    rows = []
    for item in results:
        counts = item["failure_taxonomy_record_counts"]
        rows.append([str(item["model"])] + [str(counts.get(key, 0)) for key in taxonomy_keys])
    lines.extend(
        [
            "## Failure Taxonomy: Record-Level Counts",
            "",
            markdown_table(["Model"] + taxonomy_keys, rows),
            "",
        ]
    )

    return "\n".join(lines)


def resolve_runs(args_runs: list[str]) -> list[Path]:
    if args_runs:
        return [resolve_path(path) for path in args_runs]
    return [path for path in MAIN_ORACLE_RUNS if path.exists()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute reviewer-requested diagnostics from existing runs.")
    parser.add_argument("runs", nargs="*", help="Experiment run directories. Defaults to the main candidate-oracle runs.")
    parser.add_argument("--output-json", type=Path, default=ROOT / "outputs/review_diagnostics.json")
    parser.add_argument("--output-md", type=Path, default=ROOT / "outputs/review_diagnostics.md")
    args = parser.parse_args()

    results = [analyze_run(path) for path in resolve_runs(args.runs)]
    payload = {"runs": results}
    markdown = render_markdown(results)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text(markdown, encoding="utf-8")
    print(markdown)


if __name__ == "__main__":
    main()
