from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def per_record_metrics(record: dict) -> dict[str, float]:
    step_outcomes = record.get("step_outcomes", [])
    total_steps = len(step_outcomes)
    if total_steps:
        proposal_rate = sum(1 for step in step_outcomes if step.get("proposal_correct")) / total_steps
        value_rate = sum(1 for step in step_outcomes if step.get("value_correct")) / total_steps
        technique_rate = sum(1 for step in step_outcomes if step.get("technique_correct")) / total_steps
    else:
        proposal_rate = 0.0
        value_rate = 0.0
        technique_rate = 0.0

    return {
        "solver_success_rate": 1.0 if record.get("solver_status") == "ok" else 0.0,
        "valid_solution_rate": 1.0 if record.get("valid_solution") else 0.0,
        "valid_trace_rate": 1.0 if record.get("valid_trace") else 0.0,
        "faithful_rate": 1.0 if record.get("faithful") else 0.0,
        "proposal_correct_rate": proposal_rate,
        "value_correct_rate": value_rate,
        "technique_correct_rate": technique_rate,
    }


def summarize(records: list[dict]) -> dict[str, float]:
    metrics = [per_record_metrics(record) for record in records]
    names = metrics[0].keys() if metrics else []
    return {
        name: (sum(row[name] for row in metrics) / len(metrics) if metrics else 0.0)
        for name in names
    }


def percentile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    idx = q * (len(sorted_values) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = idx - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def bootstrap_ci(records: list[dict], iterations: int, seed: int) -> dict[str, dict[str, float]]:
    if not records:
        return {}

    rng = random.Random(seed)
    metric_names = list(per_record_metrics(records[0]).keys())
    draws: dict[str, list[float]] = {name: [] for name in metric_names}
    n = len(records)

    for _ in range(iterations):
        sample = [records[rng.randrange(n)] for _ in range(n)]
        summary = summarize(sample)
        for name, value in summary.items():
            draws[name].append(value)

    result: dict[str, dict[str, float]] = {}
    point = summarize(records)
    for name in metric_names:
        values = sorted(draws[name])
        result[name] = {
            "mean": point[name],
            "ci_low": percentile(values, 0.025),
            "ci_high": percentile(values, 0.975),
        }
    return result


def analyze_run(run_dir: Path, iterations: int, seed: int) -> dict:
    records_path = run_dir / "records.jsonl"
    metadata_path = run_dir / "metadata.json"
    records = read_jsonl(records_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    return {
        "run_dir": str(run_dir),
        "model": metadata.get("model"),
        "provider": metadata.get("provider"),
        "benchmark_path": metadata.get("benchmark_path"),
        "candidate_mode": metadata.get("candidate_mode"),
        "rollout_mode": metadata.get("rollout_mode"),
        "n_records": len(records),
        "bootstrap": bootstrap_ci(records, iterations=iterations, seed=seed),
    }


def format_report(result: dict) -> str:
    lines = [
        f"# Bootstrap CI: {result.get('model')} ({result.get('run_dir')})",
        "",
        f"- provider: `{result.get('provider')}`",
        f"- benchmark: `{result.get('benchmark_path')}`",
        f"- candidate_mode: `{result.get('candidate_mode')}`",
        f"- rollout_mode: `{result.get('rollout_mode')}`",
        f"- puzzles: `{result.get('n_records')}`",
        "",
        "| Metric | Mean | 95% CI |",
        "| --- | ---: | ---: |",
    ]
    for metric, values in result.get("bootstrap", {}).items():
        lines.append(
            f"| {metric} | {values['mean']:.4f} | [{values['ci_low']:.4f}, {values['ci_high']:.4f}] |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute puzzle-level bootstrap confidence intervals.")
    parser.add_argument("run_dir", type=Path, help="Path to an experiments/run_* directory")
    parser.add_argument("--iterations", type=int, default=2000, help="Bootstrap iterations")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--output-json", type=Path, help="Optional JSON output path")
    parser.add_argument("--output-md", type=Path, help="Optional Markdown output path")
    args = parser.parse_args()

    result = analyze_run(args.run_dir.resolve(), iterations=args.iterations, seed=args.seed)
    report = format_report(result)

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.output_md:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(report, encoding="utf-8")

    print(report)


if __name__ == "__main__":
    main()
