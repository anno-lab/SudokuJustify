"""Balanced technique-attribution probe for SudokuVerify."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from benchmark import load_benchmark_samples
from models import Step
from openai_client import (
    DEFAULT_MODEL as DEFAULT_OPENAI_MODEL,
    DEFAULT_OPENAI_URL,
    DEFAULT_REASONING_EFFORT,
    build_jsonl_logger,
    build_technique_prompt,
    call_chatgpt,
    technique_schema,
)
from sudoku import candidates as sudoku_candidates
from sudoku import clone_grid, format_grid
from verify import apply_step, validate_single_step


DEFAULT_FILL_BINS: list[tuple[float, float]] = [
    (0.25, 0.50),
    (0.50, 0.75),
    (0.75, 1.01),
]

UNIT_TYPES: tuple[str, ...] = ("row", "col", "box")


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _step_from_dict(item: dict) -> Step:
    return Step(
        technique=item["technique"],
        row=item["row"],
        col=item["col"],
        value=item["value"],
        candidates=list(item.get("candidates", [])),
        unit_type=item.get("unit_type"),
        unit_index=item.get("unit_index"),
    )


def _hidden_single_units(
    board: list[list[int]],
    row: int,
    col: int,
    value: int,
    candidates_list: list[int],
    box_rows: int,
    box_cols: int,
) -> list[tuple[str, int]]:
    """Return all valid hidden-single units for a proposal."""
    size = len(board)
    units: list[tuple[str, int]] = []
    box_index = (row // box_rows) * (size // box_cols) + (col // box_cols)
    for unit_type, unit_index in (("row", row), ("col", col), ("box", box_index)):
        step = Step(
            technique="hidden_single",
            row=row,
            col=col,
            value=value,
            candidates=candidates_list,
            unit_type=unit_type,
            unit_index=unit_index,
        )
        if not validate_single_step(board, step, box_rows=box_rows, box_cols=box_cols):
            units.append((unit_type, unit_index))
    return units


def _fill_ratio_bin(fill_ratio: float, bins: list[tuple[float, float]]) -> str:
    for lo, hi in bins:
        if lo <= fill_ratio < hi:
            return f"{lo:.2f}-{hi:.2f}"
    return "out_of_range"


def _parse_bins(spec: str) -> list[tuple[float, float]]:
    bins: list[tuple[float, float]] = []
    for token in spec.split(","):
        token = token.strip()
        if not token:
            continue
        lo_str, hi_str = token.split(":")
        bins.append((float(lo_str), float(hi_str)))
    return bins


def collect_attribution_states(benchmark_path: str | Path) -> list[dict]:
    """Collect one attribution state per canonical NS/HS step."""
    _, samples = load_benchmark_samples(benchmark_path)
    states: list[dict] = []
    for sample in samples:
        sample_id = sample["sample_id"]
        size = sample["size"]
        box_rows = sample["box_rows"]
        box_cols = sample["box_cols"]
        total_cells = size * size
        board = clone_grid(sample["puzzle"])
        for step_idx, step_payload in enumerate(sample["canonical_steps"]):
            step = _step_from_dict(step_payload)
            if step.technique in ("naked_single", "hidden_single"):
                filled = sum(1 for r in board for v in r if v != 0)
                fill_ratio = filled / total_cells
                cands = sorted(
                    sudoku_candidates(
                        board, step.row, step.col,
                        box_rows=box_rows, box_cols=box_cols,
                    )
                )
                if step.technique == "hidden_single":
                    valid_hs = _hidden_single_units(
                        board, step.row, step.col, step.value,
                        cands, box_rows, box_cols,
                    )
                else:
                    valid_hs = []
                states.append({
                    "state_id": f"puz{sample_id}_step{step_idx}",
                    "source_sample_id": sample_id,
                    "step_idx": step_idx,
                    "size": size,
                    "box_rows": box_rows,
                    "box_cols": box_cols,
                    "board": clone_grid(board),
                    "proposal": {
                        "row": step.row,
                        "col": step.col,
                        "value": step.value,
                        "candidates": cands,
                    },
                    "gold_technique": step.technique,
                    "gold_unit_type": step.unit_type,
                    "gold_unit_index": step.unit_index,
                    "valid_hidden_units": valid_hs,
                    "fill_ratio": fill_ratio,
                })
            board = apply_step(board, step)
    return states


def stratified_sample(
    states: list[dict],
    key_fn: Callable[[dict], str],
    n_per_stratum: int,
    rng: random.Random,
    *,
    label: str,
    expected_keys: list[str] | None = None,
) -> list[dict]:
    by_key: dict[str, list[dict]] = defaultdict(list)
    for s in states:
        by_key[key_fn(s)].append(s)

    keys = expected_keys if expected_keys is not None else sorted(by_key.keys())
    chosen: list[dict] = []
    for k in keys:
        items = by_key.get(k, [])
        items = sorted(items, key=lambda s: (s["source_sample_id"], s["step_idx"]))
        if len(items) < n_per_stratum:
            raise RuntimeError(
                f"{label}: stratum {k!r} has only {len(items)} states, "
                f"need {n_per_stratum}. Try smaller --n-per-class, different "
                f"--fill-bins, or relax stratification."
            )
        chosen.extend(rng.sample(items, n_per_stratum))
    return chosen


def build_balanced_dataset(
    states: list[dict],
    *,
    n_per_class: int = 150,
    fill_bins: list[tuple[float, float]] | None = None,
    strict_hs_by_num_valid_units: bool = False,
    seed: int = 0,
) -> list[dict]:
    """Sample a class-balanced and fill-ratio-stratified subset."""
    fill_bins = fill_bins or DEFAULT_FILL_BINS
    rng = random.Random(seed)

    n_bins = len(fill_bins)
    bin_labels = [f"{lo:.2f}-{hi:.2f}" for lo, hi in fill_bins]
    if n_per_class % n_bins != 0:
        raise ValueError(
            f"--n-per-class={n_per_class} must be divisible by the number of "
            f"fill bins ({n_bins})."
        )
    n_ns_per_stratum = n_per_class // n_bins
    expected_ns_keys = list(bin_labels)

    if strict_hs_by_num_valid_units:
        n_hs_unit_buckets = 3  # 1, 2, or 3 valid supporting units
        if n_per_class % (n_bins * n_hs_unit_buckets) != 0:
            raise ValueError(
                f"--strict-hs-by-num-valid-units: --n-per-class={n_per_class} "
                f"must be divisible by len(fill_bins)*3 = "
                f"{n_bins * n_hs_unit_buckets}."
            )
        n_hs_per_stratum = n_per_class // (n_bins * n_hs_unit_buckets)
        expected_hs_keys = [
            f"{b}|n_valid={n}"
            for b in bin_labels
            for n in (1, 2, 3)
        ]
    else:
        n_hs_per_stratum = n_ns_per_stratum
        expected_hs_keys = list(bin_labels)

    ns_pool = [s for s in states if s["gold_technique"] == "naked_single"]
    hs_pool = [s for s in states if s["gold_technique"] == "hidden_single"]

    def _ns_key(s: dict) -> str:
        return _fill_ratio_bin(s["fill_ratio"], fill_bins)

    def _hs_key(s: dict) -> str:
        bin_label = _fill_ratio_bin(s["fill_ratio"], fill_bins)
        if strict_hs_by_num_valid_units:
            return f"{bin_label}|n_valid={len(s['valid_hidden_units'])}"
        return bin_label

    ns_chosen = stratified_sample(
        ns_pool, key_fn=_ns_key, n_per_stratum=n_ns_per_stratum,
        rng=rng, label="NS",
        expected_keys=expected_ns_keys,
    )
    hs_chosen = stratified_sample(
        hs_pool, key_fn=_hs_key, n_per_stratum=n_hs_per_stratum,
        rng=rng, label="HS",
        expected_keys=expected_hs_keys,
    )

    sampled = ns_chosen + hs_chosen
    rng.shuffle(sampled)

    for s in sampled:
        n_cands = len(s["proposal"]["candidates"])
        if s["gold_technique"] == "naked_single" and n_cands != 1:
            raise RuntimeError(
                f"sanity-check failure: {s['state_id']} is gold NS but cell "
                f"has {n_cands} candidates"
            )
        if s["gold_technique"] == "hidden_single":
            if n_cands < 2:
                raise RuntimeError(
                    f"sanity-check failure: {s['state_id']} is gold HS but "
                    f"cell has {n_cands} candidates"
                )
            if not s["valid_hidden_units"]:
                raise RuntimeError(
                    f"sanity-check failure: {s['state_id']} is gold HS but "
                    f"no valid HS unit was found"
                )
    return sampled


def write_dataset(states: list[dict], path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w") as f:
        for s in states:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")


def load_dataset(path: str | Path) -> list[dict]:
    return [
        json.loads(line)
        for line in Path(path).read_text().splitlines()
        if line.strip()
    ]


def _classification_correct(state: dict, response: dict) -> bool:
    """Check Stage-2 classification correctness."""
    cls = response.get("classification") if isinstance(response, dict) else None
    gold = state["gold_technique"]
    if not isinstance(cls, dict):
        return False
    if cls.get("technique") != gold:
        return False
    if gold == "naked_single":
        return cls.get("unit_type") is None and cls.get("unit_index") is None
    valid = {tuple(u) for u in state.get("valid_hidden_units", [])}
    return (cls.get("unit_type"), cls.get("unit_index")) in valid


def run_probe(
    *,
    dataset_path: str | Path,
    output_path: str | Path,
    model: str | None = None,
    url: str | None = None,
    temperature: float = 0.0,
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    think: bool = False,
    thinking_token_budget: int | None = None,
    log_path: str | Path | None = None,
    progress: bool = True,
) -> dict:
    """Evaluate one model on a balanced dataset (Stage 2 only)."""
    states = load_dataset(dataset_path)
    model = model or DEFAULT_OPENAI_MODEL
    url = url or DEFAULT_OPENAI_URL

    event_logger = build_jsonl_logger(log_path) if log_path else None
    started_iso = _utc_iso()
    started_perf = time.perf_counter()
    per_state: list[dict] = []
    for idx, st in enumerate(states):
        prompt = build_technique_prompt(
            format_grid(st["board"]),
            proposal=st["proposal"],
            size=st["size"],
            box_rows=st["box_rows"],
            box_cols=st["box_cols"],
        )
        request_id = f"balanced_probe:{st['state_id']}:{idx}"
        text = call_chatgpt(
            prompt=prompt,
            schema=technique_schema(),
            model=model,
            url=url,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
            think=think,
            thinking_token_budget=thinking_token_budget,
            event_logger=event_logger,
            request_id=request_id,
            phase="balanced_probe",
        )
        try:
            response = json.loads(text)
        except json.JSONDecodeError as exc:
            response = {
                "classification": None,
                "failure": "parse_error",
                "raw_text": text,
                "error": str(exc),
            }
        cls = response.get("classification") if isinstance(response, dict) else None
        cls_dict = cls if isinstance(cls, dict) else {}
        per_state.append({
            "idx": idx,
            "state_id": st["state_id"],
            "source_sample_id": st["source_sample_id"],
            "step_idx": st["step_idx"],
            "fill_ratio": st["fill_ratio"],
            "fill_ratio_bin": _fill_ratio_bin(st["fill_ratio"], DEFAULT_FILL_BINS),
            "gold_technique": st["gold_technique"],
            "gold_unit_type": st["gold_unit_type"],
            "predicted_technique": cls_dict.get("technique"),
            "predicted_unit_type": cls_dict.get("unit_type"),
            "predicted_unit_index": cls_dict.get("unit_index"),
            "failure": response.get("failure") if isinstance(response, dict) else None,
            "correct": _classification_correct(st, response),
            "raw_response": response,
        })
        if progress and (idx + 1) % 10 == 0:
            elapsed = time.perf_counter() - started_perf
            print(
                f"  [{idx+1}/{len(states)}] elapsed {elapsed:.1f}s",
                flush=True,
            )
    completed_iso = _utc_iso()

    summary = summarize(per_state)
    payload = {
        "metadata": {
            "provider": "openai",
            "model": model,
            "url": url,
            "temperature": temperature,
            "reasoning_effort": reasoning_effort,
            "think": think if think else None,
            "thinking_token_budget": thinking_token_budget,
            "dataset_path": str(dataset_path),
            "n_states": len(states),
            "started_at": started_iso,
            "completed_at": completed_iso,
            "duration_seconds": round(time.perf_counter() - started_perf, 2),
        },
        "summary": summary,
        "per_state_results": per_state,
    }
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    return payload


def wilson_ci(k: int, n: int, z: float = 1.96) -> list[float]:
    """Two-sided Wilson 95% CI for a binomial proportion."""
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [max(0.0, center - half), min(1.0, center + half)]


def macro_f1(per_state: list[dict]) -> float:
    classes = ("naked_single", "hidden_single")
    f1s: list[float] = []
    for c in classes:
        tp = sum(
            1 for r in per_state
            if r["gold_technique"] == c and r["predicted_technique"] == c
        )
        fp = sum(
            1 for r in per_state
            if r["gold_technique"] != c and r["predicted_technique"] == c
        )
        fn = sum(
            1 for r in per_state
            if r["gold_technique"] == c and r["predicted_technique"] != c
        )
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        if precision + recall:
            f1s.append(2 * precision * recall / (precision + recall))
        else:
            f1s.append(0.0)
    return sum(f1s) / len(f1s) if f1s else 0.0


def one_sided_binom_p_atleast(k: int, n: int, p_null: float = 0.5) -> float:
    """One-sided ``P(X >= k | n, p_null)``."""
    if n == 0:
        return 1.0
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    log_p = math.log(p_null)
    log_q = math.log(1 - p_null)
    log_n_fact = math.lgamma(n + 1)
    log_pmfs = [
        log_n_fact - math.lgamma(i + 1) - math.lgamma(n - i + 1)
        + i * log_p + (n - i) * log_q
        for i in range(k, n + 1)
    ]
    m = max(log_pmfs)
    return math.exp(m) * sum(math.exp(x - m) for x in log_pmfs)


def summarize(per_state: list[dict]) -> dict:
    n_total = len(per_state)
    ns = [r for r in per_state if r["gold_technique"] == "naked_single"]
    hs = [r for r in per_state if r["gold_technique"] == "hidden_single"]
    n_ns, n_hs = len(ns), len(hs)
    ns_correct = sum(1 for r in ns if r["correct"])
    hs_correct = sum(1 for r in hs if r["correct"])
    overall_correct = ns_correct + hs_correct

    ns_acc = ns_correct / n_ns if n_ns else 0.0
    hs_acc = hs_correct / n_hs if n_hs else 0.0
    balanced_acc = (ns_acc + hs_acc) / 2

    pred_dist: Counter[str] = Counter()
    for r in per_state:
        pred = r["predicted_technique"]
        if pred:
            key = pred
        elif r.get("failure"):
            key = f"<failure:{r['failure']}>"
        else:
            key = "<null>"
        pred_dist[key] += 1

    by_bin: dict[str, dict[str, int]] = defaultdict(
        lambda: {"n": 0, "ns_n": 0, "ns_correct": 0, "hs_n": 0, "hs_correct": 0}
    )
    for r in per_state:
        bucket = by_bin[r["fill_ratio_bin"]]
        bucket["n"] += 1
        if r["gold_technique"] == "naked_single":
            bucket["ns_n"] += 1
            bucket["ns_correct"] += int(r["correct"])
        else:
            bucket["hs_n"] += 1
            bucket["hs_correct"] += int(r["correct"])
    by_bin_serializable: dict[str, dict] = {}
    for k in sorted(by_bin.keys()):
        v = by_bin[k]
        by_bin_serializable[k] = {
            "n": v["n"],
            "ns_n": v["ns_n"],
            "ns_acc": (v["ns_correct"] / v["ns_n"]) if v["ns_n"] else None,
            "hs_n": v["hs_n"],
            "hs_acc": (v["hs_correct"] / v["hs_n"]) if v["hs_n"] else None,
        }

    return {
        "n_total": n_total,
        "n_ns": n_ns,
        "n_hs": n_hs,
        "ns_correct": ns_correct,
        "hs_correct": hs_correct,
        "ns_acc": ns_acc,
        "ns_acc_ci_95": wilson_ci(ns_correct, n_ns),
        "hs_acc": hs_acc,
        "hs_acc_ci_95": wilson_ci(hs_correct, n_hs),
        "balanced_acc": balanced_acc,
        "macro_f1": macro_f1(per_state),
        "p_value_above_chance_50": one_sided_binom_p_atleast(
            overall_correct, n_total, p_null=0.5,
        ),
        "predicted_class_distribution": dict(pred_dist),
        "by_fill_ratio_bin": by_bin_serializable,
    }


def _cmd_build(args: argparse.Namespace) -> None:
    bins = _parse_bins(args.fill_bins) if args.fill_bins else DEFAULT_FILL_BINS
    print(f"[build] benchmark={args.benchmark}")
    print(f"[build] fill_bins={bins}")
    states = collect_attribution_states(args.benchmark)
    pool_summary: Counter[tuple[str, str]] = Counter()
    pool_unit: Counter[tuple[str, str, str | None]] = Counter()
    pool_n_valid: Counter[tuple[str, int]] = Counter()
    for s in states:
        bin_label = _fill_ratio_bin(s["fill_ratio"], bins)
        pool_summary[(s["gold_technique"], bin_label)] += 1
        if s["gold_technique"] == "hidden_single":
            pool_unit[("hidden_single", bin_label, s["gold_unit_type"])] += 1
            pool_n_valid[(bin_label, len(s["valid_hidden_units"]))] += 1
    print("[build] pool size by (technique, fill_bin):")
    for k in sorted(pool_summary.keys()):
        print(f"  {k}: {pool_summary[k]}")
    print("[build] HS canonical unit_type pool (informational only — verifier "
          "accepts any valid unit; canonical solver biases toward 'row'):")
    for k in sorted(pool_unit.keys()):
        print(f"  {k}: {pool_unit[k]}")
    if args.strict_hs_by_num_valid_units:
        print("[build] HS pool by (fill_bin, n_valid_units):")
        for k in sorted(pool_n_valid.keys()):
            print(f"  {k}: {pool_n_valid[k]}")

    sampled = build_balanced_dataset(
        states,
        n_per_class=args.n_per_class,
        fill_bins=bins,
        strict_hs_by_num_valid_units=args.strict_hs_by_num_valid_units,
        seed=args.seed,
    )
    write_dataset(sampled, args.output)

    counts = Counter(s["gold_technique"] for s in sampled)
    bin_counts: Counter[tuple[str, str]] = Counter()
    hs_unit_counts: Counter[str | None] = Counter()
    hs_n_valid_counts: Counter[int] = Counter()
    for s in sampled:
        bin_counts[(s["gold_technique"], _fill_ratio_bin(s["fill_ratio"], bins))] += 1
        if s["gold_technique"] == "hidden_single":
            hs_unit_counts[s["gold_unit_type"]] += 1
            hs_n_valid_counts[len(s["valid_hidden_units"])] += 1
    print(f"[done] wrote {len(sampled)} states -> {args.output}")
    print(f"  by class: {dict(counts)}")
    for k in sorted(bin_counts.keys()):
        print(f"  sampled[{k}]: {bin_counts[k]}")
    print(f"  HS canonical unit types in sample: {dict(hs_unit_counts)}")
    print(f"  HS n_valid_units in sample: {dict(hs_n_valid_counts)}")


def _cmd_run(args: argparse.Namespace) -> None:
    payload = run_probe(
        dataset_path=args.dataset,
        output_path=args.output,
        model=args.model,
        url=args.url,
        temperature=args.temperature,
        reasoning_effort=args.reasoning_effort,
        think=args.think,
        thinking_token_budget=args.thinking_token_budget,
        log_path=args.log_path,
        progress=not args.quiet,
    )
    s = payload["summary"]
    print("=== balanced attribution probe summary ===")
    print(f"model               : {payload['metadata']['model']}")
    print(f"n_total             : {s['n_total']} (NS={s['n_ns']}, HS={s['n_hs']})")
    print(f"NS accuracy         : {s['ns_acc']:.3f}  CI95 {s['ns_acc_ci_95']}")
    print(f"HS accuracy         : {s['hs_acc']:.3f}  CI95 {s['hs_acc_ci_95']}")
    print(f"balanced accuracy   : {s['balanced_acc']:.3f}")
    print(f"macro F1            : {s['macro_f1']:.3f}")
    print(f"p (above chance .5) : {s['p_value_above_chance_50']:.3e}")
    print(f"predicted dist      : {s['predicted_class_distribution']}")
    print(f"output              : {args.output}")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="balanced_probe",
        description="balanced technique-attribution probe for SudokuVerify",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build", help="build a balanced attribution dataset")
    p_build.add_argument("--benchmark", required=True,
                         help="path to a benchmark split (e.g. benchmark/v1/test.jsonl)")
    p_build.add_argument("--output", required=True,
                         help="destination JSONL for the balanced dataset")
    p_build.add_argument("--n-per-class", type=int, default=150,
                         help="target size per class (NS and HS each)")
    p_build.add_argument("--seed", type=int, default=0)
    p_build.add_argument("--fill-bins", default=None,
                         help="comma-separated lo:hi pairs, e.g. "
                              "'0.25:0.50,0.50:0.75,0.75:1.01'")
    p_build.add_argument("--strict-hs-by-num-valid-units", action="store_true",
                         help="also stratify HS by the number of valid "
                              "supporting units (1/2/3). Requires "
                              "n_per_class divisible by len(fill_bins)*3. "
                              "Note: canonical unit_type is biased ~90%% to "
                              "'row' (solver convention) and is NOT used "
                              "for stratification, since the verifier "
                              "accepts any valid unit at evaluation time.")
    p_build.set_defaults(func=_cmd_build)

    p_run = sub.add_parser("run", help="run a model against a balanced dataset")
    p_run.add_argument("--dataset", required=True)
    p_run.add_argument("--output", required=True)
    p_run.add_argument("--model", default=None)
    p_run.add_argument("--url", default=None)
    p_run.add_argument("--temperature", type=float, default=0.0)
    p_run.add_argument("--reasoning-effort", default=DEFAULT_REASONING_EFFORT)
    think_group = p_run.add_mutually_exclusive_group()
    think_group.add_argument("--think", dest="think", action="store_true",
                             default=False)
    think_group.add_argument("--no-think", dest="think", action="store_false")
    p_run.add_argument("--thinking-token-budget", type=int, default=None)
    p_run.add_argument("--log-path", default=None,
                       help="optional JSONL request/response trace (per-call)")
    p_run.add_argument("--quiet", action="store_true")
    p_run.set_defaults(func=_cmd_run)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
