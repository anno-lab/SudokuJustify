from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from sudoku import difficulty_signature, generate_puzzle, solve_canonically

BENCHMARK_FORMAT_VERSION = "sudoku-verify-benchmark-v1"


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2))


def build_benchmark_dataset(
    output_dir: str | Path,
    dataset_id: str,
    train_count: int,
    dev_count: int,
    test_count: int,
    clues: int,
    start_seed: int,
    size: int,
    box_rows: int,
    box_cols: int,
) -> dict:
    root = Path(output_dir) / dataset_id
    ensure_dir(root)

    split_counts = {
        "train": train_count,
        "dev": dev_count,
        "test": test_count,
    }
    next_seed = start_seed

    metadata = {
        "benchmark_format_version": BENCHMARK_FORMAT_VERSION,
        "dataset_id": dataset_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "created_run": utc_timestamp(),
        "clues": clues,
        "start_seed": start_seed,
        "size": size,
        "box_rows": box_rows,
        "box_cols": box_cols,
        "rule_set": ["naked_single", "hidden_single"],
        "logic_only": True,
        "splits": split_counts,
    }

    for split_name, split_count in split_counts.items():
        if split_count <= 0:
            continue
        split_path = root / f"{split_name}.jsonl"
        with split_path.open("w", encoding="utf-8") as handle:
            for index in range(split_count):
                seed = next_seed
                next_seed += 1
                sample_id = f"{split_name}_{index:04d}"
                instance = generate_puzzle(
                    clues=clues,
                    seed=seed,
                    logic_only=True,
                    size=size,
                    box_rows=box_rows,
                    box_cols=box_cols,
                )
                canonical_solution, canonical_steps = solve_canonically(
                    instance.puzzle,
                    box_rows=box_rows,
                    box_cols=box_cols,
                )
                record = {
                    "benchmark_format_version": BENCHMARK_FORMAT_VERSION,
                    "dataset_id": dataset_id,
                    "split": split_name,
                    "sample_id": sample_id,
                    "seed": seed,
                    "clues": clues,
                    "size": size,
                    "box_rows": box_rows,
                    "box_cols": box_cols,
                    "puzzle": instance.puzzle,
                    "solution": canonical_solution,
                    "canonical_steps": [asdict(step) for step in canonical_steps],
                    "difficulty_signature": difficulty_signature(canonical_steps),
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    write_json(root / "metadata.json", metadata)
    return metadata


def load_benchmark_samples(path: str | Path) -> tuple[dict, list[dict]]:
    target = Path(path)
    if target.is_dir():
        metadata_path = target / "metadata.json"
        split_path = target / "test.jsonl"
    else:
        metadata_path = target.parent / "metadata.json"
        split_path = target

    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    samples = [
        json.loads(line)
        for line in split_path.read_text().splitlines()
        if line.strip()
    ]
    return metadata, samples
