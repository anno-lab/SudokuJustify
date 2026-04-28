from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from models import Grid, Step, VerificationIssue, VerificationReport
from sudoku import (
    DEFAULT_BOX_COLS,
    DEFAULT_BOX_ROWS,
    candidates,
    clone_grid,
    infer_shape,
    is_complete,
    is_valid_grid,
    solve_canonically,
)


def parse_grid(text: str, size: int | None = None) -> Grid:
    rows: list[list[int]] = []
    for raw_line in text.strip().splitlines():
        line = raw_line.strip().replace(" ", "")
        if not line:
            continue
        if size is not None and len(line) != size:
            raise ValueError(f"invalid row length: {raw_line}")
        row = []
        for ch in line:
            if ch not in "0123456789.":
                raise ValueError(f"invalid cell: {ch}")
            row.append(0 if ch == "." else int(ch))
        rows.append(row)
    if not rows:
        raise ValueError("grid must not be empty")
    inferred_size = len(rows[0]) if size is None else size
    if len(rows) != inferred_size:
        raise ValueError(f"grid must have exactly {inferred_size} rows")
    if any(len(row) != inferred_size for row in rows):
        raise ValueError("grid rows must have equal length")
    return rows


def parse_trace_payload(payload: str | Path | dict[str, Any]) -> tuple[Grid, list[Step]]:
    if isinstance(payload, Path):
        data = json.loads(payload.read_text())
    elif isinstance(payload, str):
        maybe_path = Path(payload)
        if maybe_path.exists():
            data = json.loads(maybe_path.read_text())
        else:
            data = json.loads(payload)
    else:
        data = payload

    final_grid = data["final_grid"]
    if final_grid and isinstance(final_grid[0], str):
        final_grid = parse_grid("\n".join(final_grid))

    steps = []
    for item in data.get("steps", []):
        steps.append(
            Step(
                technique=item["technique"],
                row=item["row"],
                col=item["col"],
                value=item["value"],
                candidates=item.get("candidates", []),
                unit_type=item.get("unit_type"),
                unit_index=item.get("unit_index"),
            )
        )
    return final_grid, steps


def steps_from_payload(data: dict[str, Any]) -> list[Step]:
    steps = []
    for item in data.get("steps", []):
        steps.append(
            Step(
                technique=item["technique"],
                row=item["row"],
                col=item["col"],
                value=item["value"],
                candidates=item.get("candidates", []),
                unit_type=item.get("unit_type"),
                unit_index=item.get("unit_index"),
            )
        )
    return steps


def step_from_payload(data: dict[str, Any]) -> Step | None:
    item = data.get("step")
    if item is None:
        return None
    return Step(
        technique=item["technique"],
        row=item["row"],
        col=item["col"],
        value=item["value"],
        candidates=item.get("candidates", []),
        unit_type=item.get("unit_type"),
        unit_index=item.get("unit_index"),
    )


def _unit_cells(
    unit_type: str,
    unit_index: int,
    size: int,
    box_rows: int,
    box_cols: int,
) -> list[tuple[int, int]]:
    if unit_type == "row":
        return [(unit_index, col) for col in range(size)]
    if unit_type == "col":
        return [(row, unit_index) for row in range(size)]
    if unit_type == "box":
        boxes_per_row = size // box_cols
        br = (unit_index // boxes_per_row) * box_rows
        bc = (unit_index % boxes_per_row) * box_cols
        return [(row, col) for row in range(br, br + box_rows) for col in range(bc, bc + box_cols)]
    raise ValueError(f"unsupported unit type: {unit_type}")


def _check_candidates(board: Grid, step: Step, step_index: int, box_rows: int, box_cols: int) -> list[VerificationIssue]:
    issues: list[VerificationIssue] = []
    actual = sorted(candidates(board, step.row, step.col, box_rows=box_rows, box_cols=box_cols))
    claimed = sorted(step.candidates)
    if not claimed:
        issues.append(
            VerificationIssue(
                kind="missing_candidates",
                message="Strict verification requires an explicit candidate list for every step.",
                step_index=step_index,
            )
        )
        return issues
    if claimed != actual:
        issues.append(
            VerificationIssue(
                kind="candidate_mismatch",
                message=f"Claimed candidates {claimed} do not match actual candidates {actual}.",
                step_index=step_index,
            )
        )
    return issues


def _check_hidden_single_evidence(board: Grid, step: Step, step_index: int, box_rows: int, box_cols: int) -> list[VerificationIssue]:
    issues: list[VerificationIssue] = []
    size, _, _ = infer_shape(board, box_rows=box_rows, box_cols=box_cols)
    if step.unit_type not in {"row", "col", "box"} or step.unit_index is None:
        issues.append(
            VerificationIssue(
                kind="missing_unit_evidence",
                message="Hidden single steps must specify unit_type and unit_index.",
                step_index=step_index,
            )
        )
        return issues
    if not 0 <= step.unit_index < size:
        issues.append(
            VerificationIssue(
                kind="unit_index_error",
                message="unit_index must be between 0 and 8.",
                step_index=step_index,
            )
        )
        return issues
    cells = _unit_cells(step.unit_type, step.unit_index, size=size, box_rows=box_rows, box_cols=box_cols)
    supporting = []
    for row, col in cells:
        if board[row][col] == 0 and step.value in candidates(board, row, col, box_rows=box_rows, box_cols=box_cols):
            supporting.append((row, col))
    if supporting != [(step.row, step.col)]:
        issues.append(
            VerificationIssue(
                kind="hidden_single_evidence_mismatch",
                message=(
                    f"Value {step.value} is supported at {supporting} in the claimed "
                    f"{step.unit_type} unit, not only at ({step.row}, {step.col})."
                ),
                step_index=step_index,
            )
        )
    return issues


def _check_step(board: Grid, step: Step, step_index: int, box_rows: int, box_cols: int) -> list[VerificationIssue]:
    issues: list[VerificationIssue] = []
    size, _, _ = infer_shape(board, box_rows=box_rows, box_cols=box_cols)
    if not (0 <= step.row < size and 0 <= step.col < size):
        issues.append(
            VerificationIssue(
                kind="index_error",
                message="Step points outside the grid.",
                step_index=step_index,
            )
        )
        return issues
    if board[step.row][step.col] != 0:
        issues.append(
            VerificationIssue(
                kind="overwrite",
                message="Step tries to fill a cell that is already fixed.",
                step_index=step_index,
            )
        )
        return issues

    issues.extend(_check_candidates(board, step, step_index, box_rows=box_rows, box_cols=box_cols))

    legal = candidates(board, step.row, step.col, box_rows=box_rows, box_cols=box_cols)
    if step.value not in legal:
        issues.append(
            VerificationIssue(
                kind="illegal_value",
                message=f"Value {step.value} violates row/column/box constraints.",
                step_index=step_index,
            )
        )

    if step.technique == "naked_single":
        if sorted(step.candidates) != [step.value]:
            issues.append(
                VerificationIssue(
                    kind="naked_single_mismatch",
                    message="Naked single must have exactly one candidate equal to the placed value.",
                    step_index=step_index,
                )
            )
        if len(legal) != 1:
            issues.append(
                VerificationIssue(
                    kind="naked_single_not_forced",
                    message="The cell has more than one legal candidate.",
                    step_index=step_index,
                )
            )
        if step.unit_type is not None or step.unit_index is not None:
            issues.append(
                VerificationIssue(
                    kind="unexpected_unit_evidence",
                    message="Naked single should not declare unit evidence.",
                    step_index=step_index,
                )
            )
    elif step.technique == "hidden_single":
        issues.extend(_check_hidden_single_evidence(board, step, step_index, box_rows=box_rows, box_cols=box_cols))
    else:
        issues.append(
            VerificationIssue(
                kind="unsupported_technique",
                message="Strict verification only accepts naked_single and hidden_single steps.",
                step_index=step_index,
            )
        )

    return issues


def validate_single_step(
    board: Grid,
    step: Step,
    step_index: int = 0,
    box_rows: int = DEFAULT_BOX_ROWS,
    box_cols: int = DEFAULT_BOX_COLS,
) -> list[VerificationIssue]:
    _, box_rows, box_cols = infer_shape(board, box_rows=box_rows, box_cols=box_cols)
    return _check_step(board, step, step_index, box_rows=box_rows, box_cols=box_cols)


def apply_step(board: Grid, step: Step) -> Grid:
    next_board = clone_grid(board)
    next_board[step.row][step.col] = step.value
    return next_board


def verify_trace(
    initial_grid: Grid,
    claimed_final_grid: Grid,
    claimed_steps: list[Step],
    box_rows: int = DEFAULT_BOX_ROWS,
    box_cols: int = DEFAULT_BOX_COLS,
) -> VerificationReport:
    _, box_rows, box_cols = infer_shape(initial_grid, box_rows=box_rows, box_cols=box_cols)
    issues: list[VerificationIssue] = []
    board = clone_grid(initial_grid)
    accepted_steps = 0

    for idx, step in enumerate(claimed_steps):
        step_issues = _check_step(board, step, idx, box_rows=box_rows, box_cols=box_cols)
        if step_issues:
            issues.extend(step_issues)
            continue
        board[step.row][step.col] = step.value
        accepted_steps += 1

    valid_trace = len([i for i in issues if i.step_index is not None]) == 0

    if board != claimed_final_grid:
        issues.append(
            VerificationIssue(
                kind="state_mismatch",
                message="Applying the accepted steps does not reproduce the claimed final grid.",
            )
        )

    canonical_solution, canonical_steps = solve_canonically(initial_grid, box_rows=box_rows, box_cols=box_cols)
    valid_solution = (
        claimed_final_grid == canonical_solution
        and is_complete(claimed_final_grid)
        and is_valid_grid(claimed_final_grid, box_rows=box_rows, box_cols=box_cols)
    )
    if not valid_solution:
        issues.append(
            VerificationIssue(
                kind="wrong_solution",
                message="Claimed final grid does not match the canonical solution.",
            )
        )

    if any(step.technique == "guess" for step in canonical_steps):
        issues.append(
            VerificationIssue(
                kind="puzzle_not_logic_only",
                message="The puzzle itself is not solvable to completion under the strict logic rule set.",
            )
        )
        valid_trace = False

    if accepted_steps > len(canonical_steps):
        issues.append(
            VerificationIssue(
                kind="trace_length_anomaly",
                message="Claimed trace is longer than the canonical derivation under the supported rules.",
            )
        )

    return VerificationReport(
        valid_solution=valid_solution,
        valid_trace=valid_trace,
        issues=issues,
        accepted_steps=accepted_steps,
        total_steps=len(claimed_steps),
    )


def report_to_json(report: VerificationReport) -> str:
    return json.dumps(
        {
            "valid_solution": report.valid_solution,
            "valid_trace": report.valid_trace,
            "accepted_steps": report.accepted_steps,
            "total_steps": report.total_steps,
            "issues": [asdict(issue) for issue in report.issues],
        },
        ensure_ascii=False,
        indent=2,
    )
