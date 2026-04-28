from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Grid = list[list[int]]
Technique = Literal["naked_single", "hidden_single", "guess"]
UnitType = Literal["row", "col", "box"]


@dataclass(frozen=True)
class Step:
    technique: Technique
    row: int
    col: int
    value: int
    candidates: list[int] = field(default_factory=list)
    unit_type: UnitType | None = None
    unit_index: int | None = None


@dataclass(frozen=True)
class PuzzleInstance:
    puzzle: Grid
    solution: Grid
    size: int
    box_rows: int
    box_cols: int


@dataclass(frozen=True)
class VerificationIssue:
    kind: str
    message: str
    step_index: int | None = None


@dataclass(frozen=True)
class VerificationReport:
    valid_solution: bool
    valid_trace: bool
    issues: list[VerificationIssue]
    accepted_steps: int
    total_steps: int
