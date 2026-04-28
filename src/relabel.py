"""Label and digit relabeling helpers for control experiments."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Iterable

CANONICAL_TECHNIQUES = ("naked_single", "hidden_single")


@dataclass(frozen=True)
class LabelMap:
    """Bidirectional mapping between canonical and displayed technique names."""

    naked_single: str = "naked_single"
    hidden_single: str = "hidden_single"

    @property
    def is_identity(self) -> bool:
        return (
            self.naked_single == "naked_single"
            and self.hidden_single == "hidden_single"
        )

    def display(self, canonical: str) -> str:
        if canonical == "naked_single":
            return self.naked_single
        if canonical == "hidden_single":
            return self.hidden_single
        return canonical

    def to_canonical(self, display: str) -> str | None:
        if display == self.naked_single:
            return "naked_single"
        if display == self.hidden_single:
            return "hidden_single"
        if display in CANONICAL_TECHNIQUES:
            return display
        return None

    def display_enum(self) -> list[str]:
        return [self.naked_single, self.hidden_single]

    def as_dict(self) -> dict[str, str]:
        return {
            "naked_single": self.naked_single,
            "hidden_single": self.hidden_single,
        }


def default_label_map() -> LabelMap:
    return LabelMap()


def make_label_map(
    naked_single: str | None = None,
    hidden_single: str | None = None,
) -> LabelMap:
    return LabelMap(
        naked_single=naked_single or "naked_single",
        hidden_single=hidden_single or "hidden_single",
    )


def identity_perm(size: int = 9) -> list[int]:
    return list(range(1, size + 1))


def make_digit_perm(seed: int, size: int = 9) -> list[int]:
    """Deterministically derive a permutation of ``1..size`` from ``seed``."""
    rng = random.Random(seed)
    perm = list(range(1, size + 1))
    rng.shuffle(perm)
    return perm


def is_identity_perm(perm: list[int]) -> bool:
    return list(perm) == list(range(1, len(perm) + 1))


def invert_perm(perm: list[int]) -> list[int]:
    inv = [0] * len(perm)
    for i, v in enumerate(perm):
        inv[v - 1] = i + 1
    return inv


def apply_perm_value(value: int, perm: list[int]) -> int:
    if value == 0:
        return 0
    if not 1 <= value <= len(perm):
        raise ValueError(f"value {value} outside permutation range 1..{len(perm)}")
    return perm[value - 1]


def apply_perm_board(board: list[list[int]], perm: list[int]) -> list[list[int]]:
    return [[apply_perm_value(cell, perm) for cell in row] for row in board]


def apply_perm_list(values: Iterable[int], perm: list[int]) -> list[int]:
    return [apply_perm_value(v, perm) for v in values]


def relabel_proposal_to_canonical(
    proposal: dict,
    perm: list[int],
) -> dict:
    """Convert display-space proposal values back to canonical digits."""
    inv = invert_perm(perm)
    converted = dict(proposal)
    if "value" in proposal and proposal["value"] is not None:
        converted["value"] = apply_perm_value(proposal["value"], inv)
    if "candidates" in proposal and proposal["candidates"] is not None:
        converted["candidates"] = apply_perm_list(proposal["candidates"], inv)
    return converted
