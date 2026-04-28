from __future__ import annotations

import random
from collections import Counter, defaultdict

from models import Grid, PuzzleInstance, Step


DEFAULT_SIZE = 9
DEFAULT_BOX_ROWS = 3
DEFAULT_BOX_COLS = 3


def normalize_shape(
    size: int | None = None,
    box_rows: int | None = None,
    box_cols: int | None = None,
) -> tuple[int, int, int]:
    resolved_size = DEFAULT_SIZE if size is None else size
    if box_rows is None or box_cols is None:
        presets = {
            4: (2, 2),
            6: (2, 3),
            9: (3, 3),
        }
        if resolved_size not in presets:
            raise ValueError("box_rows and box_cols are required for unsupported sizes")
        preset_rows, preset_cols = presets[resolved_size]
        box_rows = preset_rows if box_rows is None else box_rows
        box_cols = preset_cols if box_cols is None else box_cols
    if box_rows * box_cols != resolved_size:
        raise ValueError("box_rows * box_cols must equal size")
    return resolved_size, box_rows, box_cols


def digits_for_size(size: int) -> set[int]:
    return set(range(1, size + 1))


def infer_shape(grid: Grid, box_rows: int | None = None, box_cols: int | None = None) -> tuple[int, int, int]:
    size = len(grid)
    if any(len(row) != size for row in grid):
        raise ValueError("grid must be square")
    return normalize_shape(size=size, box_rows=box_rows, box_cols=box_cols)


def clone_grid(grid: Grid) -> Grid:
    return [row[:] for row in grid]


def format_grid(grid: Grid) -> str:
    return "\n".join(" ".join(str(cell) if cell else "." for cell in row) for row in grid)


def candidates(grid: Grid, row: int, col: int, box_rows: int | None = None, box_cols: int | None = None) -> set[int]:
    size, resolved_box_rows, resolved_box_cols = infer_shape(grid, box_rows=box_rows, box_cols=box_cols)
    if grid[row][col] != 0:
        return set()
    used = {
        grid[row][idx]
        for idx in range(size)
        if grid[row][idx] != 0
    }
    used |= {
        grid[idx][col]
        for idx in range(size)
        if grid[idx][col] != 0
    }
    br = (row // resolved_box_rows) * resolved_box_rows
    bc = (col // resolved_box_cols) * resolved_box_cols
    used |= {
        grid[rr][cc]
        for rr in range(br, br + resolved_box_rows)
        for cc in range(bc, bc + resolved_box_cols)
        if grid[rr][cc] != 0
    }
    return digits_for_size(size) - used


def is_complete(grid: Grid) -> bool:
    return all(cell != 0 for row in grid for cell in row)


def is_valid_grid(grid: Grid, box_rows: int | None = None, box_cols: int | None = None) -> bool:
    size, resolved_box_rows, resolved_box_cols = infer_shape(grid, box_rows=box_rows, box_cols=box_cols)
    for row in grid:
        vals = [v for v in row if v != 0]
        if len(vals) != len(set(vals)):
            return False
    for col in range(size):
        vals = [grid[row][col] for row in range(size) if grid[row][col] != 0]
        if len(vals) != len(set(vals)):
            return False
    for br in range(0, size, resolved_box_rows):
        for bc in range(0, size, resolved_box_cols):
            vals = [
                grid[r][c]
                for r in range(br, br + resolved_box_rows)
                for c in range(bc, bc + resolved_box_cols)
                if grid[r][c] != 0
            ]
            if len(vals) != len(set(vals)):
                return False
    return True


def empty_grid(size: int = DEFAULT_SIZE) -> Grid:
    return [[0 for _ in range(size)] for _ in range(size)]


def _fill_grid(grid: Grid, rng: random.Random, box_rows: int | None = None, box_cols: int | None = None) -> bool:
    size, _, _ = infer_shape(grid, box_rows=box_rows, box_cols=box_cols)
    target: tuple[int, int] | None = None
    min_count = size + 1
    for row in range(size):
        for col in range(size):
            if grid[row][col] == 0:
                opts = list(candidates(grid, row, col, box_rows=box_rows, box_cols=box_cols))
                if len(opts) < min_count:
                    min_count = len(opts)
                    target = (row, col)
    if target is None:
        return True
    row, col = target
    opts = list(candidates(grid, row, col, box_rows=box_rows, box_cols=box_cols))
    rng.shuffle(opts)
    for value in opts:
        grid[row][col] = value
        if _fill_grid(grid, rng, box_rows=box_rows, box_cols=box_cols):
            return True
        grid[row][col] = 0
    return False


def generate_solution(
    seed: int | None = None,
    size: int = DEFAULT_SIZE,
    box_rows: int = DEFAULT_BOX_ROWS,
    box_cols: int = DEFAULT_BOX_COLS,
) -> Grid:
    size, box_rows, box_cols = normalize_shape(size=size, box_rows=box_rows, box_cols=box_cols)
    rng = random.Random(seed)
    grid = empty_grid(size=size)
    if not _fill_grid(grid, rng, box_rows=box_rows, box_cols=box_cols):
        raise RuntimeError("failed to generate a complete Sudoku grid")
    return grid


def count_solutions(grid: Grid, limit: int = 2, box_rows: int | None = None, box_cols: int | None = None) -> int:
    size, _, _ = infer_shape(grid, box_rows=box_rows, box_cols=box_cols)
    board = clone_grid(grid)
    count = 0

    def backtrack() -> None:
        nonlocal count
        if count >= limit:
            return
        target: tuple[int, int] | None = None
        min_count = size + 1
        opts_cache: list[int] = []
        for row in range(size):
            for col in range(size):
                if board[row][col] == 0:
                    opts = sorted(candidates(board, row, col, box_rows=box_rows, box_cols=box_cols))
                    if not opts:
                        return
                    if len(opts) < min_count:
                        min_count = len(opts)
                        target = (row, col)
                        opts_cache = opts
        if target is None:
            count += 1
            return
        row, col = target
        for value in opts_cache:
            board[row][col] = value
            backtrack()
            board[row][col] = 0

    backtrack()
    return count


def generate_puzzle(
    clues: int = 30,
    seed: int | None = None,
    logic_only: bool = True,
    size: int = DEFAULT_SIZE,
    box_rows: int = DEFAULT_BOX_ROWS,
    box_cols: int = DEFAULT_BOX_COLS,
) -> PuzzleInstance:
    size, box_rows, box_cols = normalize_shape(size=size, box_rows=box_rows, box_cols=box_cols)
    if not 1 <= clues <= size * size:
        raise ValueError(f"clues must be between 1 and {size * size}")
    rng = random.Random(seed)
    solution = generate_solution(seed, size=size, box_rows=box_rows, box_cols=box_cols)
    puzzle = clone_grid(solution)
    cells = [(r, c) for r in range(size) for c in range(size)]
    rng.shuffle(cells)

    filled = size * size
    for row, col in cells:
        if filled <= clues:
            break
        old = puzzle[row][col]
        puzzle[row][col] = 0
        if count_solutions(puzzle, limit=2, box_rows=box_rows, box_cols=box_cols) != 1:
            puzzle[row][col] = old
            continue
        if logic_only:
            logical_board, _ = solve_with_logic(puzzle, box_rows=box_rows, box_cols=box_cols)
            if not is_complete(logical_board):
                puzzle[row][col] = old
                continue
        if puzzle[row][col] == 0:
            filled -= 1
        else:
            puzzle[row][col] = old
    return PuzzleInstance(puzzle=puzzle, solution=solution, size=size, box_rows=box_rows, box_cols=box_cols)


def _hidden_single_in_unit(
    grid: Grid, cells: list[tuple[int, int]], box_rows: int | None = None, box_cols: int | None = None
) -> tuple[int, int, int, list[int]] | None:
    digit_locs: dict[int, list[tuple[int, int]]] = defaultdict(list)
    cell_candidates: dict[tuple[int, int], set[int]] = {}
    for row, col in cells:
        if grid[row][col] != 0:
            continue
        opts = candidates(grid, row, col, box_rows=box_rows, box_cols=box_cols)
        cell_candidates[(row, col)] = opts
        for digit in opts:
            digit_locs[digit].append((row, col))
    for digit, locs in sorted(digit_locs.items()):
        if len(locs) == 1:
            row, col = locs[0]
            opts = sorted(cell_candidates[(row, col)])
            return row, col, digit, opts
    return None


def next_logical_step(grid: Grid, box_rows: int | None = None, box_cols: int | None = None) -> Step | None:
    size, resolved_box_rows, resolved_box_cols = infer_shape(grid, box_rows=box_rows, box_cols=box_cols)
    for row in range(size):
        for col in range(size):
            if grid[row][col] == 0:
                opts = sorted(candidates(grid, row, col, box_rows=resolved_box_rows, box_cols=resolved_box_cols))
                if len(opts) == 1:
                    return Step(
                        technique="naked_single",
                        row=row,
                        col=col,
                        value=opts[0],
                        candidates=opts,
                    )

    for row in range(size):
        result = _hidden_single_in_unit(
            grid,
            [(row, col) for col in range(size)],
            box_rows=resolved_box_rows,
            box_cols=resolved_box_cols,
        )
        if result is not None:
            rr, cc, value, opts = result
            return Step(
                technique="hidden_single",
                row=rr,
                col=cc,
                value=value,
                candidates=opts,
                unit_type="row",
                unit_index=row,
            )

    for col in range(size):
        result = _hidden_single_in_unit(
            grid,
            [(row, col) for row in range(size)],
            box_rows=resolved_box_rows,
            box_cols=resolved_box_cols,
        )
        if result is not None:
            rr, cc, value, opts = result
            return Step(
                technique="hidden_single",
                row=rr,
                col=cc,
                value=value,
                candidates=opts,
                unit_type="col",
                unit_index=col,
            )

    for br in range(0, size, resolved_box_rows):
        for bc in range(0, size, resolved_box_cols):
            result = _hidden_single_in_unit(
                grid,
                [
                    (row, col)
                    for row in range(br, br + resolved_box_rows)
                    for col in range(bc, bc + resolved_box_cols)
                ],
                box_rows=resolved_box_rows,
                box_cols=resolved_box_cols,
            )
            if result is not None:
                rr, cc, value, opts = result
                return Step(
                    technique="hidden_single",
                    row=rr,
                    col=cc,
                    value=value,
                    candidates=opts,
                    unit_type="box",
                    unit_index=(br // resolved_box_rows) * (size // resolved_box_cols) + (bc // resolved_box_cols),
                )
    return None


def solve_with_logic(grid: Grid, box_rows: int | None = None, box_cols: int | None = None) -> tuple[Grid, list[Step]]:
    board = clone_grid(grid)
    steps: list[Step] = []
    while True:
        step = next_logical_step(board, box_rows=box_rows, box_cols=box_cols)
        if step is None:
            break
        board[step.row][step.col] = step.value
        steps.append(step)
    return board, steps


def solve_with_backtracking(grid: Grid, box_rows: int | None = None, box_cols: int | None = None) -> Grid | None:
    size, _, _ = infer_shape(grid, box_rows=box_rows, box_cols=box_cols)
    board = clone_grid(grid)

    def backtrack() -> bool:
        target: tuple[int, int] | None = None
        min_count = size + 1
        opts_cache: list[int] = []
        for row in range(size):
            for col in range(size):
                if board[row][col] == 0:
                    opts = sorted(candidates(board, row, col, box_rows=box_rows, box_cols=box_cols))
                    if not opts:
                        return False
                    if len(opts) < min_count:
                        min_count = len(opts)
                        target = (row, col)
                        opts_cache = opts
        if target is None:
            return True
        row, col = target
        for value in opts_cache:
            board[row][col] = value
            if backtrack():
                return True
            board[row][col] = 0
        return False

    if backtrack():
        return board
    return None


def solve_canonically(grid: Grid, box_rows: int | None = None, box_cols: int | None = None) -> tuple[Grid, list[Step]]:
    size, _, _ = infer_shape(grid, box_rows=box_rows, box_cols=box_cols)
    board, steps = solve_with_logic(grid, box_rows=box_rows, box_cols=box_cols)
    if is_complete(board):
        return board, steps

    solved = solve_with_backtracking(board, box_rows=box_rows, box_cols=box_cols)
    if solved is None:
        raise ValueError("puzzle is unsatisfiable")

    residual = clone_grid(board)
    while not is_complete(residual):
        target: tuple[int, int] | None = None
        min_count = size + 1
        opts_cache: list[int] = []
        for row in range(size):
            for col in range(size):
                if residual[row][col] == 0:
                    opts = sorted(candidates(residual, row, col, box_rows=box_rows, box_cols=box_cols))
                    if len(opts) < min_count:
                        min_count = len(opts)
                        target = (row, col)
                        opts_cache = opts
        if target is None:
            break
        row, col = target
        value = solved[row][col]
        residual[row][col] = value
        steps.append(
            Step(
                technique="guess",
                row=row,
                col=col,
                value=value,
                candidates=opts_cache,
            )
        )
    return residual, steps


def difficulty_signature(steps: list[Step]) -> dict[str, int]:
    counts = Counter(step.technique for step in steps)
    return dict(sorted(counts.items()))
