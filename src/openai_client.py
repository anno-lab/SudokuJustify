from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

from relabel import (
    LabelMap,
    apply_perm_board,
    apply_perm_list,
    default_label_map,
    identity_perm,
    is_identity_perm,
    relabel_proposal_to_canonical,
)
from sudoku import (
    DEFAULT_BOX_COLS,
    DEFAULT_BOX_ROWS,
    DEFAULT_SIZE,
    candidates,
    clone_grid,
    format_grid,
    is_complete,
    solve_canonically,
)
from verify import apply_step, parse_grid, step_from_payload, validate_single_step

DEFAULT_MODEL = "gpt-5.4"
DEFAULT_OPENAI_URL = "https://api.openai.com/v1/responses"
DEFAULT_REASONING_EFFORT = "none"
DEFAULT_ROLLOUT_MODE = "strict"
DEFAULT_CANDIDATE_MODE = "model"
EventLogger = Callable[[dict], None]
ProgressLogger = Callable[[str], None]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def append_jsonl(path: str | Path, event: dict) -> None:
    log_path = Path(path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, ensure_ascii=False) + "\n")


def build_jsonl_logger(path: str | Path) -> EventLogger:
    def log(event: dict) -> None:
        append_jsonl(path, event)

    return log


def format_oracle_candidates(board: list[list[int]], box_rows: int, box_cols: int) -> str:
    lines: list[str] = []
    size = len(board)
    for row in range(size):
        for col in range(size):
            if board[row][col] != 0:
                continue
            actual = sorted(candidates(board, row, col, box_rows=box_rows, box_cols=box_cols))
            lines.append(f"r{row}c{col}: {actual}")
    return "\n".join(lines)


def apply_oracle_candidates(
    board: list[list[int]],
    proposal: dict,
    box_rows: int,
    box_cols: int,
) -> tuple[dict, list[int]]:
    oracle = sorted(candidates(board, proposal["row"], proposal["col"], box_rows=box_rows, box_cols=box_cols))
    updated = dict(proposal)
    updated["candidates"] = oracle
    return updated, oracle


def build_candidate_prompt(
    board_text: str,
    size: int,
    box_rows: int,
    box_cols: int,
    candidate_mode: str = DEFAULT_CANDIDATE_MODE,
    label_map: LabelMap | None = None,
) -> str:
    label_map = label_map or default_label_map()
    board = parse_grid(board_text, size=size)
    oracle_rules = ""
    oracle_block = ""
    if candidate_mode == "oracle":
        oracle_rules = (
            "- use the provided oracle candidates\n"
            "- do not infer candidates yourself\n"
            "- copy the exact candidate list for the chosen cell\n"
        )
        oracle_block = f"\nOracle candidates:\n{format_oracle_candidates(board, box_rows=box_rows, box_cols=box_cols)}\n"
    naked = label_map.naked_single
    hidden = label_map.hidden_single
    return f"""Return JSON only.

Task:
Find the first valid next Sudoku proposal and stop immediately.

Rules:
- no guessing
- no backtracking
- use 0-based row and col
- include full candidates
- allowed logic definitions:
  - {naked}: the chosen cell has exactly one legal candidate
  - {hidden}: the chosen value is a legal candidate in the chosen cell, and within some row/col/box that value appears in candidates of exactly one cell
- if a cell has two or more legal candidates, it is not a {naked}
- stop as soon as you find one valid move
- do not compare multiple moves
- do not continue searching after finding one valid move
- no analysis
- board size {size}x{size}
- box shape {box_rows}x{box_cols}
{oracle_rules}

Output:
{{"proposal":{{"row":R,"col":C,"value":V,"candidates":[...]}},"failure":null}}

If no move exists:
{{"proposal":null,"failure":"unsupported"}}

{oracle_block}Board:
{format_grid(board)}
"""


def build_technique_prompt(
    board_text: str,
    proposal: dict,
    size: int,
    box_rows: int,
    box_cols: int,
    label_map: LabelMap | None = None,
) -> str:
    label_map = label_map or default_label_map()
    board = parse_grid(board_text, size=size)
    naked = label_map.naked_single
    hidden = label_map.hidden_single
    return f"""Return JSON only.

Task:
Classify one verified Sudoku proposal.

Rules:
- allowed techniques: {naked}, {hidden}
- do not change row, col, value, or candidates
- strict definitions:
  - {naked}: the proposal cell has exactly one legal candidate, equal to the placed value
  - {hidden}: the proposal value may be one of multiple candidates in the proposal cell, but within one row/col/box that value is possible in exactly one cell
  - if the proposal cell has two or more legal candidates, do not call it {naked}
- if {naked}: unit_type=null, unit_index=null
- if {hidden}: unit_type is row/col/box and unit_index is 0-based
- board size {size}x{size}
- box shape {box_rows}x{box_cols}

Output:
{{"classification":{{"technique":"{naked}","unit_type":null,"unit_index":null}},"failure":null}}

If neither technique applies:
{{"classification":null,"failure":"unsupported"}}

Board:
{format_grid(board)}

Proposal:
{json.dumps(proposal, ensure_ascii=False)}
"""


def candidate_schema() -> dict:
    return {
        "type": "json_schema",
        "name": "sudoku_step_proposal",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "proposal": {
                    "anyOf": [
                        {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "row": {"type": "integer", "minimum": 0},
                                "col": {"type": "integer", "minimum": 0},
                                "value": {"type": "integer", "minimum": 1},
                                "candidates": {
                                    "type": "array",
                                    "items": {"type": "integer", "minimum": 1},
                                },
                            },
                            "required": ["row", "col", "value", "candidates"],
                        },
                        {"type": "null"},
                    ]
                },
                "failure": {
                    "anyOf": [
                        {"type": "string"},
                        {"type": "null"},
                    ]
                },
            },
            "required": ["proposal", "failure"],
        },
    }


def technique_schema(label_map: LabelMap | None = None) -> dict:
    label_map = label_map or default_label_map()
    return {
        "type": "json_schema",
        "name": "sudoku_step_technique",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "classification": {
                    "anyOf": [
                        {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "technique": {
                                    "type": "string",
                                    "enum": label_map.display_enum(),
                                },
                                "unit_type": {
                                    "anyOf": [
                                        {
                                            "type": "string",
                                            "enum": ["row", "col", "box"],
                                        },
                                        {"type": "null"},
                                    ]
                                },
                                "unit_index": {
                                    "anyOf": [
                                        {"type": "integer", "minimum": 0},
                                        {"type": "null"},
                                    ]
                                },
                            },
                            "required": ["technique", "unit_type", "unit_index"],
                        },
                        {"type": "null"},
                    ]
                },
                "failure": {
                    "anyOf": [
                        {"type": "string"},
                        {"type": "null"},
                    ]
                },
            },
            "required": ["classification", "failure"],
        },
    }


def extract_chat_completion_text(data: dict) -> str:
    choices = data.get("choices", [])
    if not choices:
        return ""
    message = choices[0].get("message", {})
    content = message.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "text":
                parts.append(item.get("text", ""))
        return "".join(parts).strip()
    return ""


def is_official_openai_url(url: str) -> bool:
    netloc = urlparse(url).netloc.lower()
    return netloc == "api.openai.com" or netloc.endswith(".api.openai.com")


def should_use_chat_completions(
    url: str,
    think: bool,
    thinking_token_budget: int | None = None,
) -> bool:
    return (think or thinking_token_budget is not None) and not is_official_openai_url(url)


def schema_to_response_format(schema: dict) -> dict:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": schema.get("name", "structured_output"),
            "schema": schema["schema"],
        },
    }


def call_chatgpt(
    prompt: str,
    schema: dict,
    model: str = DEFAULT_MODEL,
    url: str = DEFAULT_OPENAI_URL,
    temperature: float = 0.0,
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    think: bool = False,
    thinking_token_budget: int | None = None,
    event_logger: EventLogger | None = None,
    request_id: str | None = None,
    phase: str | None = None,
) -> str:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")

    if should_use_chat_completions(url, think, thinking_token_budget):
        return call_openai_chat_completion(
            prompt=prompt,
            schema=schema,
            model=model,
            url=url.replace("/v1/responses", "/v1/chat/completions"),
            temperature=temperature,
            thinking_token_budget=thinking_token_budget,
            event_logger=event_logger,
            request_id=request_id,
            phase=phase,
        )

    payload = {
        "model": model,
        "input": [
            {
                "role": "system",
                "content": "You are a precise Sudoku reasoning engine. Output JSON only.",
            },
            {"role": "user", "content": prompt},
        ],
        "text": {"format": schema},
    }
    if reasoning_effort and reasoning_effort != "none":
        payload["reasoning"] = {"effort": reasoning_effort}
    started_at = time.perf_counter()
    if event_logger is not None:
        event_logger(
            {
                "event": "request_started",
                "timestamp": utc_now_iso(),
                "request_id": request_id,
                "model": model,
                "url": url,
                "phase": phase,
                "temperature": temperature,
                "reasoning_effort": reasoning_effort,
                "prompt_chars": len(prompt),
                "prompt": prompt,
            }
        )
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        if event_logger is not None:
            event_logger(
                {
                    "event": "request_failed",
                    "timestamp": utc_now_iso(),
                    "request_id": request_id,
                    "model": model,
                    "url": url,
                    "phase": phase,
                    "elapsed_seconds": round(time.perf_counter() - started_at, 3),
                    "error": str(exc),
                    "error_body": error_body,
                }
            )
        raise RuntimeError(f"failed to call OpenAI at {url}: {exc} | body={error_body}") from exc
    except urllib.error.URLError as exc:
        if event_logger is not None:
            event_logger(
                {
                    "event": "request_failed",
                    "timestamp": utc_now_iso(),
                    "request_id": request_id,
                    "model": model,
                    "url": url,
                    "phase": phase,
                    "elapsed_seconds": round(time.perf_counter() - started_at, 3),
                    "error": str(exc),
                }
            )
        raise RuntimeError(f"failed to call OpenAI at {url}: {exc}") from exc

    data = json.loads(body)
    text = extract_output_text(data)
    if not text:
        if event_logger is not None:
            event_logger(
                {
                    "event": "request_failed",
                    "timestamp": utc_now_iso(),
                    "request_id": request_id,
                    "model": model,
                    "url": url,
                    "phase": phase,
                    "elapsed_seconds": round(time.perf_counter() - started_at, 3),
                    "error": "OpenAI returned an empty response",
                    "error_body": body[:4000],
                }
            )
        raise RuntimeError("OpenAI returned an empty response")
    if event_logger is not None:
        usage = data.get("usage", {})
        event_logger(
            {
                "event": "request_finished",
                "timestamp": utc_now_iso(),
                "request_id": request_id,
                "model": model,
                "url": url,
                "phase": phase,
                "elapsed_seconds": round(time.perf_counter() - started_at, 3),
                "response_id": data.get("id"),
                "response_chars": len(text),
                "response_text": text,
                "usage": usage,
            }
        )
    return text


def call_openai_chat_completion(
    prompt: str,
    schema: dict,
    model: str = DEFAULT_MODEL,
    url: str = DEFAULT_OPENAI_URL.replace("/v1/responses", "/v1/chat/completions"),
    temperature: float = 0.0,
    thinking_token_budget: int | None = None,
    event_logger: EventLogger | None = None,
    request_id: str | None = None,
    phase: str | None = None,
) -> str:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")

    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "You are a precise Sudoku reasoning engine. Output JSON only.",
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "response_format": schema_to_response_format(schema),
        "chat_template_kwargs": {"enable_thinking": True},
    }
    if thinking_token_budget is not None:
        payload["thinking_token_budget"] = thinking_token_budget
    started_at = time.perf_counter()
    if event_logger is not None:
        event_logger(
            {
                "event": "request_started",
                "timestamp": utc_now_iso(),
                "request_id": request_id,
                "model": model,
                "url": url,
                "phase": phase,
                "temperature": temperature,
                "reasoning_effort": None,
                "think": True,
                "thinking_token_budget": thinking_token_budget,
                "prompt_chars": len(prompt),
                "prompt": prompt,
            }
        )
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        if event_logger is not None:
            event_logger(
                {
                    "event": "request_failed",
                    "timestamp": utc_now_iso(),
                    "request_id": request_id,
                    "model": model,
                    "url": url,
                    "phase": phase,
                    "elapsed_seconds": round(time.perf_counter() - started_at, 3),
                    "error": str(exc),
                    "error_body": error_body,
                }
            )
        raise RuntimeError(f"failed to call OpenAI-compatible chat completions at {url}: {exc} | body={error_body}") from exc
    except urllib.error.URLError as exc:
        if event_logger is not None:
            event_logger(
                {
                    "event": "request_failed",
                    "timestamp": utc_now_iso(),
                    "request_id": request_id,
                    "model": model,
                    "url": url,
                    "phase": phase,
                    "elapsed_seconds": round(time.perf_counter() - started_at, 3),
                    "error": str(exc),
                }
            )
        raise RuntimeError(f"failed to call OpenAI-compatible chat completions at {url}: {exc}") from exc

    data = json.loads(body)
    text = extract_chat_completion_text(data)
    if not text:
        if event_logger is not None:
            event_logger(
                {
                    "event": "request_failed",
                    "timestamp": utc_now_iso(),
                    "request_id": request_id,
                    "model": model,
                    "url": url,
                    "phase": phase,
                    "elapsed_seconds": round(time.perf_counter() - started_at, 3),
                    "error": "OpenAI-compatible chat completions returned an empty response",
                    "error_body": body[:4000],
                }
            )
        raise RuntimeError("OpenAI-compatible chat completions returned an empty response")
    if event_logger is not None:
        usage = data.get("usage", {})
        event_logger(
            {
                "event": "request_finished",
                "timestamp": utc_now_iso(),
                "request_id": request_id,
                "model": model,
                "url": url,
                "phase": phase,
                "elapsed_seconds": round(time.perf_counter() - started_at, 3),
                "response_id": data.get("id"),
                "response_chars": len(text),
                "response_text": text,
                "usage": usage,
                "think": True,
            }
        )
    return text


def validate_proposal(
    board: list[list[int]],
    proposal: dict,
    step_index: int,
    box_rows: int,
    box_cols: int,
    candidate_mode: str = DEFAULT_CANDIDATE_MODE,
) -> list[dict]:
    issues: list[dict] = []
    size = len(board)
    row = proposal["row"]
    col = proposal["col"]
    value = proposal["value"]
    claimed = sorted(proposal.get("candidates", []))
    if not (0 <= row < size and 0 <= col < size):
        issues.append(
            {
                "kind": "index_error",
                "message": "Proposed step points outside the grid.",
                "step_index": step_index,
            }
        )
        return issues
    if board[row][col] != 0:
        issues.append(
            {
                "kind": "overwrite",
                "message": "Proposed step tries to fill a cell that is already fixed.",
                "step_index": step_index,
            }
        )
        return issues
    actual = sorted(candidates(board, row, col, box_rows=box_rows, box_cols=box_cols))
    if candidate_mode == "model":
        if not claimed:
            issues.append(
                {
                    "kind": "missing_candidates",
                    "message": "Proposal must include an explicit candidate list.",
                    "step_index": step_index,
                }
            )
        elif claimed != actual:
            issues.append(
                {
                    "kind": "candidate_mismatch",
                    "message": f"Claimed candidates {claimed} do not match actual candidates {actual}.",
                    "step_index": step_index,
                }
            )
    if value not in actual:
        issues.append(
            {
                "kind": "illegal_value",
                "message": f"Value {value} violates row/column/box constraints.",
                "step_index": step_index,
            }
        )
    return issues


def fill_ratio(board: list[list[int]]) -> float:
    size = len(board)
    filled = sum(1 for row in board for cell in row if cell != 0)
    return filled / float(size * size)


def aggregate_step_metrics(step_outcomes: list[dict]) -> dict:
    by_step: dict[int, dict[str, int]] = {}
    fill_bins = {
        "0.00-0.25": {"count": 0, "proposal_correct": 0, "technique_correct": 0, "value_correct": 0},
        "0.25-0.50": {"count": 0, "proposal_correct": 0, "technique_correct": 0, "value_correct": 0},
        "0.50-0.75": {"count": 0, "proposal_correct": 0, "technique_correct": 0, "value_correct": 0},
        "0.75-1.00": {"count": 0, "proposal_correct": 0, "technique_correct": 0, "value_correct": 0},
    }
    for outcome in step_outcomes:
        idx = outcome["step_index"]
        bucket = by_step.setdefault(
            idx,
            {"count": 0, "proposal_correct": 0, "technique_correct": 0, "value_correct": 0},
        )
        bucket["count"] += 1
        bucket["proposal_correct"] += int(outcome["proposal_correct"])
        bucket["technique_correct"] += int(outcome["technique_correct"])
        bucket["value_correct"] += int(outcome["value_correct"])

        ratio = outcome["fill_ratio_before"]
        if ratio < 0.25:
            fill_key = "0.00-0.25"
        elif ratio < 0.50:
            fill_key = "0.25-0.50"
        elif ratio < 0.75:
            fill_key = "0.50-0.75"
        else:
            fill_key = "0.75-1.00"
        fill_bins[fill_key]["count"] += 1
        fill_bins[fill_key]["proposal_correct"] += int(outcome["proposal_correct"])
        fill_bins[fill_key]["technique_correct"] += int(outcome["technique_correct"])
        fill_bins[fill_key]["value_correct"] += int(outcome["value_correct"])

    def with_rates(bucket: dict[str, int]) -> dict[str, float | int]:
        count = bucket["count"]
        return {
            **bucket,
            "proposal_correct_rate": (bucket["proposal_correct"] / count) if count else 0.0,
            "technique_correct_rate": (bucket["technique_correct"] / count) if count else 0.0,
            "value_correct_rate": (bucket["value_correct"] / count) if count else 0.0,
        }

    return {
        "by_step": {str(idx): with_rates(bucket) for idx, bucket in sorted(by_step.items())},
        "by_fill_ratio": {key: with_rates(bucket) for key, bucket in fill_bins.items()},
    }


def solve_puzzle_with_chatgpt(
    puzzle_path: str | Path,
    output_path: str | Path,
    model: str = DEFAULT_MODEL,
    url: str = DEFAULT_OPENAI_URL,
    temperature: float = 0.0,
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    think: bool = False,
    thinking_token_budget: int | None = None,
    rollout_mode: str = DEFAULT_ROLLOUT_MODE,
    candidate_mode: str = DEFAULT_CANDIDATE_MODE,
    event_logger: EventLogger | None = None,
    request_id: str | None = None,
    progress_logger: ProgressLogger | None = None,
    size: int = DEFAULT_SIZE,
    box_rows: int = DEFAULT_BOX_ROWS,
    box_cols: int = DEFAULT_BOX_COLS,
    label_map: LabelMap | None = None,
    digit_perm: list[int] | None = None,
) -> dict:
    label_map = label_map or default_label_map()
    if digit_perm is None:
        digit_perm = identity_perm(size)
    elif len(digit_perm) != size:
        raise ValueError(f"digit_perm length {len(digit_perm)} does not match size {size}")
    perm_active = not is_identity_perm(digit_perm)

    initial_board = parse_grid(Path(puzzle_path).read_text(), size=size)
    board = clone_grid(initial_board)
    solution, _ = solve_canonically(initial_board, box_rows=box_rows, box_cols=box_cols)
    steps: list[dict] = []
    step_outcomes: list[dict] = []
    step_index = 0
    failure: str | None = None
    failure_issues: list[dict] = []

    while not is_complete(board):
        display_board = apply_perm_board(board, digit_perm) if perm_active else board
        proposal_prompt = build_candidate_prompt(
            format_grid(display_board),
            size=size,
            box_rows=box_rows,
            box_cols=box_cols,
            candidate_mode=candidate_mode,
            label_map=label_map,
        )
        if progress_logger is not None:
            progress_logger(f"step {step_index}: requesting proposal")
            progress_logger(f"step {step_index}: proposal prompt follows\n{proposal_prompt}")
        proposal_text = call_chatgpt(
            prompt=proposal_prompt,
            schema=candidate_schema(),
            model=model,
            url=url,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
            think=think,
            thinking_token_budget=thinking_token_budget,
            event_logger=event_logger,
            request_id=f"{request_id or 'request'}:step_{step_index:03d}:proposal",
            phase="proposal",
        )
        if progress_logger is not None:
            progress_logger(f"step {step_index}: proposal response\n{proposal_text}")
        proposal_data = json.loads(proposal_text)
        proposal = proposal_data.get("proposal")
        if proposal is not None and perm_active:
            proposal = relabel_proposal_to_canonical(proposal, digit_perm)
        fill_before = fill_ratio(board)
        if proposal is None:
            failure = proposal_data.get("failure", "unsupported")
            if progress_logger is not None:
                progress_logger(
                    f"step {step_index}: proposal stopped with failure={failure}"
                )
            step_outcomes.append(
                {
                    "step_index": step_index,
                    "fill_ratio_before": fill_before,
                    "proposal_correct": False,
                    "technique_correct": False,
                    "value_correct": False,
                    "accepted": False,
                    "accepted_mode": "stopped",
                    "issues": [{"kind": failure, "message": f"Model returned no proposal with failure={failure}.", "step_index": step_index}],
                }
            )
            break

        raw_candidates = proposal.get("candidates", [])
        if candidate_mode == "oracle":
            proposal, oracle_candidates = apply_oracle_candidates(
                board,
                proposal,
                box_rows=box_rows,
                box_cols=box_cols,
            )
            if event_logger is not None and sorted(raw_candidates) != oracle_candidates:
                event_logger(
                    {
                        "event": "oracle_candidates_applied",
                        "timestamp": utc_now_iso(),
                        "request_id": request_id,
                        "step_index": step_index,
                        "row": proposal["row"],
                        "col": proposal["col"],
                        "claimed_candidates": raw_candidates,
                        "oracle_candidates": oracle_candidates,
                    }
                )
        proposal_issues = validate_proposal(
            board,
            proposal,
            step_index,
            box_rows=box_rows,
            box_cols=box_cols,
            candidate_mode=candidate_mode,
        )
        size_n = len(board)
        row = proposal["row"]
        col = proposal["col"]
        value = proposal["value"]
        in_bounds = 0 <= row < size_n and 0 <= col < size_n
        value_correct = in_bounds and board[row][col] == 0 and solution[row][col] == value
        proposal_correct = len(proposal_issues) == 0
        if proposal_issues and not (rollout_mode == "lenient-value" and value_correct):
            failure = "invalid_proposal"
            failure_issues = proposal_issues
            if progress_logger is not None:
                progress_logger(
                    f"step {step_index}: rejected proposal "
                    f"r{proposal['row']}c{proposal['col']}={proposal['value']} "
                    f"reason={proposal_issues[0]['kind']}"
                )
            if event_logger is not None:
                event_logger(
                    {
                        "event": "proposal_rejected",
                        "timestamp": utc_now_iso(),
                        "request_id": request_id,
                        "step_index": step_index,
                        "proposal": proposal,
                        "issues": proposal_issues,
                    }
                )
            step_outcomes.append(
                {
                    "step_index": step_index,
                    "fill_ratio_before": fill_before,
                    "proposal_correct": proposal_correct,
                    "technique_correct": False,
                    "value_correct": value_correct,
                    "accepted": False,
                    "accepted_mode": "stopped",
                    "issues": proposal_issues,
                }
            )
            break

        if perm_active:
            display_board_for_tech = apply_perm_board(board, digit_perm)
            display_proposal = dict(proposal)
            display_proposal["value"] = apply_perm_list([proposal["value"]], digit_perm)[0]
            display_proposal["candidates"] = apply_perm_list(
                proposal.get("candidates", []), digit_perm
            )
        else:
            display_board_for_tech = board
            display_proposal = proposal
        technique_prompt = build_technique_prompt(
            format_grid(display_board_for_tech),
            proposal=display_proposal,
            size=size,
            box_rows=box_rows,
            box_cols=box_cols,
            label_map=label_map,
        )
        if progress_logger is not None:
            progress_logger(f"step {step_index}: requesting technique")
            progress_logger(f"step {step_index}: technique prompt follows\n{technique_prompt}")
        technique_text = call_chatgpt(
            prompt=technique_prompt,
            schema=technique_schema(label_map=label_map),
            model=model,
            url=url,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
            think=think,
            thinking_token_budget=thinking_token_budget,
            event_logger=event_logger,
            request_id=f"{request_id or 'request'}:step_{step_index:03d}:technique",
            phase="technique",
        )
        if progress_logger is not None:
            progress_logger(f"step {step_index}: technique response\n{technique_text}")
        technique_data = json.loads(technique_text)
        classification = technique_data.get("classification")
        if classification is None:
            failure = technique_data.get("failure", "unsupported")
            failure_issues = []
            if progress_logger is not None:
                progress_logger(
                    f"step {step_index}: technique stopped with failure={failure}"
                )
            step_outcomes.append(
                {
                    "step_index": step_index,
                    "fill_ratio_before": fill_before,
                    "proposal_correct": True,
                    "technique_correct": False,
                    "value_correct": value_correct,
                    "accepted": False,
                    "accepted_mode": "stopped",
                    "issues": [{"kind": failure, "message": f"Model returned no technique classification with failure={failure}.", "step_index": step_index}],
                }
            )
            break

        canonical_technique = label_map.to_canonical(classification["technique"])
        if canonical_technique is None:
            canonical_technique = classification["technique"]
        classification = dict(classification)
        classification["technique"] = canonical_technique

        combined_payload = {
            "step": {
                "technique": classification["technique"],
                "row": proposal["row"],
                "col": proposal["col"],
                "value": proposal["value"],
                "candidates": proposal["candidates"],
                "unit_type": classification["unit_type"],
                "unit_index": classification["unit_index"],
            }
        }
        step = step_from_payload(combined_payload)
        assert step is not None
        issues = validate_single_step(
            board, step, step_index, box_rows=box_rows, box_cols=box_cols
        )
        technique_correct = len(issues) == 0
        soft_accept = rollout_mode == "lenient-value" and value_correct
        if issues and not soft_accept:
            failure = "invalid_step"
            failure_issues = [
                {
                    "kind": issue.kind,
                    "message": issue.message,
                    "step_index": issue.step_index,
                }
                for issue in issues
            ]
            if progress_logger is not None:
                progress_logger(
                    f"step {step_index}: rejected {step.technique} "
                    f"r{step.row}c{step.col}={step.value} reason={issues[0].kind}"
                )
            if event_logger is not None:
                event_logger(
                    {
                        "event": "step_rejected",
                        "timestamp": utc_now_iso(),
                        "request_id": request_id,
                        "step_index": step_index,
                        "proposal": proposal,
                        "classification": classification,
                        "issues": [
                            {
                                "kind": issue.kind,
                                "message": issue.message,
                                "step_index": issue.step_index,
                            }
                            for issue in issues
                        ],
                    }
                )
            step_outcomes.append(
                {
                    "step_index": step_index,
                    "fill_ratio_before": fill_before,
                    "proposal_correct": proposal_correct,
                    "technique_correct": technique_correct,
                    "value_correct": value_correct,
                    "accepted": False,
                    "accepted_mode": "stopped",
                    "issues": [
                        {
                            "kind": issue.kind,
                            "message": issue.message,
                            "step_index": issue.step_index,
                        }
                        for issue in issues
                    ],
                }
            )
            break

        board = apply_step(board, step)
        step_payload = {
            "technique": step.technique,
            "row": step.row,
            "col": step.col,
            "value": step.value,
            "candidates": step.candidates,
            "unit_type": step.unit_type,
            "unit_index": step.unit_index,
        }
        steps.append(step_payload)
        if progress_logger is not None:
            if issues:
                progress_logger(
                    f"step {step_index}: soft-accepted value "
                    f"r{step.row}c{step.col}={step.value} despite technique error={issues[0].kind}"
                )
            else:
                progress_logger(
                    f"step {step_index}: accepted {step.technique} "
                    f"r{step.row}c{step.col}={step.value}"
                )
        if event_logger is not None:
            event_logger(
                {
                    "event": "step_accepted",
                    "timestamp": utc_now_iso(),
                    "request_id": request_id,
                    "step_index": step_index,
                    "proposal": proposal,
                    "classification": classification,
                    "step": step_payload,
                }
            )
            if issues:
                event_logger(
                    {
                        "event": "step_soft_accepted",
                        "timestamp": utc_now_iso(),
                        "request_id": request_id,
                        "step_index": step_index,
                        "proposal": proposal,
                        "classification": classification,
                        "issues": [
                            {
                                "kind": issue.kind,
                                "message": issue.message,
                                "step_index": issue.step_index,
                            }
                            for issue in issues
                        ],
                    }
                )
        step_outcomes.append(
            {
                "step_index": step_index,
                "fill_ratio_before": fill_before,
                "proposal_correct": proposal_correct,
                "technique_correct": technique_correct,
                "value_correct": value_correct,
                "accepted": True,
                "accepted_mode": "strict" if not issues else "lenient-value",
                "issues": [
                    {
                        "kind": issue.kind,
                        "message": issue.message,
                        "step_index": issue.step_index,
                    }
                    for issue in issues
                ],
            }
        )
        step_index += 1

    result = {
        "final_grid": board if is_complete(board) else None,
        "partial_grid": board,
        "steps": steps,
        "failure": failure,
        "failure_issues": failure_issues,
        "rollout_mode": rollout_mode,
        "candidate_mode": candidate_mode,
        "label_map": label_map.as_dict(),
        "digit_perm": list(digit_perm),
        "step_outcomes": step_outcomes,
        "step_metrics": aggregate_step_metrics(step_outcomes),
    }
    Path(output_path).write_text(json.dumps(result, ensure_ascii=False, indent=2))
    return result
