# SPDX-License-Identifier: Apache-2.0
"""Automatic judges for short evaluation cases.

A case passes or fails by an exact string, a substring, a regular expression,
or a list of those checks. There is no model-graded score.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path

ROLES = frozenset({"system", "user", "assistant"})


def normalize_exact(text: str) -> str:
    """Strip surrounding space and one matching pair of quotes or backticks."""
    value = text.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'", "`"}:
        return value[1:-1].strip()
    return value


def judge(text: str, spec: Mapping) -> tuple[bool, str]:
    """Return whether ``text`` satisfies ``spec`` and a short explanation."""
    if not isinstance(spec, Mapping):
        raise ValueError("judge spec must be an object")
    kind = spec.get("type")
    if kind == "exact":
        expected = spec.get("value")
        if not isinstance(expected, str):
            raise ValueError("exact judge requires a string value")
        actual = normalize_exact(text)
        wanted = normalize_exact(expected)
        if actual == wanted:
            return True, f"exact match {actual!r}"
        return False, f"exact {actual!r} != {wanted!r}"
    if kind == "contains":
        needle = spec.get("value")
        if not isinstance(needle, str) or needle == "":
            raise ValueError("contains judge requires a non-empty string value")
        haystack = text.casefold() if spec.get("ignore_case") else text
        probe = needle.casefold() if spec.get("ignore_case") else needle
        if probe in haystack:
            return True, f"contains {needle!r}"
        return False, f"did not contain {needle!r}"
    if kind == "regex":
        pattern = spec.get("pattern")
        if not isinstance(pattern, str) or pattern == "":
            raise ValueError("regex judge requires a non-empty pattern")
        flags = re.MULTILINE
        if spec.get("ignore_case"):
            flags |= re.IGNORECASE
        try:
            compiled = re.compile(pattern, flags)
        except re.error as exc:
            raise ValueError(f"invalid regex: {exc}") from exc
        if compiled.search(text) is not None:
            return True, "regex matched"
        return False, "regex did not match"
    if kind == "all":
        checks = spec.get("checks")
        if not isinstance(checks, list) or not checks:
            raise ValueError("all judge requires a non-empty checks list")
        for index, check in enumerate(checks):
            ok, detail = judge(text, check)
            if not ok:
                return False, f"check {index} failed: {detail}"
        return True, "all checks passed"
    raise ValueError(f"unknown judge type: {kind!r}")


def validate_judge(spec: Mapping) -> None:
    """Raise ``ValueError`` when a judge spec cannot be executed."""
    if not isinstance(spec, Mapping):
        raise ValueError("judge spec must be an object")
    kind = spec.get("type")
    if kind == "exact":
        if not isinstance(spec.get("value"), str):
            raise ValueError("exact judge requires a string value")
        return
    if kind == "contains":
        value = spec.get("value")
        if not isinstance(value, str) or value == "":
            raise ValueError("contains judge requires a non-empty string value")
        return
    if kind == "regex":
        pattern = spec.get("pattern")
        if not isinstance(pattern, str) or pattern == "":
            raise ValueError("regex judge requires a non-empty pattern")
        flags = re.IGNORECASE if spec.get("ignore_case") else 0
        try:
            re.compile(pattern, flags)
        except re.error as exc:
            raise ValueError(f"invalid regex: {exc}") from exc
        return
    if kind == "all":
        checks = spec.get("checks")
        if not isinstance(checks, list) or not checks:
            raise ValueError("all judge requires a non-empty checks list")
        for check in checks:
            validate_judge(check)
        return
    raise ValueError(f"unknown judge type: {kind!r}")


def validate_case(case: Mapping, *, line_no: int | None = None) -> None:
    prefix = f"line {line_no}: " if line_no is not None else ""
    if not isinstance(case, Mapping):
        raise ValueError(f"{prefix}case must be an object")
    case_id = case.get("id")
    if not isinstance(case_id, str) or not case_id.strip():
        raise ValueError(f"{prefix}case id must be a non-empty string")
    messages = case.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError(f"{prefix}{case_id}: messages must be a non-empty list")
    saw_user = False
    for message in messages:
        if not isinstance(message, Mapping):
            raise ValueError(f"{prefix}{case_id}: each message must be an object")
        if message.get("role") not in ROLES:
            raise ValueError(f"{prefix}{case_id}: unsupported message role")
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"{prefix}{case_id}: message content must be a non-empty string")
        if message.get("role") == "user":
            saw_user = True
    if not saw_user:
        raise ValueError(f"{prefix}{case_id}: a case needs a user message")
    if "judge" not in case:
        raise ValueError(f"{prefix}{case_id}: missing judge")
    try:
        validate_judge(case["judge"])
    except ValueError as exc:
        raise ValueError(f"{prefix}{case_id}: {exc}") from exc
    if "max_tokens" in case:
        max_tokens = case["max_tokens"]
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int):
            raise ValueError(f"{prefix}{case_id}: max_tokens must be an integer")
        if max_tokens < 1 or max_tokens > 256:
            raise ValueError(f"{prefix}{case_id}: max_tokens must be from 1 to 256")


def load_cases(path: Path) -> list[dict]:
    """Load JSONL cases. Blank lines are ignored. Duplicate ids are an error."""
    cases: list[dict] = []
    seen: set[str] = set()
    text = path.read_text(encoding="utf-8")
    for line_no, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            case = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
        validate_case(case, line_no=line_no)
        case_id = case["id"]
        if case_id in seen:
            raise ValueError(f"duplicate case id {case_id}")
        seen.add(case_id)
        cases.append(case)
    if not cases:
        raise ValueError(f"{path} has no cases")
    return cases
