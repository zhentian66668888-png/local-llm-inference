# SPDX-License-Identifier: Apache-2.0
"""Judge behavior for exact, contains, regex, and combined checks."""

import pytest

from local_llm_inference.judge import judge, normalize_exact


def test_normalize_exact_strips_one_pair_of_wrapping_quotes():
    assert normalize_exact("  pong  ") == "pong"
    assert normalize_exact('"pong"') == "pong"
    assert normalize_exact("`cba`") == "cba"
    assert normalize_exact("1, 2, 3") == "1, 2, 3"


def test_exact_contains_and_regex():
    ok, _ = judge("pong", {"type": "exact", "value": "pong"})
    assert ok
    ok, detail = judge("Pong", {"type": "exact", "value": "pong"})
    assert not ok
    assert "Pong" in detail

    ok, _ = judge("The city is Paris.", {"type": "contains", "value": "Paris"})
    assert ok
    ok, _ = judge("Hola!", {"type": "contains", "value": "hola", "ignore_case": True})
    assert ok
    ok, _ = judge("Hola!", {"type": "contains", "value": "hola"})
    assert not ok

    ok, _ = judge("1945", {"type": "regex", "pattern": r"\b1945\b"})
    assert ok
    ok, _ = judge("about 19450", {"type": "regex", "pattern": r"\b1945\b"})
    assert not ok
    ok, _ = judge('{"ok": true}', {"type": "regex", "pattern": r'\A\s*\{\s*"ok"\s*:\s*true\s*\}\s*\Z'})
    assert ok


def test_all_checks_require_every_item():
    spec = {
        "type": "all",
        "checks": [
            {"type": "contains", "value": "red", "ignore_case": True},
            {"type": "contains", "value": "blue", "ignore_case": True},
        ],
    }
    ok, _ = judge("Red and blue", spec)
    assert ok
    ok, detail = judge("Red only", spec)
    assert not ok
    assert "check 1" in detail


def test_unknown_judge_is_an_error():
    with pytest.raises(ValueError):
        judge("x", {"type": "score", "value": 1})
