# SPDX-License-Identifier: Apache-2.0
"""The shipped case file is short, judgeable, and free of unrelated tasks."""

import re
from pathlib import Path

from local_llm_inference.judge import judge, load_cases

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "eval" / "cases.jsonl"

CANNED = {
    "water-formula": "H2O",
    "ww2-europe-year": "1945",
    "opposite-hot": "cold",
    "json-ok": '{"ok":true}',
    "fourth-planet": "Mars",
    "primary-colors": "red, yellow, and blue",
}


def _canned(case: dict) -> str:
    spec = case["judge"]
    if spec["type"] in {"exact", "contains"}:
        return spec["value"]
    return CANNED[case["id"]]


def test_case_file_is_in_range_and_judgeable():
    cases = load_cases(CASES)
    assert 15 <= len(cases) <= 25
    ids = [case["id"] for case in cases]
    assert len(ids) == len(set(ids))
    for case in cases:
        ok, detail = judge(_canned(case), case["judge"])
        assert ok, detail
        if case["judge"]["type"] == "exact":
            wrong, _ = judge("not-the-answer", case["judge"])
            assert not wrong


def test_cases_are_not_sql_or_retail_tasks():
    text = CASES.read_text(encoding="utf-8").casefold()
    assert "retail" not in text
    assert "text-to-sql" not in text
    assert "sql" not in text
    assert not re.search(r"\bselect\b", text)
    assert not re.search(r"\binsert\b", text)
    assert not re.search(r"\bdrop\b", text)
