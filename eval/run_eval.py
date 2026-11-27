#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run the short case file against a local OpenAI-compatible server.

The server is expected at http://127.0.0.1:8080/v1. The API key is a dummy
value required by the OpenAI SDK. This gateway does not check it.

Results are written under eval/results/, which is gitignored. This script
does not edit the README.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

from local_llm_inference.judge import judge, load_cases

DEFAULT_CASES = Path(__file__).resolve().parent / "cases.jsonl"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "results" / "latest.json"
DEFAULT_BASE_URL = "http://127.0.0.1:8080/v1"
DEFAULT_MODEL = "qwen2.5-1.5b-instruct"


def median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2


def host_metadata() -> dict[str, str]:
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "machine": platform.machine(),
        "processor": platform.processor() or "",
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Judge short local chat completions.")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--api-key", default="local-demo", help="Ignored by this gateway.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--dry-run", action="store_true", help="Validate cases and do not call the server.")
    return parser


def call_case(client, model: str, case: dict) -> str:
    completion = client.chat.completions.create(
        model=model,
        messages=case["messages"],
        temperature=0,
        max_tokens=int(case.get("max_tokens", 24)),
        seed=0,
        stream=False,
    )
    content = completion.choices[0].message.content
    return content or ""


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cases = load_cases(args.cases)
    if args.dry_run:
        print(f"validated {len(cases)} cases from {args.cases}")
        return 0

    from openai import OpenAI

    client = OpenAI(base_url=args.base_url, api_key=args.api_key, timeout=args.timeout, max_retries=1)
    rows: list[dict] = []
    for case in cases:
        started = time.perf_counter()
        try:
            text = call_case(client, args.model, case)
        except Exception as exc:  # noqa: BLE001 - report any SDK or transport failure per case
            latency_ms = (time.perf_counter() - started) * 1000
            rows.append(
                {
                    "id": case["id"],
                    "passed": False,
                    "latency_ms": round(latency_ms, 3),
                    "output": "",
                    "detail": "",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            print(f"FAIL {case['id']} request error", file=sys.stderr)
            continue
        latency_ms = (time.perf_counter() - started) * 1000
        ok, detail = judge(text, case["judge"])
        rows.append(
            {
                "id": case["id"],
                "passed": ok,
                "latency_ms": round(latency_ms, 3),
                "output": text[:2000],
                "detail": detail,
                "error": "",
            }
        )
        print(f"{'PASS' if ok else 'FAIL'} {case['id']}")

    passed = sum(1 for row in rows if row["passed"])
    failed = len(rows) - passed
    latencies = [row["latency_ms"] for row in rows if not row["error"]]
    report = {
        "base_url": args.base_url,
        "model": args.model,
        "passed": passed,
        "failed": failed,
        "total": len(rows),
        "median_latency_ms": median(latencies),
        "host": host_metadata(),
        "cases": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    median_text = "n/a" if report["median_latency_ms"] is None else f"{report['median_latency_ms']:.3f}"
    print(f"passed {passed} failed {failed} total {len(rows)}")
    print(f"median_latency_ms {median_text}")
    print(f"wrote {args.output}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(2) from exc
