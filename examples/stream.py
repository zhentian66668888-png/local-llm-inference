#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Stream one chat completion from the local gateway.

Requires the OpenAI SDK and a running stack:

    pip install -e ".[eval]"
    python examples/stream.py
"""

from __future__ import annotations

from openai import OpenAI

BASE_URL = "http://127.0.0.1:8080/v1"
MODEL = "qwen2.5-1.5b-instruct"


def main() -> None:
    client = OpenAI(base_url=BASE_URL, api_key="local-demo")
    stream = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        max_tokens=16,
        stream=True,
        messages=[{"role": "user", "content": "Name a primary color. Reply with one word."}],
    )
    for event in stream:
        if not event.choices:
            continue
        delta = event.choices[0].delta.content
        if delta:
            print(delta, end="", flush=True)
    print()


if __name__ == "__main__":
    main()
