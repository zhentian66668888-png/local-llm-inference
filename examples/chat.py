#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""One non-streaming chat completion against the local gateway.

Requires the OpenAI SDK and a running stack:

    pip install -e ".[eval]"
    python examples/chat.py
"""

from __future__ import annotations

from openai import OpenAI

BASE_URL = "http://127.0.0.1:8080/v1"
MODEL = "qwen2.5-1.5b-instruct"


def main() -> None:
    # The key is required by the SDK and is not checked by this gateway.
    client = OpenAI(base_url=BASE_URL, api_key="local-demo")
    completion = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        max_tokens=32,
        messages=[
            {
                "role": "user",
                "content": "What is the capital of France? Reply with only the city name.",
            }
        ],
    )
    print(completion.choices[0].message.content or "")


if __name__ == "__main__":
    main()
