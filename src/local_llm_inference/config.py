# SPDX-License-Identifier: Apache-2.0
"""Runtime settings for the gateway process."""

from __future__ import annotations

import os
from dataclasses import dataclass


def _positive_int(name: str, raw: str | None, default: int) -> int:
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _positive_float(name: str, raw: str | None, default: float) -> float:
    if raw is None or raw.strip() == "":
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive number") from exc
    if value <= 0:
        raise ValueError(f"{name} must be a positive number")
    return value


@dataclass(frozen=True)
class Settings:
    """Gateway settings.

    ``upstream_url`` is the llama-server origin, without a ``/v1`` suffix.
    Inside Compose that origin is ``http://llama-server:8080``. Clients of
    this gateway use ``http://127.0.0.1:8080/v1`` because the OpenAI SDK
    appends ``/chat/completions`` to a base URL that already includes ``/v1``.

    ``host`` is the address the gateway binds inside its own network
    namespace. Compose publishes that port on ``127.0.0.1`` only.
    """

    upstream_url: str = "http://llama-server:8080"
    host: str = "0.0.0.0"
    port: int = 8080
    connect_timeout_seconds: float = 5.0
    read_timeout_seconds: float = 300.0
    metrics_sample_limit: int = 1024
    max_body_bytes: int = 1_000_000

    @classmethod
    def from_env(cls) -> Settings:
        upstream = os.environ.get("LLAMA_UPSTREAM_URL", cls.upstream_url).strip().rstrip("/")
        if not upstream:
            raise ValueError("LLAMA_UPSTREAM_URL must not be empty")
        host = os.environ.get("GATEWAY_HOST", cls.host).strip() or cls.host
        return cls(
            upstream_url=upstream,
            host=host,
            port=_positive_int("GATEWAY_PORT", os.environ.get("GATEWAY_PORT"), cls.port),
            connect_timeout_seconds=_positive_float(
                "UPSTREAM_CONNECT_TIMEOUT_SECONDS",
                os.environ.get("UPSTREAM_CONNECT_TIMEOUT_SECONDS"),
                cls.connect_timeout_seconds,
            ),
            read_timeout_seconds=_positive_float(
                "UPSTREAM_TIMEOUT_SECONDS",
                os.environ.get("UPSTREAM_TIMEOUT_SECONDS"),
                cls.read_timeout_seconds,
            ),
            metrics_sample_limit=_positive_int(
                "METRICS_SAMPLE_LIMIT",
                os.environ.get("METRICS_SAMPLE_LIMIT"),
                cls.metrics_sample_limit,
            ),
            max_body_bytes=_positive_int(
                "MAX_BODY_BYTES",
                os.environ.get("MAX_BODY_BYTES"),
                cls.max_body_bytes,
            ),
        )
