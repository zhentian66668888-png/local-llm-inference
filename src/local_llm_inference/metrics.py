# SPDX-License-Identifier: Apache-2.0
"""In-process request counters and latency quantiles.

Quantiles use the nearest-rank method over the most recent samples for each
route. One gateway process keeps its own window. The Compose file runs a
single worker so the numbers match that process.
"""

from __future__ import annotations

import math
import threading
from collections import deque

TRACKED_ROUTES = ("/v1/models", "/v1/chat/completions")
QUANTILES = (0.50, 0.95, 0.99)


def nearest_rank(samples: list[float], quantile: float) -> float:
    """Return the nearest-rank quantile, or 0 when there are no samples."""
    if not samples:
        return 0.0
    if not 0 < quantile <= 1:
        raise ValueError("quantile must be in the range (0, 1]")
    ordered = sorted(samples)
    rank = math.ceil(quantile * len(ordered))
    index = min(max(rank, 1), len(ordered)) - 1
    return float(ordered[index])


def _escape_label(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _labels(pairs: list[tuple[str, str]]) -> str:
    rendered = ",".join(f'{key}="{_escape_label(value)}"' for key, value in pairs)
    return "{" + rendered + "}"


class Metrics:
    def __init__(self, sample_limit: int = 1024) -> None:
        if sample_limit < 1:
            raise ValueError("sample_limit must be a positive integer")
        self.sample_limit = sample_limit
        self._lock = threading.Lock()
        self._counters: dict[tuple[str, str], int] = {}
        self._samples: dict[str, deque[float]] = {}

    def record(self, route: str, result: str, latency_ms: float | None = None) -> None:
        with self._lock:
            key = (route, result)
            self._counters[key] = self._counters.get(key, 0) + 1
            if latency_ms is None:
                return
            bucket = self._samples.get(route)
            if bucket is None:
                bucket = deque(maxlen=self.sample_limit)
                self._samples[route] = bucket
            bucket.append(float(latency_ms))

    def count(self, route: str, result: str | None = None) -> int:
        with self._lock:
            if result is None:
                return sum(value for (item_route, _), value in self._counters.items() if item_route == route)
            return self._counters.get((route, result), 0)

    def quantile(self, route: str, quantile: float) -> float:
        with self._lock:
            values = list(self._samples.get(route, ()))
        return nearest_rank(values, quantile)

    def render(self) -> str:
        with self._lock:
            counters = dict(self._counters)
            samples = {route: list(values) for route, values in self._samples.items()}

        lines = [
            "# HELP llm_gateway_requests_total Gateway API requests by route and result.",
            "# TYPE llm_gateway_requests_total counter",
        ]
        for route, result in sorted(counters):
            lines.append(
                f'llm_gateway_requests_total{_labels([("route", route), ("result", result)])} {counters[(route, result)]}'
            )

        lines.extend(
            [
                "# HELP llm_gateway_latency_ms Nearest-rank latency quantile in milliseconds.",
                "# TYPE llm_gateway_latency_ms gauge",
            ]
        )
        for route in TRACKED_ROUTES:
            values = samples.get(route, [])
            for quantile in QUANTILES:
                value = nearest_rank(values, quantile)
                lines.append(
                    "llm_gateway_latency_ms"
                    f'{_labels([("route", route), ("quantile", f"{quantile:.2f}")])} {value:.3f}'
                )

        lines.extend(
            [
                "# HELP llm_gateway_latency_samples Latency samples retained for quantile estimates.",
                "# TYPE llm_gateway_latency_samples gauge",
            ]
        )
        for route in TRACKED_ROUTES:
            retained = len(samples.get(route, []))
            lines.append(f'llm_gateway_latency_samples{_labels([("route", route)])} {retained}')
        lines.append("")
        return "\n".join(lines)
