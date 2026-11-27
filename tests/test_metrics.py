# SPDX-License-Identifier: Apache-2.0
"""Quantile math and the Prometheus text exposition."""

from local_llm_inference.metrics import nearest_rank, Metrics


def test_nearest_rank_empty_and_single_sample():
    assert nearest_rank([], 0.50) == 0.0
    assert nearest_rank([5], 0.50) == 5
    assert nearest_rank([5], 0.95) == 5
    assert nearest_rank([5], 0.99) == 5


def test_nearest_rank_known_samples():
    samples = [10, 20, 30, 40]
    assert nearest_rank(samples, 0.50) == 20
    assert nearest_rank(samples, 0.95) == 40
    assert nearest_rank(samples, 0.99) == 40
    assert nearest_rank([10, 100], 0.50) == 10
    assert nearest_rank([10, 100], 0.95) == 100


def test_record_keeps_a_bounded_window_and_skips_empty_latency():
    metrics = Metrics(sample_limit=3)
    metrics.record("/v1/chat/completions", "client_error")
    for value in (1, 2, 3, 4):
        metrics.record("/v1/chat/completions", "ok", value)
    assert metrics.count("/v1/chat/completions", "ok") == 4
    assert metrics.count("/v1/chat/completions", "client_error") == 1
    assert metrics.quantile("/v1/chat/completions", 0.50) == 3
    assert metrics.quantile("/v1/chat/completions", 0.99) == 4


def test_render_exposes_counts_and_quantiles():
    metrics = Metrics()
    text = metrics.render()
    assert text.endswith("\n")
    assert "# TYPE llm_gateway_requests_total counter" in text
    assert "# TYPE llm_gateway_latency_ms gauge" in text
    assert 'llm_gateway_latency_ms{route="/v1/chat/completions",quantile="0.50"} 0.000' in text
    assert 'llm_gateway_latency_ms{route="/v1/chat/completions",quantile="0.95"} 0.000' in text
    assert 'llm_gateway_latency_ms{route="/v1/chat/completions",quantile="0.99"} 0.000' in text

    metrics.record("/v1/chat/completions", "ok", 12.5)
    rendered = metrics.render()
    assert 'llm_gateway_requests_total{route="/v1/chat/completions",result="ok"} 1' in rendered
    assert 'llm_gateway_latency_ms{route="/v1/chat/completions",quantile="0.50"} 12.500' in rendered
    assert 'llm_gateway_latency_samples{route="/v1/chat/completions"} 1' in rendered
