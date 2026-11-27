# SPDX-License-Identifier: Apache-2.0
"""Environment parsing for the gateway."""

import pytest

from local_llm_inference.config import Settings


def test_defaults_point_at_the_compose_upstream(monkeypatch):
    monkeypatch.delenv("LLAMA_UPSTREAM_URL", raising=False)
    monkeypatch.delenv("GATEWAY_PORT", raising=False)
    settings = Settings.from_env()
    assert settings.upstream_url == "http://llama-server:8080"
    assert settings.port == 8080


def test_upstream_url_strips_a_trailing_slash(monkeypatch):
    monkeypatch.setenv("LLAMA_UPSTREAM_URL", "http://127.0.0.1:8081/")
    monkeypatch.setenv("UPSTREAM_TIMEOUT_SECONDS", "12")
    settings = Settings.from_env()
    assert settings.upstream_url == "http://127.0.0.1:8081"
    assert settings.read_timeout_seconds == 12


def test_invalid_port_is_rejected(monkeypatch):
    monkeypatch.setenv("GATEWAY_PORT", "0")
    with pytest.raises(ValueError):
        Settings.from_env()
