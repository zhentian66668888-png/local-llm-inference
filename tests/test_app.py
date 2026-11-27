# SPDX-License-Identifier: Apache-2.0
"""Gateway routes with a fake llama-server. No weights are required."""

import json

import httpx
import pytest

from local_llm_inference.app import create_app
from local_llm_inference.config import Settings

CHAT = "/v1/chat/completions"
MODELS_BODY = {
    "object": "list",
    "data": [{"id": "qwen2.5-1.5b-instruct", "object": "model", "owned_by": "llamacpp"}],
}
CHAT_BODY = b'{"id":"abc","object":"chat.completion","choices":[{"message":{"role":"assistant","content":"pong"}}]}'
SSE_BODY = b'data: {"choices":[{"delta":{"content":"pong"}}]}\n\ndata: [DONE]\n\n'


class HandlerTransport(httpx.AsyncBaseTransport):
    def __init__(self, handler):
        self.handler = handler
        self.requests: list[httpx.Request] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        response = self.handler(request)
        if hasattr(response, "__await__"):
            return await response
        return response


def ready_handler(request: httpx.Request) -> httpx.Response:
    path = request.url.path
    if path == "/health":
        return httpx.Response(200, json={"status": "ok"})
    if path == "/v1/models":
        return httpx.Response(200, json=MODELS_BODY)
    if path == CHAT:
        payload = json.loads(request.content)
        if payload.get("stream") is True:
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=SSE_BODY)
        return httpx.Response(200, headers={"content-type": "application/json"}, content=CHAT_BODY)
    return httpx.Response(404, json={"error": "not found"})


@pytest.fixture
async def gateway():
    transport = HandlerTransport(ready_handler)
    app = create_app(
        settings=Settings(
            upstream_url="http://upstream.test",
            connect_timeout_seconds=1,
            read_timeout_seconds=2,
            max_body_bytes=256,
        ),
        transport=transport,
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://gateway.test",
        ) as client:
            yield client, transport, app


async def test_health_requires_a_loaded_model(gateway):
    client, transport, _app = gateway
    response = await client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True}

    def loading(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(503, json={"error": {"message": "Loading model"}})
        return httpx.Response(200, json={"object": "list", "data": []})

    transport.handler = loading
    loading_response = await client.get("/health")
    assert loading_response.status_code == 503
    assert loading_response.json()["model_loaded"] is False


async def test_health_rejects_an_empty_model_list(gateway):
    client, transport, _app = gateway

    def empty(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        return httpx.Response(200, json={"object": "list", "data": []})

    transport.handler = empty
    response = await client.get("/health")
    assert response.status_code == 503
    assert response.json()["model_loaded"] is False


async def test_models_and_chat_are_proxied_unchanged(gateway):
    client, transport, app = gateway
    models = await client.get("/v1/models")
    assert models.status_code == 200
    assert models.json()["data"][0]["id"] == "qwen2.5-1.5b-instruct"

    raw = b'{"messages":[{"role":"user","content":"ping"}]}'
    chat = await client.post("/v1/chat/completions", content=raw, headers={"content-type": "application/json"})
    assert chat.status_code == 200
    assert chat.content == CHAT_BODY
    forwarded = [item for item in transport.requests if item.url.path == CHAT][-1]
    assert forwarded.content == raw

    metrics = await client.get("/metrics")
    body = metrics.text
    assert 'llm_gateway_requests_total{route="/v1/chat/completions",result="ok"} 1' in body
    assert 'llm_gateway_latency_ms{route="/v1/chat/completions",quantile="0.50"}' in body
    assert app.state.metrics.count("/health") == 0
    assert app.state.metrics.count("/metrics") == 0


async def test_streaming_passes_server_sent_events(gateway):
    client, _transport, app = gateway
    raw = b'{"stream":true,"messages":[{"role":"user","content":"ping"}]}'
    response = await client.post(
        "/v1/chat/completions",
        content=raw,
        headers={"content-type": "application/json"},
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["x-accel-buffering"] == "no"
    assert response.content == SSE_BODY
    assert app.state.metrics.count(CHAT, "ok") == 1


async def test_bad_json_and_oversize_body_do_not_call_upstream(gateway):
    client, transport, _app = gateway
    before = len(transport.requests)
    bad = await client.post("/v1/chat/completions", content=b"not-json", headers={"content-type": "application/json"})
    assert bad.status_code == 400
    large = await client.post("/v1/chat/completions", content=b'{"message":"' + b"x" * 400 + b'"}')
    assert large.status_code == 413
    assert len(transport.requests) == before


async def test_upstream_timeout_and_connection_errors(gateway):
    client, transport, _app = gateway

    def explode(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    transport.handler = explode
    timed = await client.post(
        "/v1/chat/completions",
        content=b'{"messages":[]}',
        headers={"content-type": "application/json"},
    )
    assert timed.status_code == 504

    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    transport.handler = refuse
    down = await client.get("/v1/models")
    assert down.status_code == 502
    health = await client.get("/health")
    assert health.status_code == 503


async def test_openapi_is_available_without_a_model(gateway):
    client, _transport, _app = gateway
    response = await client.get("/openapi.json")
    assert response.status_code == 200
    assert "/v1/chat/completions" in response.text
    assert "/health" in response.text
