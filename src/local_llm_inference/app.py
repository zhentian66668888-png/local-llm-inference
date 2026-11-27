# SPDX-License-Identifier: Apache-2.0
"""FastAPI gateway that proxies a few OpenAI routes to llama-server.

The process does not load weights. It is healthy only after llama-server
reports that its model is loaded and lists at least one model.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from local_llm_inference import __version__
from local_llm_inference.config import Settings
from local_llm_inference.metrics import Metrics

logger = logging.getLogger("local_llm_inference")

CHAT_ROUTE = "/v1/chat/completions"
MODELS_ROUTE = "/v1/models"
_logging_ready = False


def configure_logging() -> None:
    global _logging_ready
    if _logging_ready:
        return
    raw = os.environ.get("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, raw, logging.INFO)
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    logger.handlers.clear()
    logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    _logging_ready = True


def error_body(message: str, error_type: str, code: str) -> dict[str, dict[str, str]]:
    return {"error": {"message": message, "type": error_type, "code": code}}


def create_app(
    settings: Settings | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    settings = settings or Settings.from_env()
    metrics = Metrics(sample_limit=settings.metrics_sample_limit)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        configure_logging()
        client_kwargs: dict = {
            "base_url": settings.upstream_url,
            "timeout": httpx.Timeout(
                connect=settings.connect_timeout_seconds,
                read=settings.read_timeout_seconds,
                write=settings.read_timeout_seconds,
                pool=settings.connect_timeout_seconds,
            ),
            "follow_redirects": False,
            "trust_env": False,
            "headers": {"user-agent": f"local-llm-inference/{__version__}"},
        }
        if transport is not None:
            client_kwargs["transport"] = transport
        client = httpx.AsyncClient(**client_kwargs)
        app.state.http = client
        try:
            yield
        finally:
            await client.aclose()

    app = FastAPI(
        title="local-llm-inference",
        version=__version__,
        summary="Local OpenAI-compatible gateway in front of llama.cpp.",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.metrics = metrics

    @app.get("/health")
    async def health() -> JSONResponse:
        loaded = await model_is_loaded(app.state.http)
        if loaded:
            return JSONResponse({"status": "ok", "model_loaded": True})
        return JSONResponse({"status": "unavailable", "model_loaded": False}, status_code=503)

    @app.get("/metrics")
    def metrics_endpoint() -> Response:
        response = Response(content=app.state.metrics.render())
        response.headers["content-type"] = "text/plain; version=0.0.4; charset=utf-8"
        return response

    @app.get(MODELS_ROUTE)
    async def models(request: Request) -> Response:
        return await proxy_get(request, MODELS_ROUTE)

    @app.post(CHAT_ROUTE)
    async def chat(request: Request) -> Response:
        return await proxy_chat(request)

    return app


async def model_is_loaded(client: httpx.AsyncClient) -> bool:
    """True only when llama-server is up and lists a loaded model.

    llama-server returns HTTP 503 from ``/health`` while weights are loading
    and HTTP 200 ``{"status": "ok"}`` after they are loaded. The model list
    is checked as well, so a 200 with an empty catalog is still not healthy.
    """
    try:
        health = await client.get("/health")
    except httpx.HTTPError:
        logger.warning("upstream health check failed")
        return False
    if health.status_code != 200:
        return False
    try:
        body = health.json()
    except json.JSONDecodeError:
        return False
    if not isinstance(body, dict) or body.get("status") != "ok":
        return False
    try:
        models = await client.get("/v1/models")
    except httpx.HTTPError:
        logger.warning("upstream model list failed")
        return False
    if models.status_code != 200:
        return False
    try:
        payload = models.json()
    except json.JSONDecodeError:
        return False
    data = payload.get("data") if isinstance(payload, dict) else None
    return isinstance(data, list) and len(data) > 0


def _client_error(metrics: Metrics, route: str, status: int, message: str, code: str) -> JSONResponse:
    metrics.record(route, "client_error")
    return JSONResponse(error_body(message, "invalid_request_error", code), status_code=status)


def _upstream_failure(
    metrics: Metrics,
    route: str,
    started: float,
    result: str,
    status: int,
    message: str,
    code: str,
) -> JSONResponse:
    metrics.record(route, result, (time.perf_counter() - started) * 1000)
    error_type = "timeout" if status == 504 else "upstream_error"
    return JSONResponse(error_body(message, error_type, code), status_code=status)


def _passthrough(resp: httpx.Response, body: bytes) -> Response:
    response = Response(content=body, status_code=resp.status_code)
    content_type = resp.headers.get("content-type")
    if content_type:
        response.headers["content-type"] = content_type
    return response


def _request_headers(request: Request) -> dict[str, str]:
    headers: dict[str, str] = {}
    content_type = request.headers.get("content-type")
    if content_type:
        headers["content-type"] = content_type
    accept = request.headers.get("accept")
    if accept:
        headers["accept"] = accept
    return headers


def _finish(metrics: Metrics, route: str, status_code: int, started: float, *, stream: bool) -> None:
    latency_ms = (time.perf_counter() - started) * 1000
    result = "ok" if status_code < 400 else "upstream_status"
    metrics.record(route, result, latency_ms)
    logger.info(
        "route=%s result=%s status=%s latency_ms=%.1f stream=%s",
        route,
        result,
        status_code,
        latency_ms,
        stream,
    )


async def proxy_get(request: Request, route: str) -> Response:
    metrics: Metrics = request.app.state.metrics
    client: httpx.AsyncClient = request.app.state.http
    path = route if not request.url.query else f"{route}?{request.url.query}"
    started = time.perf_counter()
    try:
        resp = await client.get(path, headers=_request_headers(request))
    except httpx.TimeoutException:
        logger.warning("upstream timeout %s", route)
        return _upstream_failure(
            metrics,
            route,
            started,
            "upstream_timeout",
            504,
            "The model server timed out.",
            "upstream_timeout",
        )
    except httpx.HTTPError:
        logger.warning("upstream unreachable %s", route)
        return _upstream_failure(
            metrics,
            route,
            started,
            "upstream_unreachable",
            502,
            "The model server is unreachable.",
            "upstream_unreachable",
        )
    _finish(metrics, route, resp.status_code, started, stream=False)
    return _passthrough(resp, resp.content)


async def proxy_chat(request: Request) -> Response:
    metrics: Metrics = request.app.state.metrics
    settings: Settings = request.app.state.settings
    client: httpx.AsyncClient = request.app.state.http
    body = await request.body()
    if len(body) > settings.max_body_bytes:
        return _client_error(
            metrics,
            CHAT_ROUTE,
            413,
            "Request body is too large.",
            "request_too_large",
        )
    if not body:
        return _client_error(
            metrics,
            CHAT_ROUTE,
            400,
            "Request body must be a JSON object.",
            "invalid_json",
        )
    try:
        payload = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return _client_error(
            metrics,
            CHAT_ROUTE,
            400,
            "Request body must be a JSON object.",
            "invalid_json",
        )
    if not isinstance(payload, dict):
        return _client_error(
            metrics,
            CHAT_ROUTE,
            400,
            "Request body must be a JSON object.",
            "invalid_json",
        )

    stream = payload.get("stream") is True
    started = time.perf_counter()
    headers = _request_headers(request)
    try:
        if stream:
            upstream = client.build_request("POST", CHAT_ROUTE, content=body, headers=headers)
            resp = await client.send(upstream, stream=True)
        else:
            resp = await client.post(CHAT_ROUTE, content=body, headers=headers)
    except httpx.TimeoutException:
        logger.warning("upstream timeout %s", CHAT_ROUTE)
        return _upstream_failure(
            metrics,
            CHAT_ROUTE,
            started,
            "upstream_timeout",
            504,
            "The model server timed out.",
            "upstream_timeout",
        )
    except httpx.HTTPError:
        logger.warning("upstream unreachable %s", CHAT_ROUTE)
        return _upstream_failure(
            metrics,
            CHAT_ROUTE,
            started,
            "upstream_unreachable",
            502,
            "The model server is unreachable.",
            "upstream_unreachable",
        )

    if not stream:
        _finish(metrics, CHAT_ROUTE, resp.status_code, started, stream=False)
        return _passthrough(resp, resp.content)

    async def iterate() -> AsyncIterator[bytes]:
        try:
            async for chunk in resp.aiter_bytes():
                yield chunk
        finally:
            _finish(metrics, CHAT_ROUTE, resp.status_code, started, stream=True)
            await resp.aclose()

    response = StreamingResponse(iterate(), status_code=resp.status_code)
    content_type = resp.headers.get("content-type")
    if content_type:
        response.headers["content-type"] = content_type
    response.headers["cache-control"] = "no-cache"
    response.headers["x-accel-buffering"] = "no"
    return response


app = create_app()
