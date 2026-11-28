# syntax=docker/dockerfile:1

# Gateway image only. The GGUF is mounted into llama-server by Compose and is
# not part of this build. Python base pinned on 2026-11-27.
FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64 AS build

ENV PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /src
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
# setuptools writes src/*.egg-info during pip install. Bind-mounting src is
# read-only, so copy the project into this writable stage first. The runtime
# stage still receives only the virtualenv, not model weights.
COPY pyproject.toml README.md ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-compile .

FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64 AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    HOME=/tmp \
    GATEWAY_HOST=0.0.0.0 \
    GATEWAY_PORT=8080

RUN groupadd --system --gid 1001 app \
    && useradd --system --uid 1001 --gid app --no-create-home --home-dir /tmp --shell /usr/sbin/nologin app

WORKDIR /opt/app
COPY --from=build --link --chown=1001:1001 /opt/venv /opt/venv

USER 1001:1001
EXPOSE 8080

HEALTHCHECK --interval=15s --timeout=3s --start-period=20s --retries=5 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=2)"]

ENTRYPOINT ["python", "-m", "uvicorn", "local_llm_inference.app:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1"]
