# SPDX-License-Identifier: Apache-2.0
"""Repo contracts: image pin, loopback port, no vendored weights, English results."""

import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMAGE_DIGEST = "sha256:ce3817b50dae557848c3a5b7df6264f25b08792c9fc39d35b4e67e1d19b15b20"
PYTHON_DIGEST = "sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64"


def test_compose_pins_cpu_llama_server_and_loopback():
    text = (ROOT / "compose.yaml").read_text(encoding="utf-8")
    assert f"ghcr.io/ggml-org/llama.cpp:server-v1.1.0@{IMAGE_DIGEST}" in text
    assert ":latest" not in text
    assert "ollama" not in text.lower()
    assert "vllm" not in text.lower()
    assert "text-generation-inference" not in text.lower()
    assert "127.0.0.1:8080:8080" in text
    assert text.count("ports:") == 1
    assert "0.0.0.0:8080" not in text
    assert "--jinja" in text
    assert "--ctx-size" in text
    assert "${LLAMA_CTX_SIZE:-4096}" in text
    assert "32768" not in text
    assert "--threads" in text
    assert "${LLAMA_THREADS:-4}" in text
    assert "--n-gpu-layers" in text
    assert 'user: "1000:1000"' in text
    assert 'user: "1001:1001"' in text
    assert "/models:ro" in text
    assert "LLAMA_ARG_API_KEY" not in text
    assert "API_KEY" not in text


def test_dockerfile_does_not_copy_weights_and_runs_unprivileged():
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert PYTHON_DIGEST in dockerfile
    assert "USER 1001:1001" in dockerfile
    for line in dockerfile.splitlines():
        stripped = line.strip()
        if stripped.startswith("COPY") or stripped.startswith("ADD"):
            lowered = stripped.lower()
            assert ".gguf" not in lowered
            assert "models" not in lowered
    # pip install writes egg-info beside the sources. A read-only bind of src
    # fails the gateway image build.
    assert "source=src,target=" not in dockerfile
    assert "COPY src ./src" in dockerfile
    ignored = {
        line.strip()
        for line in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    assert "models" in ignored
    assert "*.gguf" in ignored
    assert "src" not in ignored
    assert "pyproject.toml" not in ignored


def test_gitignore_blocks_weights_and_keeps_the_models_note():
    weight = subprocess.run(
        ["git", "check-ignore", "-q", "models/qwen2.5-1.5b-instruct-q4_k_m.gguf"],
        cwd=ROOT,
        check=False,
    )
    note = subprocess.run(
        ["git", "check-ignore", "-q", "models/README.md"],
        cwd=ROOT,
        check=False,
    )
    results = subprocess.run(
        ["git", "check-ignore", "-q", "eval/results/latest.json"],
        cwd=ROOT,
        check=False,
    )
    assert weight.returncode == 0
    assert note.returncode == 1
    assert results.returncode == 0


def test_readme_results_are_placeholders_in_english():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "Fill in after a local run" in readme
    assert "RETAIL_LLM_BASE_URL" in readme
    assert "retail-analytics-copilot" in readme
    assert "Apache-2.0" in readme or "Apache License" in readme
    measured = readme.split("## Measured results", 1)[1].split("##", 1)[0]
    assert "Fill in after a local run" in measured
    assert not re.search(r"\d+(\.\d+)?\s*tokens/s", measured, flags=re.IGNORECASE)
    assert not re.search(r"\b\d+\s*/\s*\d+\b", measured)
    assert "public internet" in readme.lower() or "public interface" in readme.lower()


def test_examples_use_the_local_openai_base_url():
    for path in (ROOT / "examples").glob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "http://127.0.0.1:8080/v1" in text
        assert "from openai import OpenAI" in text
        assert "qwen2.5-1.5b-instruct" in text
    runner = (ROOT / "eval" / "run_eval.py").read_text(encoding="utf-8")
    assert 'DEFAULT_BASE_URL = "http://127.0.0.1:8080/v1"' in runner
    assert "qwen2.5-1.5b-instruct" in runner


def test_dry_run_validates_cases_without_a_server():
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    result = subprocess.run(
        [sys.executable, str(ROOT / "eval" / "run_eval.py"), "--dry-run"],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "validated 20 cases" in result.stdout


def test_license_and_notice_name_qwen_and_llamacpp():
    license_text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    notice = (ROOT / "NOTICE").read_text(encoding="utf-8")
    assert "Apache License" in license_text
    assert "Version 2.0" in license_text
    assert "Qwen2.5" in notice
    assert "llama.cpp" in notice
    assert "not endorsed" in notice.lower() or "not a product" in notice.lower()
