# SPDX-License-Identifier: Apache-2.0
"""The downloader fetches one pinned file and checks size and SHA256."""

import os
import stat
import subprocess
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "download_model.sh"
EXPECTED_URL = (
    "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/"
    "91cad51170dc346986eccefdc2dd33a9da36ead9/qwen2.5-1.5b-instruct-q4_k_m.gguf"
)
EXPECTED_SHA = "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"
EXPECTED_SIZE = "1117320736"


def test_script_pins_one_file():
    text = SCRIPT.read_text(encoding="utf-8")
    assert EXPECTED_SHA in text
    assert EXPECTED_SIZE in text
    assert EXPECTED_URL in text
    names = set(__import__("re").findall(r"[\w.-]+\.gguf", text))
    assert names == {"qwen2.5-1.5b-instruct-q4_k_m.gguf"}
    for line in text.splitlines():
        if "echo" in line and "HF_TOKEN" in line:
            raise AssertionError(line)


def test_bash_syntax():
    subprocess.run(["bash", "-n", str(SCRIPT)], check=True)
    subprocess.run(["bash", "-n", str(ROOT / "scripts" / "smoke.sh")], check=True)


def _fake_curl(directory: Path) -> Path:
    path = directory / "curl"
    path.write_text(
        textwrap.dedent(
            """\
            #!/usr/bin/env python3
            import os, pathlib, sys
            args = sys.argv[1:]
            pathlib.Path(os.environ["CURL_ARGS_FILE"]).write_text("\\n".join(args))
            if "--output" in args:
                target = pathlib.Path(args[args.index("--output") + 1])
                target.write_bytes(b"not-the-model")
            raise SystemExit(0)
            """
        ),
        encoding="utf-8",
    )
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


def _run(tmp_path: Path, *args: str, token: str | None = None, path_prefix: Path | None = None):
    env = os.environ.copy()
    env["MODELS_DIR"] = str(tmp_path)
    env["HF_TOKEN"] = token or ""
    env["CURL_ARGS_FILE"] = str(tmp_path / "curl-args.txt")
    if path_prefix is not None:
        env["PATH"] = str(path_prefix) + os.pathsep + env.get("PATH", "")
        env["CURL_ARGS_FILE"] = str(path_prefix / "curl-args.txt")
    return subprocess.run(
        ["bash", str(SCRIPT), *args],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


def test_verify_missing_file_does_not_download(tmp_path: Path):
    empty = tmp_path / "bin"
    empty.mkdir()
    result = _run(tmp_path / "models", "--verify", path_prefix=empty)
    assert result.returncode != 0
    assert "missing" in result.stderr
    assert "curl" not in result.stderr.lower()


def test_verify_rejects_a_short_file_and_keeps_it(tmp_path: Path):
    models = tmp_path / "models"
    models.mkdir()
    target = models / "qwen2.5-1.5b-instruct-q4_k_m.gguf"
    target.write_bytes(b"short")
    result = _run(models, "--verify", path_prefix=tmp_path / "no-such-bin")
    assert result.returncode != 0
    assert "size mismatch" in result.stderr
    assert target.read_bytes() == b"short"


def test_download_calls_the_pinned_url_and_deletes_a_bad_file(tmp_path: Path):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    _fake_curl(bindir)
    models = tmp_path / "models"
    models.mkdir()
    stale = models / "qwen2.5-1.5b-instruct-q4_k_m.gguf"
    stale.write_bytes(b"stale")
    result = _run(models, token="test-token", path_prefix=bindir)
    assert result.returncode != 0
    assert "size mismatch" in result.stderr
    assert "test-token" not in result.stdout
    assert "test-token" not in result.stderr
    assert EXPECTED_URL in result.stdout
    assert not stale.exists()
    assert not (models / "qwen2.5-1.5b-instruct-q4_k_m.gguf.partial").exists()
    args = (bindir / "curl-args.txt").read_text(encoding="utf-8").splitlines()
    assert args[-1] == EXPECTED_URL
    assert args.count(EXPECTED_URL) == 1
    assert "Authorization: Bearer test-token" in " ".join(args)


def test_unknown_argument_exits_with_usage(tmp_path: Path):
    result = _run(tmp_path, "--something-else")
    assert result.returncode == 2
    assert "Usage" in result.stderr
