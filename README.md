# local-llm-inference

Local chat inference for a small instruction model. A Docker Compose stack runs the official llama.cpp `llama-server` image and a thin FastAPI gateway. The gateway speaks the OpenAI chat API on your machine. Nothing here trains a model, retrieves documents, answers SQL, or runs an agent.

The only published port is `127.0.0.1:8080`. There is no API key. This is a localhost demo.

## What runs

| Piece | Role |
| --- | --- |
| `llama-server` | Official CPU image `ghcr.io/ggml-org/llama.cpp:server-v1.1.0`, digest pinned. Loads the GGUF, applies its chat template, and serves the OpenAI routes. |
| `gateway` | This repository's FastAPI process. Proxies `GET /v1/models` and `POST /v1/chat/completions`, and adds `/health` and `/metrics`. |
| `scripts/download_model.sh` | Downloads one GGUF into `./models` and checks its size and SHA256. |
| `eval/run_eval.py` | Sends 20 short prompts with the OpenAI Python SDK and scores them with exact, contains, or regex checks. |

The model file is not in git and is not copied into either image. llama-server reads it from a read-only mount.

## Model

Official file from [Qwen/Qwen2.5-1.5B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF), Apache-2.0:

| Field | Value |
| --- | --- |
| File | `qwen2.5-1.5b-instruct-q4_k_m.gguf` |
| Revision | `91cad51170dc346986eccefdc2dd33a9da36ead9` |
| Size | 1,117,320,736 bytes |
| SHA256 | `6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e` |

The download script refuses any other file. A mismatch deletes the partial download.

## Architecture

```
OpenAI SDK or curl
        |
        | http://127.0.0.1:8080/v1
        v
gateway (FastAPI, uid 1001, published on 127.0.0.1 only)
        |
        | http://llama-server:8080   (Compose network, not published)
        v
llama-server (official image, uid 1000, --jinja, context 4096, CPU threads)
        |
        v
./models/qwen2.5-1.5b-instruct-q4_k_m.gguf   (read-only mount)
```

`llama-server` is the inference engine. The gateway does not load weights. It forwards the JSON body unchanged. Streaming responses are passed through as server-sent events.

`/health` is HTTP 200 only when llama-server's own `/health` returns `{"status":"ok"}` and `GET /v1/models` lists at least one model. While the weights are loading, llama-server returns 503 and this gateway does too.

## Requirements

- Docker with Compose v2
- `curl`, `bash`, and `sha256sum` (or `shasum`) for the download script
- Python 3.11 or newer, only for tests, examples, and evaluation
- About 3 GB of free disk for the GGUF and the images
- A few GB of memory available for the containers. The Q4_K_M weights are about 1.1 GB. The server is started with a 4096-token context, not the 32768-token context from the model card, so the cache stays small.

No GPU is required. The Compose service sets `--n-gpu-layers 0` and uses the CPU image, not `server-cuda`.

## Configure

```bash
cp .env.example .env
```

`.env` is optional. Compose uses these defaults when it is absent:

| Variable | Default | Meaning |
| --- | --- | --- |
| `LLAMA_THREADS` | `4` | `--threads` on llama-server |
| `LLAMA_CTX_SIZE` | `4096` | `--ctx-size`. Do not raise this to 32768 unless you have the memory for it. |

The gateway reads `LLAMA_UPSTREAM_URL` (set by Compose to `http://llama-server:8080`, with no `/v1` suffix) and `UPSTREAM_TIMEOUT_SECONDS` (300). Clients of the gateway use a different base URL: `http://127.0.0.1:8080/v1`.

## Download the weights

From the repository root:

```bash
bash scripts/download_model.sh
```

The script writes `models/qwen2.5-1.5b-instruct-q4_k_m.gguf`, checks the size and SHA256 above, and stops if they do not match. Run it again and it skips a file that already matches. Check without downloading:

```bash
bash scripts/download_model.sh --verify
```

The repository is public, so a Hugging Face token is optional. If you set `HF_TOKEN`, the script sends it as a header and does not print it.

## Start

```bash
docker compose up --build
```

The first start pulls the pinned llama.cpp image and builds the gateway. llama-server then loads the GGUF. Wait until health is ok:

```bash
curl --fail --silent --show-error http://127.0.0.1:8080/health
```

A ready body looks like `{"status":"ok","model_loaded":true}`. Until then the status is 503 and `"model_loaded": false`.

`docker compose up -d --wait` returns when both health checks pass. Loading can take a few minutes on a small CPU. Stop the stack with `docker compose down`. The GGUF stays in `./models`.

Both containers run as non-root. llama-server is uid 1000. The gateway is uid 1001, with a read-only root filesystem. `--jinja` is set so llama-server applies the chat template embedded in the official GGUF. The model id clients should send is `qwen2.5-1.5b-instruct`.

## Call the API

There is no API key. Do not send one.

List the model:

```bash
curl --silent --show-error http://127.0.0.1:8080/v1/models
```

One completion:

```bash
curl --silent --show-error http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen2.5-1.5b-instruct","temperature":0,"max_tokens":32,"messages":[{"role":"user","content":"What is the capital of France? Reply with only the city name."}]}'
```

Streaming (`-N` disables curl's buffer):

```bash
curl -N --silent --show-error http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen2.5-1.5b-instruct","temperature":0,"max_tokens":16,"stream":true,"messages":[{"role":"user","content":"Name a primary color. Reply with one word."}]}'
```

`scripts/smoke.sh` calls health, models, one completion, and metrics.

### Gateway routes

| Method | Path | Behavior |
| --- | --- | --- |
| `GET` | `/health` | 200 only after the model is loaded. 503 otherwise. |
| `GET` | `/metrics` | Prometheus text: request counts and latency quantiles. |
| `GET` | `/v1/models` | Proxied to llama-server. |
| `POST` | `/v1/chat/completions` | Proxied. `stream: true` is server-sent events; otherwise one JSON body. |

Other llama-server routes are not proxied. A request body over 1,000,000 bytes is rejected with 413. Invalid JSON is 400. If llama-server cannot be reached, the gateway returns 502. If it times out, the gateway returns 504.

`/metrics` counts `/v1/models` and `/v1/chat/completions` only, so health probes do not fill the latency window. Quantiles are nearest-rank over the last 1024 completed upstream calls for that route, at 0.50, 0.95, and 0.99. They are `0.000` until the first completed call. Counters appear after the first request for that result. The series names are `llm_gateway_requests_total`, `llm_gateway_latency_ms`, and `llm_gateway_latency_samples`.

The gateway does not read `HTTP_PROXY`. It dials `LLAMA_UPSTREAM_URL` directly.

## Python examples

Install the client extra on the host. The gateway image does not include it.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[eval]"
python examples/chat.py
python examples/stream.py
```

Both scripts use the official OpenAI SDK:

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8080/v1",
    api_key="local-demo",  # required by the SDK, ignored by this server
)
```

## Evaluation

`eval/cases.jsonl` holds 20 short prompts. Each case is judged by one of:

- `exact` — stripped text, with one matching pair of quotes or backticks removed
- `contains` — substring, optional `ignore_case`
- `regex` — Python `re.search`, optional `ignore_case`
- `all` — every nested check must pass

The cases are general instruction and fact checks (arithmetic, a capital city, a chemical formula, a JSON object). They are not retail metrics and they are not SQL.

Validate the file without a server:

```bash
python eval/run_eval.py --dry-run
```

Score a running server:

```bash
python eval/run_eval.py
```

The runner calls `http://127.0.0.1:8080/v1` with temperature 0 and writes `eval/results/latest.json`. That directory is gitignored. The process prints a pass count and the median latency of cases that returned a body. It does not edit this README.

A small 1.5B model will miss some exact-format cases. A miss is a result, not a broken harness.

## Measured results

Fill in after a local run. Do not paste numbers from another project, and do not commit a score that this file did not produce on the machine you used.

| Item | Value |
| --- | --- |
| Date (UTC) | Fill in after a local run |
| CPU | Fill in after a local run |
| RAM | Fill in after a local run |
| OS and kernel | Fill in after a local run |
| llama-server version | Fill in after a local run |
| Threads | Fill in after a local run |
| Cases passed | Fill in after a local run |
| Cases failed | Fill in after a local run |
| Median chat latency | Fill in after a local run |
| Notes | Fill in after a local run |

Record the version with:

```bash
docker compose exec llama-server /app/llama-server --version
```

Copy the pass count and `median_latency_ms` from the `eval/run_eval.py` output, or from `eval/results/latest.json`. The host block in that JSON is whatever Python reported on the machine that ran the script.

The pinned image is configuration, not a measurement: `ghcr.io/ggml-org/llama.cpp:server-v1.1.0@sha256:ce3817b50dae557848c3a5b7df6264f25b08792c9fc39d35b4e67e1d19b15b20` (index digest resolved 2026-11-27, llama.cpp v1.1.0). The configured context default is 4096.

## Tests

Unit tests do not download weights and do not need Docker.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
python eval/run_eval.py --dry-run
```

GitHub Actions `ci` runs those tests and builds the gateway image. It does not pull the GGUF. `.github/workflows/eval.yml` is `workflow_dispatch` only. It downloads the model, starts Compose, and runs the case file. It is not a required check.

## Security

The published mapping is `127.0.0.1:8080:8080`. llama-server has no host port. The service has no authentication because anything that can open that loopback port is already on this machine.

Do not change the port binding to a public interface, and do not put this stack on the public internet, as a setup step. If you need the API from another machine you trust, forward the loopback port over SSH (`ssh -L 8080:127.0.0.1:8080 host`) and leave the Compose publish address as `127.0.0.1`.

## Another application

An application such as retail-analytics-copilot can point at this gateway by setting:

```bash
RETAIL_LLM_BASE_URL=http://127.0.0.1:8080/v1
```

This repository does not implement that application.

## Layout

```
compose.yaml                 llama-server and the gateway
Dockerfile                   gateway image, no weights
scripts/download_model.sh    one GGUF, size and SHA256 checked
scripts/smoke.sh             curl against the local gateway
src/local_llm_inference/     FastAPI proxy, metrics, case judge
eval/cases.jsonl             20 judgeable cases
eval/run_eval.py             OpenAI SDK runner
examples/chat.py             one completion
examples/stream.py           one streamed completion
tests/                       no weights required
```

## License

Source code in this repository is Apache-2.0. See `LICENSE` and `NOTICE`.

Qwen2.5-1.5B-Instruct is Apache-2.0 and is downloaded separately. llama.cpp is MIT and is used as the official container image. This project is not a Qwen or llama.cpp product, and those projects do not endorse it.

## Troubleshooting

- `/health` stays 503. The model is still loading, the GGUF failed verification, or the file is missing. `docker compose logs llama-server` shows which. The file must be readable by uid 1000 (`bash scripts/download_model.sh` writes it as mode 644).
- Port 8080 is in use on `127.0.0.1`. Stop the other listener. This stack does not bind `0.0.0.0`.
- `docker compose up` exits before health is green. Use `docker compose up -d --wait` and give the CPU time to map the 1.1 GB file.
- Examples fail with a connection error. The gateway is not up, or the base URL is missing `/v1`. The SDK base URL is `http://127.0.0.1:8080/v1`.
