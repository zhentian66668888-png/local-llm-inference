#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Hit the local gateway. Fails until /health reports the model loaded.

set -euo pipefail

BASE="${1:-http://127.0.0.1:8080}"

curl --fail --silent --show-error "${BASE}/health"
echo
curl --fail --silent --show-error "${BASE}/v1/models"
echo
curl --fail --silent --show-error "${BASE}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen2.5-1.5b-instruct","messages":[{"role":"user","content":"Say hi in one word."}],"max_tokens":16,"temperature":0}'
echo
curl --fail --silent --show-error "${BASE}/metrics"
echo
