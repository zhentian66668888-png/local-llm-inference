#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Download one official Qwen GGUF and refuse to keep it unless the size and
# SHA256 match the published file. Nothing else is downloaded.

set -euo pipefail

# Official Qwen/Qwen2.5-1.5B-Instruct-GGUF revision 91cad51170dc346986eccefdc2dd33a9da36ead9.
MODEL_FILE="qwen2.5-1.5b-instruct-q4_k_m.gguf"
EXPECTED_SIZE=1117320736
EXPECTED_SHA256="6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"
URL="https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/91cad51170dc346986eccefdc2dd33a9da36ead9/qwen2.5-1.5b-instruct-q4_k_m.gguf"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST_DIR="${MODELS_DIR:-${ROOT}/models}"
DEST="${DEST_DIR}/${MODEL_FILE}"
PARTIAL="${DEST}.partial"

usage() {
  cat <<EOF
Usage: scripts/download_model.sh [--verify]

Downloads only ${MODEL_FILE} into ${DEST_DIR} and checks its size and SHA256.
--verify checks a file that is already present and does not download it.

The model is public. HF_TOKEN is optional and is sent only as a request header.
EOF
}

file_size() {
  if stat --version >/dev/null 2>&1; then
    stat -c%s "$1"
  else
    stat -f%z "$1"
  fi
}

file_sha256() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print tolower($1)}'
  else
    shasum -a 256 "$1" | awk '{print tolower($1)}'
  fi
}

verify() {
  local path="$1"
  if [[ ! -f "$path" ]]; then
    echo "missing: $path" >&2
    return 1
  fi
  local size
  size="$(file_size "$path")"
  if [[ "$size" != "$EXPECTED_SIZE" ]]; then
    echo "size mismatch: expected ${EXPECTED_SIZE} bytes, got ${size}" >&2
    return 1
  fi
  local sum
  sum="$(file_sha256 "$path")"
  if [[ "$sum" != "$EXPECTED_SHA256" ]]; then
    echo "sha256 mismatch: expected ${EXPECTED_SHA256}, got ${sum}" >&2
    return 1
  fi
  return 0
}

download() {
  mkdir -p -- "$DEST_DIR"
  local -a curl_args=(
    --fail
    --location
    --retry 5
    --retry-delay 2
    --connect-timeout 20
    --max-time 1800
    --continue-at -
    --output "$PARTIAL"
  )
  if [[ -n "${HF_TOKEN:-}" ]]; then
    curl_args+=(-H "Authorization: Bearer ${HF_TOKEN}")
  fi
  curl_args+=("$URL")
  echo "downloading ${URL}"
  if ! curl "${curl_args[@]}"; then
    echo "download failed; a partial file, if any, was left at ${PARTIAL}" >&2
    return 1
  fi
}

if [[ "$URL" != */"$MODEL_FILE" ]]; then
  echo "refusing to download a URL that does not end with ${MODEL_FILE}" >&2
  exit 2
fi

mode="download"
if [[ $# -eq 0 ]]; then
  mode="download"
elif [[ $# -eq 1 && "$1" == "--verify" ]]; then
  mode="verify"
elif [[ $# -eq 1 && ( "$1" == "-h" || "$1" == "--help" ) ]]; then
  usage
  exit 0
else
  usage >&2
  exit 2
fi

if [[ "$mode" == "verify" ]]; then
  if verify "$DEST"; then
    echo "verified ${DEST}"
    exit 0
  fi
  exit 1
fi

if [[ -f "$DEST" ]]; then
  if verify "$DEST"; then
    echo "verified ${DEST}"
    exit 0
  fi
  echo "existing file failed verification; downloading again" >&2
  rm -f -- "$DEST"
fi

download
if ! verify "$PARTIAL"; then
  echo "verification failed; removing ${PARTIAL}" >&2
  rm -f -- "$PARTIAL"
  exit 1
fi
mv -- "$PARTIAL" "$DEST"
chmod 644 -- "$DEST"
echo "verified ${DEST}"
