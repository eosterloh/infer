#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INFER_REPO="${INFER_REPO:-$(cd "$SCRIPT_DIR/.." && pwd)}"
INFER_PYTHON="${INFER_PYTHON:-/home/eosterloh/Projects/infer/.venv/bin/python}"
INFER_MODEL="${INFER_MODEL:-/home/eosterloh/models/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4}"
INFER_MODEL_NAME="${INFER_MODEL_NAME:-NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4}"
INFER_QUANT="${INFER_QUANT:-none}"
INFER_HOST="${INFER_HOST:-0.0.0.0}"
INFER_PORT="${INFER_PORT:-8000}"
INFER_MAX_CONTEXT="${INFER_MAX_CONTEXT:-32768}"
INFER_MAX_TOKENS="${INFER_MAX_TOKENS:-8192}"
INFER_DEFAULT_MAX_TOKENS="${INFER_DEFAULT_MAX_TOKENS:-2048}"
INFER_API_KEY_FILE="${INFER_API_KEY_FILE:-$HOME/.config/infer/api_key}"
INFER_CUDA_GRAPH="${INFER_CUDA_GRAPH:-1}"

export PYTHONPATH="$INFER_REPO${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export INFER_CUDA_GRAPH

ARGS=(
  -m engine.serve
  --model "$INFER_MODEL"
  --model-name "$INFER_MODEL_NAME"
  --host "$INFER_HOST"
  --port "$INFER_PORT"
  --max-context "$INFER_MAX_CONTEXT"
  --max-tokens "$INFER_MAX_TOKENS"
  --default-max-tokens "$INFER_DEFAULT_MAX_TOKENS"
)

if [[ -n "$INFER_QUANT" && "$INFER_QUANT" != "none" ]]; then
  ARGS+=(--quant "$INFER_QUANT")
fi

if [[ -n "$INFER_API_KEY_FILE" ]]; then
  ARGS+=(--api-key-file "$INFER_API_KEY_FILE")
fi

if [[ "$INFER_CUDA_GRAPH" == "1" ]]; then
  ARGS+=(--cuda-graph)
fi

if [[ -n "${INFER_EXTRA_ARGS:-}" ]]; then
  # shellcheck disable=SC2206
  EXTRA=(${INFER_EXTRA_ARGS})
  ARGS+=("${EXTRA[@]}")
fi

cd "$INFER_REPO"
exec "$INFER_PYTHON" "${ARGS[@]}"
