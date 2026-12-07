#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PROJECT_DIR}/env/bin/python"

EXPERIMENT_DIR="${1:-}"
OUTPUT_DIR="${2:-}"

export PYTHONUNBUFFERED=1

ARGS=()
if [[ -n "${EXPERIMENT_DIR}" ]]; then
    ARGS+=(--experiment-dir "${EXPERIMENT_DIR}")
else
    ARGS+=(--latest-experiment)
fi

if [[ -n "${OUTPUT_DIR}" ]]; then
    ARGS+=(--output-dir "${OUTPUT_DIR}")
fi

"${PYTHON}" -u "${PROJECT_DIR}/bin/convert_models_to_onnx.py" "${ARGS[@]}" "${@:3}"
