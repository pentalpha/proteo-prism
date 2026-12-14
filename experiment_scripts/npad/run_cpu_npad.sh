#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Proteo-PRISM — NPAD Runtime Least-Used CPU Partition Launcher
#
# Wrapper around `bin/npad_cpu_runner.py` + `experiment_scripts/npad/cpu_runner.slurm`.
#
# Examples:
#   bash experiment_scripts/npad/run_cpu_npad.sh --list-partitions
#   bash experiment_scripts/npad/run_cpu_npad.sh --wait -- python -u bin/convert_models_to_onnx.py --latest-experiment
#   bash experiment_scripts/npad/run_cpu_npad.sh --cpus 8 --mem 32G --wait -- pytest tests/
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_ROOT}"

if [[ -n "${NPAD_PYTHON_BIN:-}" && -x "${NPAD_PYTHON_BIN}" ]]; then
    PYTHON_BIN="${NPAD_PYTHON_BIN}"
elif [[ -x "${PROJECT_ROOT}/env/bin/python" ]]; then
    PYTHON_BIN="${PROJECT_ROOT}/env/bin/python"
else
    PYTHON_BIN="$(command -v python3 || command -v python)"
fi

exec "${PYTHON_BIN}" -u bin/npad_cpu_runner.py "$@"

