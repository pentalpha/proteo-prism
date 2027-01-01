#!/usr/bin/env bash
set -euo pipefail

# Export an already-trained ProteoPrism experiment from Py-Boost .joblib folds
# to compact .pbz folds using bin/pyboost_compact.py (default: float16 + zstd).
#
# Usage:
#   bash experiment_scripts/npad/export_experiment_to_pbz.sh [EXPERIMENT_DIR] [OUTPUT_DIR] [EXTRA_ARGS...]
#
# Examples:
#   # Submit to NPAD CPU queue via bin/npad_cpu_runner.py (default on Slurm nodes):
#   bash experiment_scripts/npad/export_experiment_to_pbz.sh \
#     outputs/experiments/2026-12-16_08-19-37_phase2_npad_24_48_r3_c8_rep4pct
#
#   # Export latest experiment to a custom output dir, filtering to BP only:
#   bash experiment_scripts/npad/export_experiment_to_pbz.sh "" /tmp/bp_pbz --tasks BP
#
#   # Run locally (no Slurm submission):
#   RUN_LOCAL=1 bash experiment_scripts/npad/export_experiment_to_pbz.sh \
#     outputs/experiments/2026-12-16_08-19-37_phase2_npad_24_48_r3_c8_rep4pct
#
# Environment overrides:
#   NPAD_PYTHON_BIN  Path to Python interpreter (default: pprism_cpu conda env -> ./env/bin/python -> python3)
#   PRECISION        float16 (default) | float32 | int8
#   COMPRESSION      auto (default: zstd if available, else zlib) | zstd | zlib | none
#   WORKERS          Parallel worker processes (default: same as CPUS)
#   RUN_LOCAL        Set to 1 to run directly without submitting via bin/npad_cpu_runner.py
#   CPUS             Slurm --cpus for npad_cpu_runner.py (default: 16)
#   MEM              Slurm --mem for npad_cpu_runner.py (default: 64G)
#   TIME_LIMIT       Slurm --time for npad_cpu_runner.py (default: 04:00:00)
#   JOB_NAME         Slurm --job-name (default: pprism_pbz_export)
#   WAIT_FOR_JOB     Set to 0 to submit asynchronously without --wait (default: 1)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Works whether placed in experiment_scripts/ or experiment_scripts/npad/
if [[ -f "${SCRIPT_DIR}/../bin/pyboost_compact.py" ]]; then
  PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
elif [[ -f "${SCRIPT_DIR}/../../bin/pyboost_compact.py" ]]; then
  PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
else
  PROJECT_DIR="$(pwd)"
fi

# Resolve Python interpreter (matches run_cpu_npad.sh / cpu_runner.slurm conventions)
if [[ -n "${NPAD_PYTHON_BIN:-}" && -x "${NPAD_PYTHON_BIN}" ]]; then
  PYTHON_BIN="${NPAD_PYTHON_BIN}"
elif [[ -x "${HOME}/.conda/envs/pprism_cpu/bin/python" ]]; then
  PYTHON_BIN="${HOME}/.conda/envs/pprism_cpu/bin/python"
elif [[ -x "${PROJECT_DIR}/env/bin/python" ]]; then
  PYTHON_BIN="${PROJECT_DIR}/env/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python3)"
else
  PYTHON_BIN="$(command -v python)"
fi

export PYTHONUNBUFFERED=1

EXPERIMENT_DIR="${1:-}"
OUTPUT_DIR="${2:-}"
EXTRA_ARGS=()
if [[ $# -ge 3 ]]; then
  EXTRA_ARGS=("${@:3}")
fi

PRECISION="${PRECISION:-float16}"
COMPRESSION="${COMPRESSION:-auto}"
CPUS="${CPUS:-16}"
WORKERS="${WORKERS:-${CPUS}}"
MEM="${MEM:-64G}"
TIME_LIMIT="${TIME_LIMIT:-04:00:00}"
JOB_NAME="${JOB_NAME:-pprism_pbz_export}"
WAIT_FOR_JOB="${WAIT_FOR_JOB:-1}"
RUN_LOCAL="${RUN_LOCAL:-0}"

CMD=(
  "${PYTHON_BIN}" -u "${PROJECT_DIR}/bin/pyboost_compact.py" export-experiment
)

if [[ -n "${EXPERIMENT_DIR}" ]]; then
  CMD+=(--experiment-dir "${EXPERIMENT_DIR}")
else
  CMD+=(--latest-experiment)
fi

if [[ -n "${OUTPUT_DIR}" ]]; then
  CMD+=(--output-dir "${OUTPUT_DIR}")
fi

CMD+=(
  --precision "${PRECISION}"
  --compression "${COMPRESSION}"
  --workers "${WORKERS}"
)

if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  CMD+=("${EXTRA_ARGS[@]}")
fi

cd "${PROJECT_DIR}"

# Use NPAD Slurm CPU runner when available unless RUN_LOCAL=1 or already inside a Slurm job
if [[ "${RUN_LOCAL}" != "1" && -z "${SLURM_JOB_ID:-}" && -f "${PROJECT_DIR}/bin/npad_cpu_runner.py" ]] && command -v sbatch >/dev/null 2>&1; then
  RUNNER_ARGS=(
    --cpus "${CPUS}"
    --mem "${MEM}"
    --time "${TIME_LIMIT}"
    --job-name "${JOB_NAME}"
  )
  if [[ "${WAIT_FOR_JOB}" == "1" ]]; then
    RUNNER_ARGS+=(--wait)
  fi
  export NPAD_PYTHON_BIN="${PYTHON_BIN}"
  exec "${PYTHON_BIN}" -u "${PROJECT_DIR}/bin/npad_cpu_runner.py" "${RUNNER_ARGS[@]}" -- "${CMD[@]}"
else
  exec "${CMD[@]}"
fi