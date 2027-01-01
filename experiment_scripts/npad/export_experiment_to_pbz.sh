#!/usr/bin/env bash
set -euo pipefail

# Export an already-trained ProteoPrism experiment from Py-Boost .joblib folds
# to compact .pbz folds (default: float16 + zstd) AND package a runnable release
# under outputs/releases/<RELEASE_NAME>/ via bin/build_model_release.py.
#
# Usage:
#   bash experiment_scripts/npad/export_experiment_to_pbz.sh [EXPERIMENT_DIR] [RELEASE_NAME] [EXTRA_EXPORT_ARGS...]
#
# Examples:
#   # Export + build release on NPAD CPU queue (reuses existing compact_models/ if present):
#   bash experiment_scripts/npad/export_experiment_to_pbz.sh \
#     outputs/experiments/2026-12-16_08-19-37_phase2_npad_24_48_r3_c8_rep4pct \
#     proteo-prism-base-phase2-pbz
#
#   # Auto-name release from latest experiment, skip release creation (compact_models only):
#   BUILD_RELEASE=0 bash experiment_scripts/npad/export_experiment_to_pbz.sh
#
#   # Run locally without Slurm submission and overwrite an existing release folder:
#   RUN_LOCAL=1 OVERWRITE_RELEASE=1 bash experiment_scripts/npad/export_experiment_to_pbz.sh \
#     outputs/experiments/2026-12-16_08-19-37_phase2_npad_24_48_r3_c8_rep4pct \
#     proteo-prism-base-phase2-pbz
#
# Environment overrides:
#   NPAD_PYTHON_BIN     Path to Python interpreter (default: pprism_cpu -> ./env/bin/python -> python3)
#   CPU_ENV_PREFIX      Conda env prefix passed to build_model_release.py (default: $HOME/.conda/envs/pprism_cpu)
#   OUTPUT_DIR          Custom compact_models dir (default: <EXPERIMENT_DIR>/compact_models)
#   PRECISION           float16 (default) | float32 | int8
#   COMPRESSION         auto (default: zstd if available, else zlib) | zstd | zlib | none
#   WORKERS             Parallel worker processes for .pbz export (default: same as CPUS)
#   BUILD_RELEASE       Set to 1 to build a release after export (default: 1); 0 to skip
#   RELEASE_LINE        base (default) | large
#   RELEASES_ROOT       Root dir for releases (default: outputs/releases)
#   PROPAGATION_METHOD  stage2_integrative (default) | pure_minmax_triple
#   OVERWRITE_RELEASE   Set to 1 to pass --overwrite to build_model_release.py (default: 0)
#   LINK_MODELS         Set to 1 to pass --link-models (hardlinks instead of copying 90GB; default: 0)
#   RUN_LOCAL           Set to 1 to run directly without submitting via bin/npad_cpu_runner.py
#   CPUS                Slurm --cpus for npad_cpu_runner.py (default: 16)
#   MEM                 Slurm --mem for npad_cpu_runner.py (default: 64G)
#   TIME_LIMIT          Slurm --time for npad_cpu_runner.py (default: 04:00:00)
#   JOB_NAME            Slurm --job-name (default: pprism_pbz_release)
#   WAIT_FOR_JOB        Set to 0 to submit asynchronously without --wait (default: 1)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "${SCRIPT_DIR}/../bin/pyboost_compact.py" ]]; then
  PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
elif [[ -f "${SCRIPT_DIR}/../../bin/pyboost_compact.py" ]]; then
  PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
else
  PROJECT_DIR="$(pwd)"
fi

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
cd "${PROJECT_DIR}"

EXPERIMENT_DIR="${1:-}"
RELEASE_NAME_ARG="${2:-}"
EXTRA_ARGS=()
if [[ $# -ge 3 ]]; then
  EXTRA_ARGS=("${@:3}")
fi

# Resolve latest experiment upfront so both export-experiment and build_model_release share the exact path
if [[ -z "${EXPERIMENT_DIR}" ]]; then
  EXPERIMENT_DIR="$("${PYTHON_BIN}" -c '
from pathlib import Path
root = Path("outputs/experiments")
cands = [d for d in sorted(root.iterdir()) if d.is_dir() and any((d / "models").glob("*/fold_*.joblib"))]
if not cands:
    raise SystemExit("No trained experiment with models/*/fold_*.joblib found under outputs/experiments")
print(cands[-1])
')"
fi

EXP_BASENAME="$(basename "${EXPERIMENT_DIR}")"
RELEASE_LINE="${RELEASE_LINE:-base}"
RELEASE_NAME="${RELEASE_NAME_ARG:-${RELEASE_NAME:-proteo-prism-${RELEASE_LINE}-${EXP_BASENAME}}}"
RELEASES_ROOT="${RELEASES_ROOT:-outputs/releases}"
PROPAGATION_METHOD="${PROPAGATION_METHOD:-stage2_integrative}"
CPU_ENV_PREFIX="${CPU_ENV_PREFIX:-${HOME}/.conda/envs/pprism_cpu}"
BUILD_RELEASE="${BUILD_RELEASE:-1}"
OVERWRITE_RELEASE="${OVERWRITE_RELEASE:-0}"
LINK_MODELS="${LINK_MODELS:-0}"

PRECISION="${PRECISION:-float16}"
COMPRESSION="${COMPRESSION:-auto}"
CPUS="${CPUS:-16}"
WORKERS="${WORKERS:-${CPUS}}"
MEM="${MEM:-64G}"
TIME_LIMIT="${TIME_LIMIT:-04:00:00}"
JOB_NAME="${JOB_NAME:-pprism_pbz_release}"
WAIT_FOR_JOB="${WAIT_FOR_JOB:-1}"
RUN_LOCAL="${RUN_LOCAL:-0}"

EXPORT_CMD=(
  "${PYTHON_BIN}" -u "${PROJECT_DIR}/bin/pyboost_compact.py" export-experiment
  --experiment-dir "${EXPERIMENT_DIR}"
  --precision "${PRECISION}"
  --compression "${COMPRESSION}"
  --workers "${WORKERS}"
)
if [[ -n "${OUTPUT_DIR:-}" ]]; then
  EXPORT_CMD+=(--output-dir "${OUTPUT_DIR}")
fi
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  EXPORT_CMD+=("${EXTRA_ARGS[@]}")
fi

RELEASE_CMD=(
  "${PYTHON_BIN}" -u "${PROJECT_DIR}/bin/build_model_release.py"
  --experiment-dir "${EXPERIMENT_DIR}"
  --release-name "${RELEASE_NAME}"
  --releases-root "${RELEASES_ROOT}"
  --release-line "${RELEASE_LINE}"
  --model-format pbz
  --propagation-method "${PROPAGATION_METHOD}"
  --cpu-env-prefix "${CPU_ENV_PREFIX}"
)
if [[ "${OVERWRITE_RELEASE}" == "1" ]]; then
  RELEASE_CMD+=(--overwrite)
fi
if [[ "${LINK_MODELS}" == "1" ]]; then
  RELEASE_CMD+=(--link-models)
fi

run_pipeline() {
  echo "=== [1/2] Compactando folds .joblib -> .pbz (${PRECISION}, ${COMPRESSION}) ==="
  "${EXPORT_CMD[@]}"

  if [[ "${BUILD_RELEASE}" == "1" ]]; then
    echo ""
    echo "=== [2/2] Construindo release em ${RELEASES_ROOT}/${RELEASE_NAME} ==="
    "${RELEASE_CMD[@]}"
  else
    echo "BUILD_RELEASE=0: etapa de criação de release ignorada."
  fi
}

# Submit as a single NPAD Slurm CPU job unless RUN_LOCAL=1 or already inside Slurm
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
  export RUN_LOCAL=1
  export BUILD_RELEASE RELEASE_LINE RELEASE_NAME RELEASES_ROOT PROPAGATION_METHOD CPU_ENV_PREFIX OVERWRITE_RELEASE LINK_MODELS PRECISION COMPRESSION WORKERS OUTPUT_DIR
  exec "${PYTHON_BIN}" -u "${PROJECT_DIR}/bin/npad_cpu_runner.py" "${RUNNER_ARGS[@]}" -- \
    bash "${BASH_SOURCE[0]}" "${EXPERIMENT_DIR}" "${RELEASE_NAME}" "${EXTRA_ARGS[@]}"
else
  run_pipeline
fi