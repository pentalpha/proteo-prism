#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Proteo-PRISM — NPAD Login-Node Phase 2 Parallel Multi-Round Launcher
#
# Recommended usage on NPAD login node (inside `tmux` or `screen`):
#   bash experiment_scripts/npad/launch_phase2_npad.sh
#
# Automatically offloads heavy CPU steps (`--prepare-only` and `--finalize-only`
# / ONNX conversion) to the least-used NPAD CPU partition via `npad_cpu_runner.py`,
# while running up to 4 parallel GPU jobs (`MF`, `BP`, `CC`, `DEEPLOC`) on `gpu-8-v100`.
#
# Common overrides via environment variables:
#   N_ROUNDS=3 N_RANDOM_CONFIGS=32 REP_PERC=0.08
#   PLANNED_TASKS="MF BP CC DEEPLOC"
#   PARTITION=gpu-8-v100 TIME_LIMIT=06:00:00
#   OFFLOAD_CPU_STEPS=1 EXPORT_ONNX=1
#   DRY_RUN=1
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_ROOT}"

mkdir -p logs

if [[ -n "${NPAD_PYTHON_BIN:-}" && -x "${NPAD_PYTHON_BIN}" ]]; then
    PYTHON_BIN="${NPAD_PYTHON_BIN}"
elif [[ -x "${PROJECT_ROOT}/env/bin/python" ]]; then
    PYTHON_BIN="${PROJECT_ROOT}/env/bin/python"
else
    PYTHON_BIN="$(command -v python3 || command -v python)"
fi

N_ROUNDS="${N_ROUNDS:-3}"
N_RANDOM_CONFIGS="${N_RANDOM_CONFIGS:-32}"
PARTITION="${PARTITION:-gpu-8-v100}"
TIME_LIMIT="${TIME_LIMIT:-06:00:00}"
MEM="${MEM:-42G}"
CPUS="${CPUS:-10}"
DATA_DIR="${DATA_DIR:-${PROJECT_ROOT}/data}"
SPLITS_MODE="${SPLITS_MODE:-first_last}"
REP_PERC="${REP_PERC:-0.08}"
MIN_CLUSTER_SIZE="${MIN_CLUSTER_SIZE:-24}"
MAX_CLUSTER_SIZE="${MAX_CLUSTER_SIZE:-48}"
EXPERIMENT_TYPE="${EXPERIMENT_TYPE:-phase2_npad_${MIN_CLUSTER_SIZE}_${MAX_CLUSTER_SIZE}_r${N_ROUNDS}_c${N_RANDOM_CONFIGS}}"
CHECK_INTERVAL_SEC="${CHECK_INTERVAL_SEC:-60}"
RETRY_COOLDOWN_SEC="${RETRY_COOLDOWN_SEC:-120}"
OFFLOAD_CPU_STEPS="${OFFLOAD_CPU_STEPS:-1}"
EXPORT_ONNX="${EXPORT_ONNX:-0}"
EXPORT_COMPACT=${EXPORT_COMPACT:-1}

# shellcheck disable=SC2206
TASKS_ARR=(${PLANNED_TASKS:-MF BP CC DEEPLOC})

CMD=(
    "${PYTHON_BIN}" -u bin/npad_slurm_orchestrator.py
    --phase 2
    --n-rounds "${N_ROUNDS}"
    --n-random-configs "${N_RANDOM_CONFIGS}"
    --data-dir "${DATA_DIR}"
    --planned-tasks "${TASKS_ARR[@]}"
    --min-proteins 40
    --min-cluster-size "${MIN_CLUSTER_SIZE}"
    --max-cluster-size "${MAX_CLUSTER_SIZE}"
    --rep-perc "${REP_PERC}"
    --splits-mode "${SPLITS_MODE}"
    --experiment-type "${EXPERIMENT_TYPE}"
    --partition "${PARTITION}"
    --cpus-per-task "${CPUS}"
    --mem "${MEM}"
    --time-limit "${TIME_LIMIT}"
    --check-interval-sec "${CHECK_INTERVAL_SEC}"
    --retry-cooldown-sec "${RETRY_COOLDOWN_SEC}"
)

if [[ "${OFFLOAD_CPU_STEPS}" == "1" ]]; then
    CMD+=(--offload-cpu-steps)
fi
if [[ "${EXPORT_ONNX}" == "1" && "${N_ROUNDS}" == "3" ]]; then
    CMD+=(--export-onnx)
fi
if [[ "${EXPORT_COMPACT}" == "1" && "${N_ROUNDS}" == "3" ]]; then
    CMD+=(--export-compact)
fi
if [[ -n "${EXPERIMENT_DIR:-}" ]]; then
    CMD+=(--experiment-dir "${EXPERIMENT_DIR}")
fi
if [[ "${DRY_RUN:-0}" == "1" ]]; then
    CMD+=(--dry-run)
fi

CMD+=("$@")

echo "Launching Proteo-PRISM NPAD Phase 2 Orchestrator:"
printf '  %q' "${CMD[@]}"
echo ""
exec "${CMD[@]}"

