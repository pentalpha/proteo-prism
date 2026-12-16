#!/bin/bash
#SBATCH --partition=gpu-8-v100
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=42G
#SBATCH --time=10:00:00
#SBATCH --job-name=pprism_p2
#SBATCH --output=logs/%x_%j.out

# ==============================================================================
# Proteo-PRISM — NPAD Single-Ontology Phase 2 Multi-Round GPU Worker
#
# Runs/resumes Rounds 1..n_rounds of `train_phase2_classifiers.py` for ONE
# assigned ontology/task (`MF`, `BP`, `CC`, or `DEEPLOC`) inside a shared
# `<EXP_DIR>`.
#
# Exit codes:
#   0  : Assigned ontology completed all scheduled rounds
#   42 : Fast-fail GPU / nvidia-smi / CuPy diagnostic error on allocated node
#        (recorded in `<exp_dir>/bad_nodes.jsonl` so the orchestrator cools down
#        and re-queues on a healthy GPU node)
# ==============================================================================

set -uo pipefail

EXIT_BAD_GPU_NODE=42

if [[ $# -lt 2 ]]; then
    echo "Usage: $0 <EXP_DIR> <TASK_NAME> [extra train_phase2_classifiers.py flags...]" >&2
    exit 2
fi

EXP_DIR="$1"
TASK_NAME="$2"
shift 2
EXTRA_ARGS=("$@")

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs "${EXP_DIR}"

NODE_NAME="${SLURMD_NODENAME:-$(hostname -s 2>/dev/null || hostname)}"
JOB_ID="${SLURM_JOB_ID:-local_$$}"
START_EPOCH="$(date +%s)"

echo "=================================================================="
echo "Proteo-PRISM NPAD Slurm Phase 2 GPU Worker"
echo "  Timestamp      : $(date -Iseconds)"
echo "  Slurm Job ID   : ${JOB_ID}"
echo "  Job Name       : ${SLURM_JOB_NAME:-manual}"
echo "  Partition      : ${SLURM_JOB_PARTITION:-unknown}"
echo "  Allocated Node : ${NODE_NAME}"
echo "  Experiment Dir : ${EXP_DIR}"
echo "  Target Task    : ${TASK_NAME}"
echo "=================================================================="

record_bad_node() {
    local reason="$1"
    local ts
    ts="$(date -Iseconds)"
    echo "${ts} job_id=${JOB_ID} task=${TASK_NAME} node=${NODE_NAME} reason=${reason}" >> "${EXP_DIR}/bad_nodes.txt"
    printf '{"timestamp":"%s","job_id":"%s","task":"%s","node":"%s","reason":"%s"}\n' \
        "${ts}" "${JOB_ID}" "${TASK_NAME}" "${NODE_NAME}" "${reason}" >> "${EXP_DIR}/bad_nodes.jsonl"
}

# 1. Load CUDA module on NPAD compute node
if command -v module >/dev/null 2>&1; then
    CUDA_MOD="${NPAD_CUDA_MODULE:-compilers/nvidia/cuda/12.6}"
    echo "[env] Loading module: ${CUDA_MOD}"
    module load "${CUDA_MOD}" || echo "[env warning] 'module load ${CUDA_MOD}' returned non-zero; continuing..."
elif [[ -f /etc/profile.d/modules.sh ]]; then
    # shellcheck disable=SC1091
    source /etc/profile.d/modules.sh
    CUDA_MOD="${NPAD_CUDA_MODULE:-compilers/nvidia/cuda/12.6}"
    echo "[env] Loading module (via /etc/profile.d/modules.sh): ${CUDA_MOD}"
    module load "${CUDA_MOD}" || echo "[env warning] 'module load ${CUDA_MOD}' returned non-zero; continuing..."
fi

# 2. Resolve Python environment
PYTHON_BIN=""
if [[ -n "${NPAD_PYTHON_BIN:-}" && -x "${NPAD_PYTHON_BIN}" ]]; then
    PYTHON_BIN="${NPAD_PYTHON_BIN}"
    echo "[env] Using explicit NPAD_PYTHON_BIN=${PYTHON_BIN}"
elif [[ -n "${NPAD_CONDA_ENV:-}" ]]; then
    eval "$(conda shell.bash hook)"
    conda activate "${NPAD_CONDA_ENV}"
    PYTHON_BIN="$(command -v python)"
    echo "[env] Activated conda env NPAD_CONDA_ENV=${NPAD_CONDA_ENV} (${PYTHON_BIN})"
elif [[ -x "./env/bin/python" ]]; then
    PYTHON_BIN="$(pwd)/env/bin/python"
    echo "[env] Using project virtualenv ${PYTHON_BIN}"
elif command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
    conda activate "pyboost"
    PYTHON_BIN="$(command -v python)"
    echo "[env] Activated default NPAD conda env 'pyboost' (${PYTHON_BIN})"
else
    PYTHON_BIN="$(command -v python3 || command -v python)"
    echo "[env] Falling back to system Python (${PYTHON_BIN})"
fi

if [[ -z "${PYTHON_BIN}" || ! -x "${PYTHON_BIN}" ]]; then
    echo "[ERROR] Could not locate an executable Python interpreter on ${NODE_NAME}." >&2
    exit 3
fi

export PYTHONUNBUFFERED=1

# 3. Pre-flight GPU & nvidia-smi health check
echo "=== [Pre-Flight] Checking nvidia-smi and CuPy/CUDA on ${NODE_NAME} ==="
if ! timeout 20s nvidia-smi; then
    echo "[FAST-FAIL EXIT ${EXIT_BAD_GPU_NODE}] 'nvidia-smi' failed or timed out on node ${NODE_NAME}!" >&2
    record_bad_node "nvidia_smi_cli_failed"
    exit "${EXIT_BAD_GPU_NODE}"
fi

if ! timeout 45s "${PYTHON_BIN}" -c '
import subprocess
import cupy as cp

out = subprocess.check_output(["nvidia-smi", "-L"], text=True, timeout=15)
assert "GPU" in out, f"Unexpected nvidia-smi -L output: {out!r}"
n_dev = cp.cuda.runtime.getDeviceCount()
assert n_dev >= 1, f"CuPy saw {n_dev} CUDA devices"
arr = cp.ones((64,), dtype=cp.float32)
assert float(arr.sum().get()) == 64.0
props = cp.cuda.runtime.getDeviceProperties(0)
name = props["name"].decode("utf-8", errors="replace") if isinstance(props["name"], bytes) else str(props["name"])
vram_gb = props["totalGlobalMem"] / (1024 ** 3)
print(f"[Pre-Flight OK] CuPy verified GPU 0: {name} ({vram_gb:.2f} GiB VRAM)")
'; then
    echo "[FAST-FAIL EXIT ${EXIT_BAD_GPU_NODE}] Python/CuPy/nvidia-smi pre-flight check failed on node ${NODE_NAME}!" >&2
    record_bad_node "cupy_or_pyboost_nvidia_smi_preflight_failed"
    exit "${EXIT_BAD_GPU_NODE}"
fi
echo "=================================================================="

# 4. Run idempotent single-ontology Phase 2 optimization & training
echo "[run] Starting/resuming Phase 2 ontology '${TASK_NAME}' inside '${EXP_DIR}' ..."
"${PYTHON_BIN}" -u bin/train_phase2_classifiers.py \
    --experiment-dir "${EXP_DIR}" \
    --tasks "${TASK_NAME}" \
    --skip-download \
    "${EXTRA_ARGS[@]}"
TRAIN_RC=$?

END_EPOCH="$(date +%s)"
ELAPSED_SEC=$((END_EPOCH - START_EPOCH))

if [[ ${TRAIN_RC} -ne 0 ]]; then
    echo "[ERROR] train_phase2_classifiers.py exited with code ${TRAIN_RC} after ${ELAPSED_SEC}s on ${NODE_NAME}." >&2
    if [[ ${ELAPSED_SEC} -lt 90 ]] && ! timeout 10s nvidia-smi >/dev/null 2>&1; then
        echo "[FAST-FAIL EXIT ${EXIT_BAD_GPU_NODE}] Post-failure check detected broken nvidia-smi on ${NODE_NAME}." >&2
        record_bad_node "runtime_nvidia_smi_crash_rc_${TRAIN_RC}"
        exit "${EXIT_BAD_GPU_NODE}"
    fi
    exit "${TRAIN_RC}"
fi

echo "[done] Phase 2 worker for task '${TASK_NAME}' finished cleanly in ${ELAPSED_SEC}s on ${NODE_NAME}."
exit 0

