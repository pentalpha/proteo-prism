#!/bin/bash
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --job-name=pprism_cpu
#SBATCH --output=logs/%x_%j.out

# ==============================================================================
# Proteo-PRISM — NPAD Generic CPU-Node Slurm Runner Template
#
# Intended to be submitted via `bin/npad_cpu_runner.py` (which selects the
# least-used CPU partition at runtime) or manually via:
#   sbatch --partition=<cpu_partition> experiment_scripts/npad/cpu_runner.slurm \
#       <command> [args...]
#
# Examples:
#   python bin/npad_cpu_runner.py -- python -u bin/train_phase1_classifiers.py --prepare-only ...
#   python bin/npad_cpu_runner.py --cpus 8 --mem 32G --wait -- python -u bin/convert_models_to_onnx.py ...
# ==============================================================================

set -uo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <command> [args...]" >&2
    exit 2
fi

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs

NODE_NAME="${SLURMD_NODENAME:-$(hostname -s 2>/dev/null || hostname)}"
JOB_ID="${SLURM_JOB_ID:-local_$$}"
CPUS_ALLOC="${SLURM_CPUS_PER_TASK:-8}"
START_EPOCH="$(date +%s)"

echo "=================================================================="
echo "Proteo-PRISM NPAD Slurm CPU Runner"
echo "  Timestamp      : $(date -Iseconds)"
echo "  Slurm Job ID   : ${JOB_ID}"
echo "  Job Name       : ${SLURM_JOB_NAME:-manual}"
echo "  Partition      : ${SLURM_JOB_PARTITION:-unknown}"
echo "  Allocated Node : ${NODE_NAME}"
echo "  CPUs           : ${CPUS_ALLOC}"
echo "  Working Dir    : $(pwd)"
echo "  Command        : $*"
echo "=================================================================="

# 1. Resolve Python environment and prepend it to PATH
PYTHON_BIN=""
if [[ -n "${NPAD_PYTHON_BIN:-}" && -x "${NPAD_PYTHON_BIN}" ]]; then
    PYTHON_BIN="${NPAD_PYTHON_BIN}"
    export PATH="$(dirname "${PYTHON_BIN}"):${PATH}"
    echo "[env] Using explicit NPAD_PYTHON_BIN=${PYTHON_BIN}"
elif [[ -n "${NPAD_CONDA_ENV:-}" ]]; then
    eval "$(conda shell.bash hook)"
    conda activate "${NPAD_CONDA_ENV}"
    PYTHON_BIN="$(command -v python)"
    echo "[env] Activated conda env NPAD_CONDA_ENV=${NPAD_CONDA_ENV} (${PYTHON_BIN})"
elif [[ -x "./env/bin/python" ]]; then
    PYTHON_BIN="$(pwd)/env/bin/python"
    export PATH="$(pwd)/env/bin:${PATH}"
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

# 2. Bound thread pools to the Slurm CPU allocation
export PYTHONUNBUFFERED=1
export POLARS_MAX_THREADS="${CPUS_ALLOC}"
export OMP_NUM_THREADS="${CPUS_ALLOC}"
export OPENBLAS_NUM_THREADS="${CPUS_ALLOC}"
export MKL_NUM_THREADS="${CPUS_ALLOC}"
export NUMEXPR_NUM_THREADS="${CPUS_ALLOC}"

# 3. Execute requested command
"$@"
CMD_RC=$?

END_EPOCH="$(date +%s)"
ELAPSED_SEC=$((END_EPOCH - START_EPOCH))

echo "=================================================================="
echo "[done] CPU runner finished with exit code ${CMD_RC} in ${ELAPSED_SEC}s on ${NODE_NAME}."
echo "=================================================================="
exit "${CMD_RC}"

