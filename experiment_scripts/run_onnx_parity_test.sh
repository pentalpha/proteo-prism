#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PROJECT_DIR}/env/bin/python"

export HF_HOME="${PROJECT_DIR}/data/.hf_cache"
export PYTHONUNBUFFERED=1

# Forward all CLI flags directly (defaults to --latest-experiment and curated Swiss-Prot IDs
# when invoked with no arguments; accepts --proteins P04637 P00533 ... or --proteins-file ids.txt)
"${PYTHON}" -u "${PROJECT_DIR}/bin/test_onnx_vs_gpu_metamodel.py" "$@"
