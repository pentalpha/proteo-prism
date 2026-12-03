#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PROJECT_DIR}/env/bin/python"

MIN_PROTEINS="${1:-40}"
MIN_CLUSTER_SIZE="${2:-64}"
MAX_CLUSTER_SIZE="${3:-128}"

"${PYTHON}" "${PROJECT_DIR}/bin/download_data.py"
"${PYTHON}" "${PROJECT_DIR}/bin/compute_ia.py"
"${PYTHON}" "${PROJECT_DIR}/bin/cluster_go_terms.py" \
    --min-proteins "${MIN_PROTEINS}" \
    --min-cluster-size "${MIN_CLUSTER_SIZE}" \
    --max-cluster-size "${MAX_CLUSTER_SIZE}"

