#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PROJECT_DIR}/env/bin/python"

TEST_PERC="${1:-0.08}"
N_SPLITS="${2:-5}"
RUN_DATE="${3:-$(date +%Y-%m-%d)}"

"${PYTHON}" "${PROJECT_DIR}/bin/download_data.py"
"${PYTHON}" "${PROJECT_DIR}/bin/download_protein_metadata.py"
"${PYTHON}" "${PROJECT_DIR}/bin/split_proteins.py" \
    --test-perc "${TEST_PERC}" \
    --n-splits "${N_SPLITS}" \
    --date "${RUN_DATE}"

