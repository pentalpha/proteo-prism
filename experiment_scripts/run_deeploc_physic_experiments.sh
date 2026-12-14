#!/usr/bin/env bash
# ==============================================================================
# Ablação de Features em DEEPLOC (PLM only -> +InterPro/TaxID -> +Core6x5 / +Core8x4)
# ==============================================================================
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PROJECT_DIR}/env/bin/python"
LOG_DIR="${PROJECT_DIR}/outputs/logs"
mkdir -p "${LOG_DIR}"
RUN_LOG="${LOG_DIR}/deeploc_physic_ablation_$(date +%Y-%m-%d_%H-%M-%S).log"

export HF_HOME="${PROJECT_DIR}/data/.hf_cache"
export PYTHONUNBUFFERED=1

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "${RUN_LOG}"
}

COMMON_ARGS=(
    --test-perc 0.08
    --n-splits 5
    --min-proteins 40
    --min-cluster-size 24
    --max-cluster-size 48
    --tasks DEEPLOC
    --splits-mode first_last
    --plot-interval-sec 60
)

log "=== DeepLoc 1/4: PLM Embeddings Only ==="
"${PYTHON}" -u "${PROJECT_DIR}/bin/train_phase1_classifiers.py" \
    "${COMMON_ARGS[@]}" \
    --no-extra-features \
    --experiment-type "phase1_deeploc_plm_only" \
    2>&1 | tee -a "${RUN_LOG}"

log "=== DeepLoc 2/4: PLM + InterPro + TaxID ==="
"${PYTHON}" -u "${PROJECT_DIR}/bin/train_phase1_classifiers.py" \
    "${COMMON_ARGS[@]}" \
    --extra-features interpro taxid \
    --experiment-type "phase1_deeploc_interpro_taxid" \
    2>&1 | tee -a "${RUN_LOG}"

log "=== DeepLoc 3/4: PLM + InterPro + TaxID + Core-6 x 5 bins ==="
"${PYTHON}" -u "${PROJECT_DIR}/bin/train_phase1_classifiers.py" \
    "${COMMON_ARGS[@]}" \
    --extra-features interpro taxid physic_core6_5bins \
    --experiment-type "phase1_deeploc_interpro_taxid_physic_core6_5bins" \
    2>&1 | tee -a "${RUN_LOG}"

log "=== DeepLoc 4/4: PLM + InterPro + TaxID + Core-8 x 4 bins ==="
"${PYTHON}" -u "${PROJECT_DIR}/bin/train_phase1_classifiers.py" \
    "${COMMON_ARGS[@]}" \
    --extra-features interpro taxid physic_core8_4bins \
    --experiment-type "phase1_deeploc_interpro_taxid_physic_core8_4bins" \
    2>&1 | tee -a "${RUN_LOG}"

log "=== All 4 DeepLoc Feature Experiments Completed ==="

